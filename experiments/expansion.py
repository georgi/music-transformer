"""Replay *identical* music with and without recently visible part references."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint, verify
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from src import score_codec as sc
from src.score_expansion import expand
from src.score_sampling import Policy

MODES = ("original", "position", "drums", "pitched", "both")


def masks(raw):
    a = raw[:, sc.MEASURE]
    track = raw[:, sc.KIND] == sc.TRACK
    active = track & (raw[:, sc.B] > sc.NEW) & (9 <= a) & (a <= 16)
    drum = raw[:, sc.PROGRAM] == sc.DRUM
    query = track & ~drum & (17 <= a) & (a <= 20)
    return {"drums": active & drum, "pitched": active & ~drum, "both": active}, query


def choose(cache, audit, codec, spec, limit, count, *, skip=0):
    """Take a disjoint slice of the fixed, shuffled list of eligible songs."""
    if skip < 0 or count <= 0:
        raise ValueError("Require a nonnegative offset and a positive sample")
    exclusion = read(audit)
    with np.load(cache, allow_pickle=False) as data:
        validation = np.split(
            data["validation"], data["validation_lengths"].cumsum()[:-1]
        )
        if (
            json.loads(str(data["vocab"])) != codec.vocab
            or str(data["source_sha256"]) != spec["digest"]
            or exclusion["split"] != "validation"
            or exclusion["corpus"] != spec["digest"]
            or exclusion["songs"] != len(validation)
        ):
            raise ValueError("Use the original corpus and complete validation audit")
    eligible = sorted(set(range(len(validation))) - set(exclusion["potential_songs"]))
    random.Random(35432).shuffle(eligible)
    n = 0
    for key in eligible:
        x = next(codec.windows(validation[key], limit))
        bars = np.flatnonzero(x[:, sc.KIND] == sc.BAR)
        if len(bars) < 21:
            continue
        x = x[: bars[20]]
        controls, query = masks(x)
        if (
            all(m.any() for m in controls.values())
            and (x[query, sc.MEASURE] == 17).any()
            and len(x) + x[controls["both"], sc.COUNT].sum() <= limit
        ):
            n += 1
            if n <= skip:
                continue
            yield str(key), x
            if n == count + skip:
                return
    raise ValueError(f"Only {n} eligible songs")


def versions(x, codec, controls):
    """Include a rotary-distance control without adding any sounding events."""
    truth = codec.decode(x[:, :5], partial=True)
    identity = np.arange(len(x))
    both, mapped = expand(x, controls["both"])
    yield "original", x, identity, None
    yield "position", x, identity, mapped
    for key in ("drums", "pitched", "both"):
        changed, mapping = (both, mapped) if key == "both" else expand(x, controls[key])
        verify(changed, codec)
        if not np.array_equal(codec.decode(changed[:, :5], partial=True), truth):
            raise ValueError("Changing the encoding changed the music")
        yield key, changed, mapping, None


def metrics(p, labels):
    rows = torch.arange(len(labels))
    selected = p[rows, labels]
    if not (selected > 0).all():
        raise ValueError("Missing or non-finite target mass")
    return {
        "reuse": float((1 - p[:, 0]).mean()),
        "distant": float(p[:, 8:].sum(1).mean()),
        "bits": float(-selected.log2().mean()),
        "brier": float((1 - p[:, 0] - (labels > 0).float()).square().mean()),
    }


@torch.inference_mode()
def trial(model, codec, raw):
    controls, query = masks(raw)
    x = torch.tensor(raw, dtype=torch.long)
    _, allowed = alternatives(x, codec, True)
    # Use the same canonical support in all conditions. A duplicate written
    # explicitly can add another name for an otherwise identical part.
    legal = allowed[query[raw[:, sc.KIND] == sc.TRACK]]
    targets = x[query]
    labels = targets[:, sc.B] - sc.NEW
    predictions = {}
    lengths = {}
    for mode, changed, mapping, rotation in versions(raw, codec, controls):
        length = mapping[query][-1]
        inputs = torch.tensor(changed[None, :length], dtype=torch.long)
        if rotation is None:
            h = model.hidden(inputs)
        else:
            h = model.backbone(
                inputs_embeds=model.contextualize(inputs),
                position_ids=torch.tensor(rotation[None, :length], dtype=torch.long),
                use_cache=False,
            ).last_hidden_state
        states = h[0, mapping[query] - 1]
        probs = reference_probs(model, states, targets, legal, Policy(temperature=1))
        predictions[mode] = {
            "first": metrics(probs[:1], labels[:1]),
            "next_four": metrics(probs, labels),
        }
        lengths[mode] = int(length)
    return {
        "digest": hashlib.sha256(raw.tobytes()).hexdigest(),
        "n": len(labels),
        "first": int(labels[0]),
        "reused": int((labels > 0).sum()),
        "distant": int((labels >= 8).sum()),
        "lengths": lengths,
        "predictions": predictions,
    }


def summarize(trials):
    result = {}
    for period in ("first", "next_four"):
        group = {
            k: {i: x["predictions"][k][period] for i, x in trials.items()}
            for k in MODES
        }
        keys = next(iter(group["original"].values()))
        result[period] = {
            k: {
                m: {
                    "mean": float(np.mean([x[m] for x in values.values()])),
                    "change": bootstrap_delta(group["original"], values, m),
                    "vs_position": bootstrap_delta(group["position"], values, m),
                }
                for m in keys
            }
            for k, values in group.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--audit", type=Path, default=root / "augmentation-overlap.json"
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--out", type=Path, help="Directory for a separate panel")
    args = parser.parse_args()
    if args.skip and not args.out:
        parser.error("Choose a separate output directory for the new panel")
    torch.set_num_threads(1)
    weights = args.root / "best.pt"
    model, codec, spec, step = checkpoint(weights)
    if any((model.outline, model.profile, model.pointer, model.vertical)) or (
        not spec["references"] or model.rotary != "token" or args.count < 1
    ):
        parser.error("Use a plain token-position Score model and a positive sample")
    trials = {}
    for key, raw in choose(
        args.cache, args.audit, codec, spec, model.context, args.count, skip=args.skip
    ):
        trials[key] = trial(model, codec, raw)
        if len(trials) % 4 == 0:
            print(len(trials), key, flush=True)
    report = summarize(trials)
    write(
        (args.out or args.root) / "expansion.json",
        {
            "version": 1,
            "weights": sha(weights),
            "step": step,
            "audit": sha(args.audit),
            **({"skip": args.skip} if args.skip else {}),
            "trials": trials,
            "summary": report,
        },
    )
    for k in MODES:
        print(k, report["first"][k]["reuse"])


if __name__ == "__main__":
    main()
