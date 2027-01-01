"""Intervene on memory during score pretraining evaluation.

Measure the same validation targets under each intervention. Keep all the
model's predicted tokens fixed. Change only the retrieved vector or disable
one skip connection. The outline itself remains visible to full attention.
"""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.colab import sha
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src.score_sampling import ScoreState


def alternatives(x, codec, references, *, history_features=None, min_lag=1):
    """Use only other earlier parts of this same instrument and meter."""
    state = ScoreState(codec, references=references, continuation=x[0, 0] == sc.CONT)
    earlier = {}
    changed = x.clone()
    legal = []
    for j, row in enumerate(x[1:].tolist(), 1):
        k, pg, ref = row[:3]
        if k == sc.TRACK:
            choices = state.options_b(k, pg)
            if ref not in choices:
                raise ValueError(f"Unreachable reference at {j}")
            mask = np.zeros(sc.MAX_LAG + 1, bool)
            mask[np.asarray(choices) - 1] = True
            legal.append(mask)
            if history_features is not None:
                descriptors = np.zeros((len(mask), 2), dtype=np.int16)
                descriptors[mask] = state.reference_features(
                    pg, choices, min_lag=min_lag
                )
                history_features.append(descriptors)
            history = earlier.setdefault((pg, state.meter), {})
            if ref > sc.NEW:
                origin = row[sc.LINK]
                for alt in reversed(history):
                    if alt != origin and state.bar - history[alt] <= sc.MAX_LAG:
                        changed[j, sc.LINK] = alt
                        break
            root = j if ref == sc.NEW else row[sc.LINK]
            history.pop(root, None)
            history[root] = state.bar
        if state.push(*row[:5]) != row:
            raise ValueError("Invalid causal state")
    return changed, torch.tensor(np.asarray(legal), dtype=torch.bool)


@contextmanager
def intervention(model, mode):
    handle = None

    def bypass(module, inputs, out):
        return inputs[0]

    def displace(module, args):
        embeddings, rows = args
        # The complete chart precedes every detail event. Alter the
        # alignment of the direct projection only, never the main stream.
        switched = rows.clone()
        measure = rows[..., sc.MEASURE]
        length = rows[:, 1, sc.A, None]
        kind = rows[..., sc.KIND]
        real = (kind == sc.BAR) | (kind == sc.TRACK) | (kind == sc.NOTE)
        switched[..., sc.MEASURE] = torch.where(
            real, 1 + (measure + 1) % length, measure
        )
        return embeddings, switched

    if mode.startswith("no_"):
        handle = getattr(model, mode[3:]).register_forward_hook(bypass)
    elif mode == "wrong_outline":
        handle = model.outline.register_forward_pre_hook(displace)
    elif mode not in ("clean", "wrong_parts"):
        raise ValueError(f"Unsupported intervention {mode}")
    try:
        yield
    finally:
        if handle:
            handle.remove()


def calibration(logits, truth, allowed, temperature=0.95):
    """Conditional lag distribution given that a track and program are known."""
    if len(logits) == 0:
        return None
    masked = logits.masked_fill(~allowed, -torch.inf)
    mass = (logits.softmax(-1) * allowed).sum(1)
    p = (masked / temperature).softmax(-1)
    return {
        "n": len(p),
        "legal_mass": float(mass.mean()),
        "observed_reference": float((truth > sc.NEW).float().mean()),
        "predicted_reference": float((1 - p[:, 0]).mean()),
        "observed_distant": float((truth >= sc.NEW + 8).float().mean()),
        "predicted_distant": float(p[:, 8:].sum(1).mean()),
    }


def field_metrics(model, hidden, targets, allowed, *, inspect):
    num = int(targets[..., sc.COUNT].sum())
    if not num:
        raise ValueError("No sounding notes")
    totals = torch.zeros(targets.shape[1])
    kind = targets[0, :, sc.KIND]
    by_field = []
    track = kind == sc.TRACK
    note = kind == sc.NOTE
    calibration_data = None
    pitch_bits = None
    for i, (logits, extra) in enumerate(model.outputs(hidden, targets)):
        y = targets[0, :, i]
        truth = y if i == 0 else y - 1
        bits = F.cross_entropy(
            logits[0], truth, ignore_index=0 if i == 0 else -1, reduction="none"
        ) / math.log(2)
        if extra is not None:
            bits = bits + extra[0] / math.log(2)
        totals += bits
        by_field.append(float(bits.sum() / num))
        if i == sc.B:
            if inspect:
                calibration_data = calibration(logits[0, track], y[track], allowed)
            pitched = note & (targets[0, :, sc.PROGRAM] != sc.DRUM)
            if pitched.any():
                pitch_bits = float(bits[pitched].mean())
    return {
        "bpn": float(totals.sum() / num),
        "by_field": by_field,
        "parts": float(totals[track].sum() / num),
        "notes": float(totals[note].sum() / num),
        "pitch": pitch_bits,
        "other": float(totals[~(note | track)].sum() / num),
    }, calibration_data


@torch.inference_mode()
def measure(model, codec, raw, references=True):
    x = torch.as_tensor(raw, dtype=torch.long)
    altered, legal = alternatives(x, codec, references)
    modes = ["clean"]
    if model.form:
        modes += ["no_form"]
    if model.parts:
        modes += ["no_parts", "wrong_parts"]
    if model.outline:
        modes += ["no_outline", "wrong_outline"]
    if model.pointer:
        modes += ["no_pointer"]
    if model.binding:
        modes += ["no_binding"]
    if model.echo:
        modes += ["no_echo"]
    if model.profile:
        modes += ["no_profile"]
    if model.vertical:
        modes += ["no_vertical"]
    report = {}
    for mode in modes:
        with intervention(model, mode):
            current = altered if mode == "wrong_parts" else x
            h = model.hidden(current[None, :-1])
            report[mode], pred = field_metrics(
                model, h, x[None, 1:], legal, inspect=mode == "clean"
            )
            if mode == "clean":
                cal = pred
    return {
        "count": int(x[:, sc.COUNT].sum()),
        "substitutions": int((altered[:, sc.LINK] != x[:, sc.LINK]).sum()),
        "calibration": cal,
        "modes": report,
    }


def summarize(trials):
    baseline = {k: t["modes"]["clean"] for k, t in trials.items()}
    keys = next(iter(trials.values()))["modes"].keys()
    weights = [x["count"] for x in trials.values()]
    stats = {}
    for mode in keys:
        d = {k: t["modes"][mode] for k, t in trials.items()}
        stats[mode] = {
            "weighted": float(
                np.average([v["bpn"] for v in d.values()], weights=weights)
            ),
            "delta": {
                field: bootstrap_delta(baseline, d, field)
                for field in ("bpn", "notes", "parts", "pitch", "other")
            },
        }
    valid = [r["calibration"] for r in trials.values() if r["calibration"]]
    pooled = (
        {
            k: float(np.average([v[k] for v in valid], weights=[v["n"] for v in valid]))
            for k in valid[0]
            if k != "n"
        }
        if valid
        else {}
    )
    return {
        "songs": len(trials),
        "sounding": sum(weights),
        "substitutions": sum(x["substitutions"] for x in trials.values()),
        "calibration": pooled,
        "modes": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument(
        "--overlap", type=Path, default=Path("data/research/validation-overlap.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    with np.load(args.cache, allow_pickle=False) as d:
        if json.loads(str(d["vocab"])) != codec.vocab:
            raise ValueError("Incompatible event vocabulary")
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    excluded = {
        int(k)
        for k, v in json.loads(args.overlap.read_text())["8"]["records"].items()
        if v["matches"]
    }
    trials = {}
    for j in np.random.default_rng(88512).permutation(len(songs)):
        if j in excluded:
            continue
        block = next(
            codec.windows(songs[j], model.context, references=run["references"])
        )
        if block[:, sc.COUNT].sum() == 0:
            continue
        trials[str(j)] = measure(model, codec, block, run["references"])
        if len(trials) % 8 == 0:
            print(len(trials), j, flush=True)
        if len(trials) >= args.count:
            break
    if len(trials) != args.count:
        raise ValueError("Insufficient songs")
    summary = summarize(trials)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(
            {"step": step, "sha256": digest, "summary": summary, "songs": trials},
            indent=2,
            allow_nan=False,
        )
    )
    print("References", summary["calibration"])
    for k, v in summary["modes"].items():
        print(k, round(v["weighted"], 4), v["delta"]["bpn"])


if __name__ == "__main__":
    main()
