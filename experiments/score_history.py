"""Does a larger Score transformer use information more than 16 bars old?

Predict the same targets after removing older music from attention. Keep
the original token positions, palette, lag labels and field vocabularies.
The primary intervention retains the original inputs at every surviving
position, including any pooled information retrieved from the removed bars.
Two further conditions successively remove indirect access through completed
bar summaries and the exact part lookup.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc

VERSION = 1
MODES = (
    "full",
    "attention_32",
    "attention_16",
    "no_direct",
    "no_relay",
    "bars_16",
    "all_16",
)
METRICS = (
    "bpn",
    "pitch",
    "lag",
    "remote",
    "local",
    "new",
    "program",
    "unseen_pitch",
    "old_pitch",
    "recent_pitch",
)


def excerpt(raw, start=65, length=4, minimum=24):
    bars = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    if start < 33 or length < 1:
        raise ValueError("Need at least 32 earlier bars and a nonempty target")
    if len(bars) < start + length or raw[0, sc.KIND] != sc.BOS:
        return None
    a, b = int(bars[start - 1]), int(bars[start - 1 + length])
    target = raw[a:b]
    track = target[:, sc.KIND] == sc.TRACK
    if (
        target[:, sc.COUNT].sum() < minimum
        or not (track & (target[:, sc.A] != sc.DRUM)).any()
    ):
        return None
    return raw[:b], a


def compact(inputs, first, cut):
    """Reindex all links into retained inputs. Missing part vectors are zero."""
    keep = torch.arange(len(inputs), device=inputs.device)
    keep = keep[(keep < first) | (keep >= cut)]
    small = inputs.index_select(0, keep)
    link = small[:, sc.LINK]
    small[:, sc.LINK] = torch.where(link >= cut, link - (cut - first), 0)
    return small, keep


def trajectories(model, inputs, a):
    """Produce counterfactual inputs and their original rotary coordinates."""
    if (
        model.rotary != "token"
        or model.profile
        or model.outline
        or model.vertical
        or model.pointer
        or model.binding
    ):
        raise ValueError("Compare plain Score checkpoints on the same view")
    bars = torch.where(inputs[:, sc.KIND] == sc.BAR)[0]
    n = int((bars < a).sum())
    if n < 32 or int(bars[n]) != a or n % 16:
        raise ValueError("Crop on a 16-bar boundary after at least 32 bars")
    first = int(bars[0])
    embeds = model.embed(inputs[None])
    with_parts = model.parts(embeds, inputs[None]) if model.parts else embeds
    full = (
        model.form(with_parts, inputs[None, :, sc.KIND]) if model.form else with_parts
    )
    yield "full", full, torch.arange(len(inputs), device=inputs.device)
    for keep in (32, 16):
        x, idx = compact(inputs, first, int(bars[n - keep]))
        yield f"attention_{keep}", full[:, idx], idx
    recent = with_parts[:, idx]
    if model.form:
        recent = model.form(recent, x[None, :, sc.KIND])
    yield "bars_16", recent, idx
    yield "all_16", model.contextualize(x[None]), idx


def attack_cohorts(raw, a):
    """Classify written attacks by their last audible occurrence, including replays.

    These labels are exclusively for scoring. The onset and pitch are matched
    on the same instrument and meter, ignoring duration and dynamics.
    """
    boundary = int(raw[a, sc.MEASURE]) - 16
    category = np.full(len(raw) - a, -1, dtype=np.int8)
    history, parts = {}, {}
    for j, r in enumerate(raw.tolist()):
        kind = r[sc.KIND]
        if kind == sc.BAR:
            meter = r[sc.A]
        elif kind == sc.TRACK and r[sc.A] != sc.DRUM:
            if r[sc.LINK]:
                for key in parts[r[sc.LINK]]:
                    history[key] = r[sc.MEASURE]
            else:
                parts[j] = []
        elif kind == sc.NOTE and r[sc.PROGRAM] != sc.DRUM:
            key = meter, r[sc.PROGRAM], r[sc.A], r[sc.B]
            previous = history.get(key, 0)
            if j >= a:
                category[j - a] = 0 if previous == 0 else 1 + int(previous >= boundary)
            parts[r[sc.LINK]].append(key)
            history[key] = r[sc.MEASURE]
    return category


def outcomes(model, hidden, target, boundary, cohorts):
    """Unmasked held-out bits. The last visible row predicts the next row."""
    bits = []
    for field, (scores, extra) in enumerate(model.outputs(hidden, target[None])):
        y = target[:, field]
        if field:
            y = y - 1
        bits.append(
            F.cross_entropy(
                scores[0], y, reduction="none", ignore_index=-1 if field else sc.PAD
            )
            / math.log(2)
        )
        if extra is not None:
            bits[-1] += extra[0] / math.log(2)
    pitched = (target[:, sc.KIND] == sc.TRACK) & (target[:, sc.A] != sc.DRUM)
    note = (target[:, sc.KIND] == sc.NOTE) & (target[:, sc.PROGRAM] != sc.DRUM)
    lag = target[:, sc.B] - sc.NEW
    remote = pitched & (lag > 0) & (target[:, sc.MEASURE] - lag < boundary)
    masks = {
        "pitch": note,
        "lag": pitched,
        "remote": remote,
        "local": pitched & (lag > 0) & ~remote,
        "new": pitched & (lag == 0),
        "program": pitched,
        "unseen_pitch": cohorts == 0,
        "old_pitch": cohorts == 1,
        "recent_pitch": cohorts == 2,
    }
    count = int(target[:, sc.COUNT].sum())
    values = {"bpn": float(torch.stack(bits).sum() / count)}
    for name, mask in masks.items():
        field = sc.A if name == "program" else sc.B
        values[name] = float(bits[field][mask].mean()) if mask.any() else None
    return values, {"bpn": count, **{k: int(v.sum()) for k, v in masks.items()}}


def splice(full, nearby, *, first, cut, start, direct, relay):
    """Keep the original song header. Never read a cached target query.

    The older keys supply direct access. The recent keys may have already
    absorbed distant information. Swap those keys and values as a group
    using the forward pass in which the older bars were invisible.
    """
    if not 0 < first <= cut <= start:
        raise ValueError("Invalid attention segments")
    past = DynamicCache()
    for i, (a, b) in enumerate(zip(full.layers, nearby.layers, strict=True)):

        def assemble(original, cropped):
            older = original[:, :, : cut if direct else first]
            local = (
                original[:, :, cut:start]
                if relay
                else cropped[:, :, first : first + start - cut]
            )
            if local.shape[2] != start - cut:
                raise ValueError("Missing recent cache entries")
            return torch.cat((older, local), dim=2)

        past.update(assemble(a.keys, b.keys), assemble(a.values, b.values), i)
    return past


@torch.inference_mode()
def trial(model, raw, a):
    x = torch.tensor(raw, dtype=torch.long, device=model.a_start.device)
    target = x[a:]
    boundary = int(target[0, sc.MEASURE]) - 16
    cohorts = torch.as_tensor(attack_cohorts(raw, a), device=x.device)
    results = {}
    bars = torch.where(x[:, sc.KIND] == sc.BAR)[0]
    first, cut = int(bars[0]), int(bars[boundary - 1])
    start = a - 1
    errors = {}
    for name, embeds, original in trajectories(model, x[:-1], a):
        out = model.backbone(
            inputs_embeds=embeds,
            position_ids=original[None],
            use_cache=name in ("full", "attention_16"),
        )
        h = out.last_hidden_state[:, -len(target) :]
        results[name], counts = outcomes(model, h, target, boundary, cohorts)
        if name == "full":
            full = out.past_key_values
            clean_h = h
        if name == "attention_16":
            # Test the endpoints too. Both the clean and fully deprived
            # trajectory must replay accurately after cache surgery.
            for label, direct, relay in (
                ("full", True, True),
                ("attention_16", False, False),
                ("no_direct", False, True),
                ("no_relay", True, False),
            ):
                past = splice(
                    full,
                    out.past_key_values,
                    first=first,
                    cut=cut,
                    start=start,
                    direct=direct,
                    relay=relay,
                )
                tail = model.backbone(
                    inputs_embeds=embeds[:, -len(target) :],
                    position_ids=original[None, -len(target) :],
                    past_key_values=past,
                    use_cache=True,
                ).last_hidden_state
                if label in results:
                    ref = clean_h if label == "full" else h
                    errors[label] = float((ref - tail).abs().max())
                    torch.testing.assert_close(ref, tail, atol=2e-4, rtol=2e-4)
                else:
                    results[label], _ = outcomes(model, tail, target, boundary, cohorts)
                del past
            del full, clean_h
    return {
        "rows_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "cache_error": errors,
        "counts": counts,
        "modes": results,
    }


def summarize(trials):
    def values(mode):
        return {k: v["modes"][mode] for k, v in trials.items()}

    baseline = values("full")
    results = {}
    for mode in MODES:
        v = values(mode)
        average = {}
        for key in METRICS:
            defined = [row[key] for row in v.values() if row[key] is not None]
            average[key] = float(np.mean(defined)) if defined else None
        results[mode] = {
            "mean": average,
            "delta": {k: bootstrap_delta(baseline, v, k) for k in METRICS},
        }
    return results


def compare(base, candidate):
    """Paired differences in sensitivity to the exact same hidden bars."""
    if base.keys() != candidate.keys() or any(
        base[k]["rows_sha256"] != candidate[k]["rows_sha256"]
        or base[k]["counts"] != candidate[k]["counts"]
        for k in base
    ):
        raise ValueError("Cannot pair different passages")

    def relative(items, mode):
        def diff(row, key):
            full = row["full"][key]
            if full is None or mode == "full":
                return full
            return row[mode][key] - full

        return {k: {m: diff(t["modes"], m) for m in METRICS} for k, t in items.items()}

    result = {}
    for mode in MODES:
        a = relative(base, mode)
        b = relative(candidate, mode)
        result[mode] = {m: bootstrap_delta(a, b, m) for m in METRICS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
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
    model.to(args.device)
    if not run["references"] or sha(args.weights) != digest:
        parser.error("Use a stable checkpoint trained with references")
    excluded = {
        int(k) for k, v in read(args.overlap)["8"]["records"].items() if v["matches"]
    }
    with np.load(args.cache, allow_pickle=False) as data:
        if json.loads(str(data["vocab"])) != codec.vocab:
            raise ValueError("Vocabulary mismatch")
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    trials = {}
    for i in np.random.default_rng(41358).permutation(len(songs)):
        if i in excluded:
            continue
        ex = excerpt(next(codec.windows(songs[i], model.context)))
        if ex is None:
            continue
        trials[str(i)] = trial(model, *ex)
        if len(trials) % 8 == 0:
            print(len(trials), str(i), flush=True)
        if len(trials) == args.count:
            break
    if len(trials) != args.count:
        raise ValueError("Insufficient songs")
    report = {
        "version": VERSION,
        "device": args.device,
        "step": step,
        "sha256": digest,
        "songs": trials,
        "summary": summarize(trials),
    }
    if args.against:
        old = read(args.against)
        if old.get("version") != VERSION:
            raise ValueError("Protocol mismatch")
        report["baseline_sha256"] = old["sha256"]
        report["paired"] = compare(old["songs"], trials)
    write(args.out, report)
    for mode, row in report["summary"].items():
        print(mode, row["mean"]["bpn"], row["delta"]["bpn"], row["delta"]["pitch"])


if __name__ == "__main__":
    main()
