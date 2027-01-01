"""Measure whether a model generated a return in its first cued passage.

The reference is the model's own earlier phrase, generated *before* steering.
Missing target bars contribute zero. Only songs that reached the cue with
pitched source material in the control are eligible for paired inference.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.metrics import bootstrap_delta


def overlap(a, b):
    return len(a & b) / max(1, len(a | b))


def bar_sets(rows, vocab, n):
    bar = (rows[:, 0] == vocab["Bar_None"]).cumsum() - 1
    mask = (
        (rows[:, 0] == vocab["MASK_None"])
        & (rows[:, 2] != vocab["Program_-1"])
        & (bar < n)
        & (bar >= 0)
    )
    seq = [set() for _ in range(n)]
    for i, vals in zip(bar[mask].tolist(), rows[mask, 1:4].tolist()):
        seq[i].add(tuple(vals))
    return seq


def evaluate(rows, vocab, first=21, lag=16, span=8):
    n = first - 1
    seq = bar_sets(rows, vocab, n + span)
    source, target = seq[n - lag : n - lag + span], seq[n:]
    exact = [overlap(a, b) for a, b in zip(source, target)]

    def reduced(bar):
        return {(t, p % 12) for t, _, p in bar}

    pitch = [overlap(reduced(a), reduced(b)) for a, b in zip(source, target)]
    active = sum(bool(b) for b in source)
    return {
        "eligible": int((rows[:, 0] == vocab["Bar_None"]).sum()) >= first
        and active >= 4,
        "active_source": active,
        "note_overlap": float(np.mean(exact)),
        "pitch_class_overlap": float(np.mean(pitch)),
        "return": max(float(np.mean(exact[i : i + 4])) for i in range(len(exact) - 3))
        >= 0.65,
        "bars": exact,
    }


def compare(control, treated, vocab, partial=False):
    cfg = json.loads((treated / "panel.json").read_text())
    base = json.loads((control / "panel.json").read_text())
    for key in ["weights_sha256", "policy"]:
        if base[key] != cfg[key]:
            raise ValueError(f"Different {key} in control")
    schedule = cfg["focus"]
    if schedule["scale"] != 1:
        raise ValueError("Requires identical treatment before the cue")
    options = {k: schedule[k] for k in ("first", "lag", "span")}
    if options["span"] < 4 or options["lag"] < options["span"]:
        raise ValueError("Use a nonoverlapping reference of at least four bars")
    records = {"control": {}, "treated": {}}
    traces = []
    for seed in cfg["seeds"]:
        name = f"sample-{seed}"
        if partial and not (treated / f"{name}.json").exists():
            continue
        with np.load(control / f"{name}.npz") as d:
            before = d["rows"]
        with np.load(treated / f"{name}.npz") as d:
            after = d["rows"]
        pos = np.flatnonzero(before[:, 0] == vocab["Bar_None"])
        if len(pos) < schedule["first"]:
            np.testing.assert_array_equal(before, after)
            continue
        end = pos[schedule["first"] - 1] + 1
        np.testing.assert_array_equal(before[:end], after[:end])
        c = evaluate(before, vocab, **options)
        if c["eligible"]:
            records["control"][seed] = c
            records["treated"][seed] = evaluate(after, vocab, **options)
            traces.append(np.load(treated / f"{name}.steering.npy", allow_pickle=False))
    result = {"eligible": len(traces), "records": records}
    if not traces:
        return result
    for field in ("note_overlap", "pitch_class_overlap", "return"):
        result[field] = {
            key: float(np.mean([r[field] for r in group.values()]))
            for key, group in records.items()
        }
        result[field]["paired"] = bootstrap_delta(
            records["control"], records["treated"], field
        )
    trace = np.concatenate(traces)
    if len(trace):
        result["routing"] = {
            "queries": len(trace),
            "before": float(trace[:, 3].mean()),
            "after": float(trace[:, 4].mean()),
            "maximum_error": float(trace[:, 5].max()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("treated", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
    result = compare(args.control, args.treated, vocab, args.partial)
    if not args.partial:
        (args.treated / "cue-effects.json").write_text(
            json.dumps(result, allow_nan=False)
        )
    print({k: v for k, v in result.items() if k != "records"})


if __name__ == "__main__":
    main()
