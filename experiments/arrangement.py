"""Measure adherence to a sampled plan and characterise generated part references."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cues import bar_sets, overlap
from experiments.metrics import analyze_panel
from src import outline as ol
from src import score_codec as sc


def rate(x):
    return float(np.mean(x)) if len(x) else None


def analyze(raw, codec, trace=None):
    """Keep failures in the report. Compare only realized, complete bars."""
    kind = raw[:, sc.KIND]
    complete = kind[-1] in (sc.EOS, sc.MORE)
    planned = int(raw[1, sc.A])
    palette = set(raw[kind == sc.DECLARE, sc.A].tolist())
    tracks = raw[kind == sc.TRACK]
    used = set(tracks[:, sc.A].tolist())
    copied = tracks[:, sc.B] > sc.NEW
    count = int(raw[:, sc.COUNT].sum())
    melody = raw[:, sc.PROGRAM] != sc.DRUM
    melodic_count = int(raw[melody, sc.COUNT].sum())
    melodic_parts = tracks[tracks[:, sc.PROGRAM] != sc.DRUM]
    distant = melodic_parts[:, sc.B] >= sc.NEW + 8
    bars = int((kind == sc.BAR).sum())
    finished = max(0, bars - int(not complete))
    result = {
        "planned_bars": planned,
        "realized": finished / planned,
        "ended": bool(kind[-1] == sc.EOS),
        "continuation": bool(kind[-1] == sc.MORE),
        "exhausted_budget": not bool(complete),
        "palette": len(palette),
        "unused": len(palette - used),
        "parts_per_bar": len(tracks) / max(1, bars),
        "reused_parts": rate(copied),
        "copied_notes": int(tracks[:, sc.COUNT].sum()) / count if count else None,
        "copied_melodic_notes": int(melodic_parts[:, sc.COUNT].sum()) / melodic_count
        if melodic_count
        else None,
        "distant_melodic_notes": int(melodic_parts[distant, sc.COUNT].sum())
        / melodic_count
        if melodic_count
        else None,
    }
    if trace is not None:
        # The trace stores the model's mass on notes legal under the
        # grammar before temperature, sampling bias, or normalization.
        target = kind[trace[:, 0].astype(int)]
        for name, row, field in (
            ("event", None, 0),
            ("instrument", sc.TRACK, sc.A),
            ("reference", sc.TRACK, sc.B),
            ("pitch", sc.NOTE, sc.B),
            ("position", sc.NOTE, sc.A),
        ):
            mask = trace[:, 1] == field
            if row is not None:
                mask &= target == row
            result["legal_" + name] = rate(trace[mask, 3])
    if not isinstance(codec, ol.OutlineCodec):
        return result
    outline = raw[kind == ol.OUTLINE]
    result["outlined"] = len(outline) / planned
    result["planned_distant"] = rate(outline[:, sc.A] >= sc.NEW + 8)
    result["planned_returns"] = rate(outline[:, sc.A] > sc.NEW)
    actual = codec.decode(raw, partial=True)
    if finished < bars:
        actual = actual[: np.flatnonzero(actual[:, 0] == codec.bar)[finished]]
    plan = outline[:finished]
    labels = codec.features(actual) if finished else plan
    if len(plan) != len(labels):
        raise ValueError("Outline mismatch")
    result["program_count_agreement"] = rate(
        plan[:, sc.VELOCITY] == labels[:, sc.VELOCITY]
    )
    result["density_agreement"] = rate(plan[:, sc.DURATION] == labels[:, sc.DURATION])
    voiced = plan[:, sc.B] != ol.NO_TONE
    result["harmony_agreement"] = rate(plan[voiced, sc.B] == labels[voiced, sc.B])
    root = (plan[:, sc.B] - 2) % 12 == (labels[:, sc.B] - 2) % 12
    result["root_agreement"] = rate((root & (labels[:, sc.B] != ol.NO_TONE))[voiced])
    seq = bar_sets(actual, codec.vocab, finished)
    for cutoff, name in [(1, "return"), (8, "distant")]:
        values = []
        for i, k in enumerate(plan[:, sc.A]):
            lag = int(k) - sc.NEW
            if lag >= cutoff:
                if i < lag:
                    raise ValueError("Future bar referenced in a plan")
                values.append(overlap(seq[i], seq[i - lag]))
        result[f"{name}_targets"] = len(values)
        result[f"{name}_overlap"] = rate(values)
        result[f"{name}_satisfied"] = rate(np.array(values) >= 0.60)
    return result


def evaluate(folder, vocab):
    manifest = json.loads((folder / "panel.json").read_text())
    records = []
    for seed in manifest["seeds"]:
        with np.load(folder / f"sample-{seed}.score.npz", allow_pickle=False) as d:
            raw = d["score"]
            codec = (
                ol.OutlineCodec
                if (raw[:, sc.KIND] == ol.OUTLINE).any()
                else sc.ScoreCodec
            )
            records.append((seed, analyze(raw, codec(vocab), d.get("trace"))))
    return analyze_panel(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as d:
        vocab = json.loads(str(d["vocab"]))
    for folder in args.folders:
        stats = evaluate(folder, vocab)
        path = folder / "arrangement.json"
        path.write_text(json.dumps(stats, indent=2, allow_nan=False))
        display = (
            "realized",
            "ended",
            "unused",
            "copied_notes",
            "distant_melodic_notes",
            "planned_distant",
            "harmony_agreement",
            "distant_satisfied",
        )
        print(
            path,
            " ".join(
                f"{k}={stats['stats'][k]['mean']:.3f}"
                for k in display
                if k in stats["stats"]
            ),
        )


if __name__ == "__main__":
    main()
