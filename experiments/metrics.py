"""Measure the exact generated events before MIDI decoding, including degenerate outputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from song_structure import analyze
from src.compound_codec import model_rows
from src.event_data import normalize

HORIZON = 32
ANALYZE_BARS = 256
SCALES = np.array(
    [[(n - k) % 12 in (0, 2, 4, 5, 7, 9, 11) for n in range(12)] for k in range(12)]
)


def table(vocab, kind):
    result = np.full(len(vocab) + 1, -999, dtype=int)
    for name, value in vocab.items():
        if name.startswith(kind + "_"):
            result[value] = int(name.split("_")[1])
    return result


def tonal_coverage(pitch):
    """Fraction in the best fitting diatonic pitch-class set. Mode agnostic."""
    if not len(pitch):
        return None
    return float((SCALES @ np.bincount(pitch % 12, minlength=12)).max() / len(pitch))


def entrances(bar, pitched, n_bars, complete):
    """Track gaps the pitched loop score cannot see. Count attacks, not sustain."""
    full = max(0, n_bars - int(not complete))
    has_tone = np.bincount(bar[pitched], minlength=n_bars) > 0
    has_beat = np.bincount(bar[~pitched], minlength=n_bars) > 0
    drum_only = (has_beat & ~has_tone)[:full]
    changes = np.flatnonzero(np.diff(np.r_[False, drum_only, False]))
    longest = int((changes[1::2] - changes[::2]).max(initial=0))
    entry = int(has_tone.argmax()) + 1 if has_tone.any() else None
    return {
        "first_pitched_bar": entry,
        "no_pitch_16": entry is None or entry > 16,
        "longest_drum_only": longest,
        "drum_only_16": longest >= 16,
    }


def event_metrics(rows, vocab, *, complete=True):
    """Use all rows for instrument/onset counts. Bound quadratic structure analysis."""
    bar_id, note_id = vocab["Bar_None"], vocab["MASK_None"]
    measures = (rows[:, 0] == bar_id).cumsum()
    n_bars = int(measures[-1]) if len(rows) else 0
    mask = rows[:, 0] == note_id
    note = rows[mask]
    bar = measures[mask] - 1
    if len(bar) and bar[0] < 0:
        raise ValueError("Note outside a bar")
    program = table(vocab, "Program")[note[:, 2]]
    pitch = table(vocab, "Pitch")[note[:, 3]]
    pitched = program != -1
    pitched_n = int(pitched.sum())
    counts = Counter(program.tolist())
    onsets = Counter(zip(bar.tolist(), note[:, 1].tolist()))
    distinct = len(set(zip(bar.tolist(), *note[:, 1:4].T.tolist())))
    analyzed = min(ANALYZE_BARS, max(0, n_bars - int(not complete)))
    seq = [set() for _ in range(analyzed)]
    for i, t, pg, p in zip(
        bar[pitched].tolist(),
        note[pitched, 1].tolist(),
        program[pitched].tolist(),
        pitch[pitched].tolist(),
    ):
        if i >= analyzed:
            break
        seq[i].add((t, pg, p))
    details = analyze(seq) if any(seq) else None
    result = {
        "eos": bool(complete),
        "bars": n_bars,
        "notes": len(note),
        "programs": len(counts),
        "rare_programs": sum(n < 5 for n in counts.values()),
        "top8_share": sum(n for _, n in counts.most_common(8)) / max(1, len(note)),
        "notes_per_bar": len(note) / max(1, n_bars),
        "duplicate_notes": len(note) - distinct,
        "max_onset": max(onsets.values(), default=0),
        "played_bars": len(set(bar.tolist())),
        "pitched_notes": pitched_n,
        **entrances(bar, pitched, n_bars, complete),
        "drum_share": 1 - pitched_n / max(1, len(note)) if len(note) else None,
        "diatonic": tonal_coverage(pitch[pitched]),
        "pitch_classes": len(np.unique(pitch[pitched] % 12)),
        "pitched_loop": details["loop_share"] if details else None,
        "section_cycles": details["section_cycles"] if details else None,
        "cycle_lag": details["cycle_lag"] if details else None,
        "longest_loop": details["longest_loop"] if details else None,
        "return_bars": details["returns"][0]
        if details and details["returns"]
        else None,
        "analyzed": analyzed,
        "reaches_32": analyzed >= HORIZON,
        "eligible_32": analyzed >= HORIZON and any(seq[:HORIZON]),
    }
    # Keep both the unconditional success rate and the eligible denominator.
    # An empty song, collapsed timestamp or too-short fragment is never a success.
    ret = bool(
        result["eligible_32"]
        and result["return_bars"]
        and result["return_bars"][1] + 3 <= HORIZON
    )
    result["return_32"] = ret
    result["return_32_eligible"] = ret if result["eligible_32"] else None
    result["loop_32"] = (
        analyze(seq[:HORIZON])["loop_share"] if result["eligible_32"] else None
    )
    result["diatonic_32"] = (
        tonal_coverage(pitch[pitched & (bar < HORIZON)])
        if result["eligible_32"]
        else None
    )
    result["programs_32"] = (
        len(np.unique(program[bar < HORIZON])) if result["reaches_32"] else None
    )
    return result


def reference(cache, vocab):
    with np.load(cache, allow_pickle=False) as data:
        if json.loads(str(data["vocab"])) != vocab:
            raise ValueError("Vocabulary mismatch")
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    for i, song in enumerate(songs):
        yield (
            i,
            event_metrics(
                normalize(song[model_rows(song, vocab)], vocab, "unique"), vocab
            ),
        )


def generated(root, vocab, *, partial=False):
    manifest = json.loads((root / "panel.json").read_text())
    for seed in manifest["seeds"]:
        base = root / f"sample-{seed}"
        if partial and not base.with_suffix(".json").exists():
            continue
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
            rows = data["rows"]
        ended = len(rows) > 0 and rows[-1, 0] == vocab["EOS_None"]
        yield seed, event_metrics(rows, vocab, complete=ended)


def analyze_panel(records):
    songs = dict(records)
    if not songs:
        raise ValueError("No samples")
    stats = {}
    for key in next(iter(songs.values())):
        if key == "return_bars":
            continue
        values = np.asarray(
            [s[key] for s in songs.values() if s[key] is not None], dtype=float
        )
        if len(values):
            stats[key] = {
                "n": len(values),
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "q10": float(np.quantile(values, 0.1)),
                "q90": float(np.quantile(values, 0.9)),
            }
    return {"count": len(songs), "stats": stats, "songs": songs}


def bootstrap_delta(base, candidate, key, *, resamples=5000, seed=57134):
    """Paired estimate using only shared, defined measurements. Report sample size."""
    if base.keys() != candidate.keys():
        raise ValueError("The paired runs must contain exactly the same seeds")
    delta = np.array(
        [
            float(candidate[k][key]) - float(base[k][key])
            for k in sorted(base)
            if base[k][key] is not None and candidate[k][key] is not None
        ]
    )
    if not len(delta):
        return None
    samples = np.random.default_rng(seed).choice(
        delta, size=(resamples, len(delta)), replace=True
    )
    lo, hi = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return {
        "n": len(delta),
        "mean_change": float(delta.mean()),
        "low": float(lo),
        "high": float(hi),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))

    def export(path, stats):
        path.write_text(json.dumps(stats, indent=2, allow_nan=False))
        lines = []
        for key in [
            "eos",
            "bars",
            "notes_per_bar",
            "programs",
            "rare_programs",
            "diatonic",
            "pitched_loop",
            "eligible_32",
            "return_32",
            "return_32_eligible",
        ]:
            if key not in stats["stats"]:
                continue
            field = (
                "median"
                if key in {"bars", "notes_per_bar", "programs", "rare_programs"}
                else "mean"
            )
            lines.append(f"{key}={stats['stats'][key][field]:.3f}")
        print(path, stats["count"], " ".join(lines), flush=True)

    if args.reference:
        export(args.reference, analyze_panel(reference(args.cache, vocab)))
    for folder in args.folders:
        export(
            folder / ("partial.json" if args.partial else "measures.json"),
            analyze_panel(generated(folder, vocab, partial=args.partial)),
        )


if __name__ == "__main__":
    main()
