"""Measure what is sounding, including held notes, on the tokenizer grid.

These are descriptive statistics. A semitone can add tension, a held chord
can be intentional, and a triad fit does not judge a song or a genre.
"""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from experiments.closure import endings
from experiments.coordination import coordination
from experiments.metrics import analyze_panel, table
from src.compound_codec import model_rows
from src.event_data import normalize

TRIADS = np.array(
    [
        [(i - root) % 12 in (0, third, 7) for i in range(12)]
        for root in range(12)
        for third in (4, 3)
    ],
    dtype=float,
)


def longest(mask):
    return max((len(list(group)) for k, group in groupby(mask) if k), default=0)


class Grid:
    """One unit is one tokenizer step, a quarter of the notated beat."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.position = table(vocab, "Position")
        self.program = table(vocab, "Program")
        self.pitch = table(vocab, "Pitch")
        self.bar, self.note = vocab["Bar_None"], vocab["MASK_None"]
        self.duration = np.zeros(len(vocab) + 1, int)
        self.meter = np.zeros_like(self.duration)
        for key, i in vocab.items():
            if key.startswith("TimeSig_"):
                self.meter[i] = 4 * int(key.split("_")[1].split("/")[0])
            if key.startswith("Duration_"):
                n, k, res = map(int, key.split("_")[1].split("."))
                if res != 4:
                    raise ValueError("Expected four steps per beat")
                self.duration[i] = 4 * n + k

    def summarize(self, rows, *, complete=True, budget=128):
        # Exclude an unfinished final measure. No note is carried beyond
        # the analysis horizon. Rests within the horizon remain in the grid.
        bars = np.flatnonzero(rows[:, 0] == self.bar)
        n = min(budget, max(0, len(bars) - int(not complete)))
        empty = {
            k: None
            for k in (
                "first_note_bar",
                "longest_rest",
                "instruments_in_bar",
                "entry_rate",
                "program_turnover",
                "weak_grid",
                "pitched_duty",
                "polyphonic_duty",
                "sounding_classes",
                "semitone_pairs",
                "third_pairs",
                "triad_fit",
                "pitch_change",
                "triad_fit_bars",
                "harmonic_repeat",
                "chord_changes",
                "unison_overlap",
            )
        }
        out = {"analyzed_bars": n, **empty, **endings(rows, self, complete=complete)}
        if n == 0:
            out.update(coordination(*[np.empty(0, dtype=int)] * 5))
            return out
        # Chronological models can stop before emitting a time signature.
        if bars[n - 1] + 1 >= len(rows):
            raise ValueError("Incomplete final meter")
        ticks = self.meter[rows[bars[:n] + 1, 0]]
        if (ticks <= 0).any():
            raise ValueError("Unknown meter")
        boundary = np.r_[0, ticks.cumsum()]
        events = rows[: bars[n]] if n < len(bars) else rows
        mask = events[:, 0] == self.note
        measure = (events[:, 0] == self.bar).cumsum()[mask] - 1
        notes = events[mask]
        pos, program = self.position[notes[:, 1]], self.program[notes[:, 2]]
        if len(measure) and (
            (measure < 0).any() or (pos >= ticks[measure]).any() or (pos < 0).any()
        ):
            raise ValueError("Onset outside the inferred measure")
        out.update(
            coordination(
                rows[bars[:n] + 1, 0], measure, program, pos, self.pitch[notes[:, 3]]
            )
        )
        active = np.zeros((n, 129), bool)
        active[measure, program + 1] = True
        instruments = active.sum(1)
        sounding = np.flatnonzero(instruments)
        if len(sounding):
            out["first_note_bar"] = int(sounding[0] + 1)
            out["weak_grid"] = float(np.mean((pos % 2) == 1))
        out["longest_rest"] = longest(instruments == 0)
        out["instruments_in_bar"] = float(instruments.mean())
        union = (active[1:] | active[:-1]).sum(1)
        if union.sum():
            out["program_turnover"] = float(
                (active[1:] ^ active[:-1]).sum() / union.sum()
            )
            out["entry_rate"] = float((active[1:] & ~active[:-1]).sum() / union.sum())
        pitched = program != -1
        if not pitched.any():
            out["pitched_duty"] = out["polyphonic_duty"] = 0.0
            return out
        begin = boundary[measure[pitched]] + pos[pitched]
        end = np.minimum(begin + self.duration[notes[pitched, 5]], boundary[-1])
        pitches = self.pitch[notes[pitched, 3]]
        if (pitches < 0).any() or (end <= begin).any():
            raise ValueError("Invalid melodic note or duration")
        # Overlap with the previous attack of the exact same pitch/program.
        order = np.lexsort((begin, pitches, program[pitched]))
        identity = (program[pitched] * 128 + pitches)[order]
        out["unison_overlap"] = float(
            np.sum((np.diff(identity) == 0) & (end[order][:-1] > begin[order][1:]))
            / len(begin)
        )
        delta = np.zeros((boundary[-1] + 1, 12), int)
        np.add.at(delta, (begin, pitches % 12), 1)
        np.add.at(delta, (end, pitches % 12), -1)
        chord = (delta.cumsum(0)[:-1] > 0).astype(float)
        # Intervals use each distinct simultaneous pitch-class pair once.
        count = chord.sum(1)
        pairs = np.sum(count * (count - 1) / 2)
        out["pitched_duty"] = float(np.mean(count > 0))
        out["polyphonic_duty"] = float(np.mean(count >= 2))
        out["sounding_classes"] = float(np.mean(count[count > 0]))
        if pairs:

            def interval(k):
                return float(np.sum(chord * np.roll(chord, k, axis=1)) / pairs)

            out["semitone_pairs"] = interval(1)
            out["third_pairs"] = interval(3) + interval(4)
        weight = np.add.reduceat(chord, boundary[:-1], axis=0)
        mass = weight.sum(1)
        profile = weight / mass[:, None].clip(min=1)
        has_chord = (weight > 0).sum(1) >= 3
        out["triad_fit_bars"] = int(has_chord.sum())
        if has_chord.any():
            scores = profile @ TRIADS.T
            out["triad_fit"] = float(scores.max(1)[has_chord].mean())
            # Only compare unambiguous best-fitting triads.
            top = scores.max(1)
            unique = has_chord & ((scores == top[:, None]).sum(1) == 1)
            prev = unique[:-1] & unique[1:]
            if prev.any():
                out["chord_changes"] = float(
                    (np.diff(scores.argmax(1)) != 0)[prev].mean()
                )
        valid = (mass[:-1] > 0) & (mass[1:] > 0)
        if valid.any():
            variation = np.abs(np.diff(profile, axis=0)).sum(1)[valid] / 2
            out["pitch_change"] = float(variation.mean())
            out["harmonic_repeat"] = float((variation <= 0.05).mean())
        return out


def evaluate(folder, grid):
    manifest = json.loads((folder / "panel.json").read_text())
    records = []
    for seed in manifest["seeds"]:
        with np.load(folder / f"sample-{seed}.npz", allow_pickle=False) as data:
            rows = data["rows"]
        ended = bool(len(rows) and rows[-1, 0] == grid.vocab["EOS_None"])
        records.append((seed, grid.summarize(rows, complete=ended)))
    return analyze_panel(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    def save(path, result):
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(
            path,
            " ".join(
                f"{k}={result['stats'][k]['median']:.3f}"
                for k in (
                    "instruments_in_bar",
                    "program_turnover",
                    "pitched_duty",
                    "semitone_pairs",
                    "triad_fit",
                    "pitch_change",
                    "harmonic_repeat",
                )
                if k in result["stats"]
            ),
            flush=True,
        )

    with np.load(args.cache, allow_pickle=False) as d:
        v = json.loads(str(d["vocab"]))
        grid = Grid(v)
        if args.reference:
            songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
            save(
                args.reference,
                analyze_panel(
                    (i, grid.summarize(normalize(x[model_rows(x, v)], v, "ordered")))
                    for i, x in enumerate(songs)
                ),
            )
    for folder in args.folders:
        save(folder / "texture.json", evaluate(folder, grid))


if __name__ == "__main__":
    main()
