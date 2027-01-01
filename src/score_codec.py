"""Lossless track-wise representation of a normalized score.

The stream predicts length and an instrument list before the first bar.
A track inside a bar can name an identical previous part for that instrument.
References preserve the exact onset, pitch, velocity and duration of each note.
Only the first five columns are predicted. The remaining columns are causal
bookkeeping, reproducible from the sampled stream.
"""

from collections.abc import Iterator

import numpy as np

from .compound_codec import model_rows
from .event_data import normalize

VERSION = 1
PAD, BOS, CONT, PLAN, DECLARE, BAR, TRACK, NOTE, EOS, MORE = range(10)
KIND, A, B, VELOCITY, DURATION, PROGRAM, MEASURE, LEFT, LINK, COUNT = range(10)
COLUMNS = 10
MAX_BARS = 256
MAX_LAG = 128
DRUM = 1
NEW = 1
PROGRAMS = 129
POSITIONS = 48
PITCHES = 89
DRUMS = 62
DYNAMICS = 8
DURATIONS = 48
FINAL_BARS = 16


def _tables(vocab, kind, expected=None):
    """Map original tokens to compact 1-based class IDs and back."""
    ids = sorted(i for k, i in vocab.items() if k.startswith(kind + "_"))
    if kind == "Program":
        ids = [vocab[f"Program_{i}"] for i in range(-1, 128)]
    if not ids or (expected is not None and len(ids) != expected):
        raise ValueError(f"Unexpected {kind} vocabulary")
    inverse = np.array([vocab["PAD_None"], *ids], dtype=np.int16)
    table = np.zeros(len(vocab) + 1, dtype=np.int16)
    table[ids] = np.arange(1, len(ids) + 1)
    return table, inverse


class ScoreCodec:
    def __init__(self, vocab, *, profile=False):
        self.profile = profile
        self.vocab = vocab
        self.bar, self.note = vocab["Bar_None"], vocab["MASK_None"]
        self.meter, self.meters = _tables(vocab, "TimeSig")
        self.first_program, self.last_program = 1, PROGRAMS
        positions = POSITIONS
        if "Classical_v1" in vocab:
            from . import classical

            if vocab != classical.vocabulary():
                raise ValueError("Incompatible classical vocabulary")
            self.limits = [0, *classical.LENGTHS]
            positions = classical.POSITIONS
            self.first_program, self.last_program = 2, len(classical.SLOTS) + 1
        else:
            names = {i: k for k, i in vocab.items()}
            self.limits = [0] + [
                4 * int(names[i].split("_")[1].split("/")[0]) for i in self.meters[1:]
            ]
        self.program, self.programs = _tables(vocab, "Program", PROGRAMS)
        self.position, self.positions = _tables(vocab, "Position", positions)
        self.pitch, self.pitches = _tables(vocab, "Pitch", PITCHES)
        drum, self.drums = _tables(vocab, "PitchDrum", DRUMS)
        self.pitch += drum
        self.velocity, self.velocities = _tables(vocab, "Velocity", DYNAMICS)
        self.duration, self.durations = _tables(vocab, "Duration", DURATIONS)

    def prepare(self, packed):
        return normalize(packed[model_rows(packed, self.vocab)], self.vocab, "ordered")

    def windows(self, packed, context=8192, *, references=True) -> Iterator[np.ndarray]:
        """Split at bar boundaries. Recompute header and earlier references per window."""
        for block, _ in self.sections(packed, context, references=references):
            yield block

    def sections(self, packed, context=8192, *, references=True):
        """Also expose the normalized source of each *original* window for augmentation."""
        if not 8 <= context < 32768:
            raise ValueError("Invalid context for 16-bit score indices")
        rows = self.prepare(packed)
        bars = np.flatnonzero(rows[:, 0] == self.bar)
        marks = np.flatnonzero(self.meter[rows[:, 0]])
        if (
            not len(bars)
            or bars[0]
            or not np.array_equal(marks, bars + 1)
            or len(rows) != 2 * len(bars) + (rows[:, 0] == self.note).sum()
        ):
            raise ValueError("Expected a time signature after every bar")
        boundaries = np.r_[bars, len(rows)]
        start = 0
        while start < len(bars):
            stop = min(start + MAX_BARS, len(bars))
            while True:
                section = rows[boundaries[start] : boundaries[stop]]
                block, cost = self._encode(
                    section, start != 0, stop < len(bars), references
                )
                if len(block) <= context:
                    break
                # Header length is non-increasing as the final bars are dropped.
                length = int(
                    np.searchsorted(
                        cost, context - (len(block) - cost[-1]), side="right"
                    )
                )
                if length == 0:
                    if stop - start == 1:
                        raise ValueError("A single bar exceeds context")
                    length = 1
                stop = start + length
            yield block, section
            start = stop

    def _encode(self, rows, continuation, more, references):
        meter = self.meter[rows[:, 0]]
        meter = meter[meter != 0]
        n_bars = len(meter)
        mask = rows[:, 0] == self.note
        measures = (rows[:, 0] == self.bar).cumsum()[mask] - 1
        notes = rows[mask]
        pg = self.program[notes[:, 2]]
        palette = np.unique(pg)
        key = measures * (PROGRAMS + 1) + pg
        group, owner, lengths = np.unique(key, return_inverse=True, return_counts=True)
        bar, program = np.divmod(group, PROGRAMS + 1)
        order = np.argsort(owner, kind="stable")
        owner = owner[order]
        notes = notes[order]
        attrs = np.column_stack(
            (
                self.position[notes[:, 1]],
                self.pitch[notes[:, 3]],
                self.velocity[notes[:, 4]],
                self.duration[notes[:, 5]],
            )
        )
        if (attrs <= 0).any() or (pg == 0).any():
            raise ValueError("Note contains an unsupported field")
        starts = lengths.cumsum() - lengths
        lag = np.zeros(len(group), dtype=np.int16)
        root = np.arange(len(group))
        if references:
            recent = {}
            for i, (t, p, a, n) in enumerate(zip(bar, program, starts, lengths)):
                key = (p, meter[t], attrs[a : a + n].tobytes())
                previous = recent.get(key)
                if previous is not None and t - bar[previous] <= MAX_LAG:
                    lag[i] = t - bar[previous]
                    root[i] = root[previous]
                recent[key] = i
        explicit = lengths * (lag == 0)
        costs = np.ones(n_bars, dtype=np.int64)
        np.add.at(costs, bar, explicit + 1)
        offset = 2 + len(palette)
        end = costs.cumsum()
        out = np.zeros((int(end[-1]) + offset + 1, COLUMNS), dtype=np.int16)
        out[0, KIND] = CONT if continuation else BOS
        out[1, :2] = PLAN, n_bars
        if self.profile:
            from .score_profile import encode

            out[1, B] = encode(lag[program != DRUM])
        out[2:offset, KIND] = DECLARE
        out[2:offset, A] = palette
        out[-1, KIND] = MORE if more else EOS
        bar_row = offset + end - costs
        out[bar_row, KIND] = BAR
        out[bar_row, A] = meter
        track = offset + bar + 1 + np.arange(len(group)) + explicit.cumsum() - explicit
        out[track, KIND] = TRACK
        out[track, A] = program
        out[track, B] = NEW + lag
        out[track, PROGRAM] = program
        out[track, LINK] = np.where(lag != 0, track[root], 0)
        out[track, COUNT] = np.where(lag != 0, lengths, 0)
        direct = lag[owner] == 0
        npos = (track[owner] + 1 + np.arange(len(notes)) - starts[owner])[direct]
        out[npos, KIND] = NOTE
        out[npos, A : DURATION + 1] = attrs[direct]
        out[npos, PROGRAM] = program[owner[direct]]
        out[npos, LINK] = track[owner[direct]]
        out[npos, COUNT] = 1
        index = (out[offset:-1, KIND] == BAR).cumsum()
        out[offset:-1, MEASURE] = index
        out[offset:-1, LEFT] = np.minimum(FINAL_BARS + 1, n_bars - index + 1)
        if not np.all(out[:, KIND]) or int(out[:, COUNT].sum()) != len(notes):
            raise ValueError("Score encoding lost an event")
        return out, end

    def decode(self, score, *, partial=False):
        """Expand references using *only* the five predicted columns, then merge tracks."""
        x = np.asarray(score)
        if (
            x.ndim != 2
            or x.shape[1] < 5
            or len(x) < 3
            or x[0, KIND] not in (BOS, CONT)
            or x[1, KIND] != PLAN
        ):
            raise ValueError("Expected a score header")
        length = int(x[1, A])
        if not 1 <= length <= MAX_BARS:
            raise ValueError("Invalid score length")
        if self.profile:
            from .score_profile import PAIRS

            if not 1 <= x[1, B] <= len(PAIRS):
                raise ValueError("Missing or invalid reuse profile")
        palette = []
        bars = []
        tracks = {}
        pg = 0
        writing = False
        ended = False
        for kind, a, b, v, d in x[2:, :5].astype(int).tolist():
            if kind == PAD and ended:
                continue
            if ended:
                raise ValueError("Events after end of score")
            if kind not in (NOTE, BAR, TRACK, DECLARE, EOS, MORE):
                raise ValueError("Unknown event")
            if kind != NOTE and writing and not bars[-1][1][pg]:
                raise ValueError("Empty track")
            if kind in (MORE, EOS):
                ended = True
                continue
            if kind == DECLARE:
                minimum = palette[-1] + 1 if palette else self.first_program
                if bars or not minimum <= a <= self.last_program:
                    raise ValueError("Invalid instrument declaration")
                palette.append(a)
            elif kind == BAR:
                if not 1 <= a < len(self.meters) or len(bars) >= length:
                    raise ValueError("Invalid meter or too many bars")
                bars.append((a, {}))
                pg, writing = 0, False
            elif kind == TRACK:
                if (
                    not bars
                    or a not in palette
                    or a <= pg
                    or not NEW <= b <= NEW + MAX_LAG
                ):
                    raise ValueError("Invalid track or undeclared instrument")
                pg = a
                writing = b == NEW
                part = []
                if not writing:
                    ref = len(bars) - (b - NEW)
                    if (ref, pg) not in tracks or bars[ref - 1][0] != bars[-1][0]:
                        raise ValueError(
                            "Reference must point to an earlier part with the same meter"
                        )
                    part = tracks[ref, pg]
                bars[-1][1][pg] = tracks[len(bars), pg] = part
            elif kind == NOTE:
                if (
                    not writing
                    or not 1 <= a <= self.limits[bars[-1][0]]
                    or not 1 <= b <= (DRUMS if pg == DRUM else PITCHES)
                    or not 1 <= v <= DYNAMICS
                    or not 1 <= d <= DURATIONS
                ):
                    raise ValueError("Invalid note")
                part = bars[-1][1][pg]
                if part and (a, b) <= part[-1][:2]:
                    raise ValueError("Unsorted or duplicated note")
                part.append((a, b, v, d))
        if (not ended and not partial) or (ended and len(bars) != length):
            raise ValueError("Incorrect score length or missing EOS")
        result = []
        for meter, parts in bars:
            result.extend(
                ([self.bar, 0, 0, 0, 0, 0], [self.meters[meter], 0, 0, 0, 0, 0])
            )
            events = []
            for p, fragment in parts.items():
                pitch = self.drums if p == DRUM else self.pitches
                events.extend(
                    (
                        self.note,
                        self.positions[a],
                        self.programs[p],
                        pitch[b],
                        self.velocities[v],
                        self.durations[d],
                    )
                    for a, b, v, d in fragment
                )
            result.extend(sorted(events))
        return np.asarray(result, dtype=np.int16).reshape(-1, 6)
