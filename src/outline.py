"""One predicted outline event per bar, before any track or note.

Fields are the lag of a similar earlier bar, coarse harmony, number of
active instruments and note-density bin. These are prediction targets in
pretraining and model samples in generation. Nothing is supplied at inference.
"""

import numpy as np

from . import score_codec as sc

VERSION = 1
OUTLINE = sc.MORE + 1
NO_TONE = 1
OPEN, MAJOR, MINOR = range(3)
HARMONIES = 1 + 12 * 3
DENSITY_EDGES = (1, 5, 9, 13, 17, 25, 33, 49, 65, 81, 97)
DENSITIES = len(DENSITY_EDGES) + 1


def similar_bars(measure, keys, meter):
    """Most similar previous bar with Jaccard >= .60. Prefer recent ties.

    Each set contains the onset, program and pitch of each melodic note.
    Packing them as integer bit sets makes intersections fast even for a
    full arrangement. Percussion alone cannot label a section as a reprise.
    """
    n = len(meter)
    lag = np.zeros(n, dtype=np.int16)
    if not len(keys):
        return lag
    values, ids = np.unique(keys, return_inverse=True)
    mask = np.zeros((n, len(values)), np.uint8)
    mask[measure, ids] = 1
    bits = [int.from_bytes(row, "little") for row in np.packbits(mask, axis=1)]
    counts = [x.bit_count() for x in bits]
    recent = {}
    meters = meter.tolist()
    for i, current in enumerate(bits):
        if not current:
            continue
        key = (current, meters[i])
        last = recent.get(key)
        recent[key] = i
        if last is not None and i - last <= sc.MAX_LAG:
            lag[i] = i - last
            continue
        size = counts[i]
        best, denom = 0, 1
        for j in range(i - 1, max(-1, i - sc.MAX_LAG - 1), -1):
            if meters[i] != meters[j] or not bits[j]:
                continue
            shared = (current & bits[j]).bit_count()
            union = size + counts[j] - shared
            if 5 * shared >= 3 * union and shared * denom > best * union:
                best, denom = shared, union
                lag[i] = i - j
    return lag


def harmony(measure, pitch, weights, n):
    """An attack-weighted pitch-class summary, without chord annotations.

    The lowest pitch breaks ties so rotating all pitches rotates the label.
    A root with no prominent third is left open. The label describes all
    the pitched material in the bar, including the melody.
    """
    hist = np.zeros((n, 12), dtype=np.float64)
    np.add.at(hist, (measure, pitch % 12), weights)
    bass = np.full(n, 128, int)
    np.minimum.at(bass, measure, pitch)
    total = hist.sum(1)
    roots = (bass[:, None] + np.arange(12)) % 12

    def at(offset):
        return np.take_along_axis(hist, (roots + offset) % 12, axis=1)

    minor, major = at(3), at(4)
    third = np.maximum(minor, major)
    score = at(0) + 0.95 * at(7) + 0.9 * third
    score[:, 0] += 0.1 * total
    j, k = np.arange(n), score.argmax(1)
    quality = np.where(
        third[j, k] < 0.1 * total,
        OPEN,
        np.where(major[j, k] >= minor[j, k], MAJOR, MINOR),
    )
    return np.where(total > 0, 2 + roots[j, k] + 12 * quality, NO_TONE)


def transpose(code, semitones):
    """Rotate a pitched harmony code. The caller excludes NO_TONE."""
    return 2 + 12 * ((code - 2) // 12) + (code - 2 + semitones) % 12


class OutlineCodec(sc.ScoreCodec):
    outline = True

    def __init__(self, vocab, *, profile=False):
        super().__init__(vocab, profile=profile)
        self.midi = np.zeros(len(vocab) + 1, int)
        for k, i in vocab.items():
            if k.startswith("Pitch_"):
                self.midi[i] = int(k.split("_")[1])

    def features(self, rows):
        meters = self.meter[rows[:, 0]]
        meters = meters[meters > 0]
        n = len(meters)
        mask = rows[:, 0] == self.note
        notes = rows[mask]
        bar = (rows[:, 0] == self.bar).cumsum()[mask] - 1
        pg = self.program[notes[:, 2]]
        active = np.zeros((n, sc.PROGRAMS + 1), bool)
        active[bar, pg] = True
        density = np.bincount(bar, minlength=n)
        melodic = pg != sc.DRUM
        t = bar[melodic]
        onsets = self.position[notes[melodic, 1]].astype(int) - 1
        durations = self.duration[notes[melodic, 5]].astype(int)
        pitch = self.midi[notes[melodic, 3]]
        keys = (onsets * (sc.PROGRAMS + 1) + pg[melodic]) * 128 + pitch
        within = np.minimum(durations, np.asarray(self.limits)[meters[t]] - onsets)
        if (within <= 0).any():
            raise ValueError("Invalid outline onset or duration")
        weights = np.sqrt(within) * np.where(onsets % 4 == 0, 1.3, 1.0)
        f = np.zeros((n, sc.COLUMNS), np.int16)
        f[:, sc.KIND] = OUTLINE
        f[:, sc.A] = sc.NEW + similar_bars(t, keys, meters)
        f[:, sc.B] = harmony(t, pitch, weights, n)
        f[:, sc.VELOCITY] = np.minimum(active.sum(1) + 1, sc.DYNAMICS)
        f[:, sc.DURATION] = np.searchsorted(DENSITY_EDGES, density, side="right") + 1
        f[:, sc.MEASURE] = np.arange(1, n + 1)
        f[:, sc.LEFT] = np.minimum(sc.FINAL_BARS + 1, n + 1 - f[:, sc.MEASURE])
        return f

    def _encode(self, rows, continuation, more, references):
        score, costs = super()._encode(rows, continuation, more, references)
        guide = self.features(rows)
        first = int(np.flatnonzero(score[:, sc.KIND] == sc.BAR)[0])
        score[score[:, sc.LINK] > 0, sc.LINK] += len(guide)
        return np.concatenate([score[:first], guide, score[first:]]), costs + np.arange(
            1, len(guide) + 1
        )

    def decode(self, score, *, partial=False):
        x = np.asarray(score)
        if x.ndim != 2 or len(x) < 3 or x.shape[1] < 5:
            raise ValueError("Expected an outline header")
        guide = x[:, sc.KIND] == OUTLINE
        start = 2 + int((x[:, sc.KIND] == sc.DECLARE).sum())
        n = int(x[1, sc.A])
        if (not partial or start + n < len(x)) and guide.sum() != n:
            raise ValueError("Outline length differs from plan")
        if not np.array_equal(
            np.flatnonzero(guide), np.arange(start, min(len(x), start + n))
        ):
            raise ValueError("Expected a contiguous outline before the first bar")
        rows = x[guide]
        if len(rows):
            bounds = [sc.MAX_LAG + 1, HARMONIES, sc.DYNAMICS, DENSITIES]
            if ((rows[:, 1:5] <= 0) | (rows[:, 1:5] > bounds)).any() or (
                rows[:, sc.A] > np.arange(1, len(rows) + 1)
            ).any():
                raise ValueError("Invalid outline field or lag")
        return super().decode(x[~guide], partial=partial)
