"""Reorchestrate a returning line without changing the played notes.

Only the training loader calls this transform. Discover a genuine return
in one normalized score window and move the later phrase to another
instrument. Preserve the recorded continuation, including its variations.
Recompute every reference and declaration from the edited performance.
"""

import random
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import score_codec as sc

VERSION = 1
ATTACKS = 12

# A conservative working register for potential soloists, in sounding MIDI
# pitches. General MIDI program numbers here are zero based. These are
# augmentation choices, not limits on the model or the original performers.
SOLOISTS = {
    0: (44, 91),
    4: (45, 88),
    11: (53, 89),
    24: (40, 81),
    25: (40, 81),
    26: (40, 83),
    27: (40, 84),
    40: (55, 93),
    41: (48, 82),
    42: (36, 76),
    56: (54, 82),
    64: (56, 87),
    65: (50, 80),
    66: (44, 76),
    68: (58, 89),
    71: (50, 88),
    73: (60, 92),
    80: (48, 88),
    81: (48, 88),
}


@dataclass(frozen=True)
class Answer:
    # Bar numbers are zero based. "stop" is exclusive.
    source: int
    start: int
    stop: int
    program: int
    soloist: int
    existing: bool
    attacks: int
    offset: int
    changed_tail: bool


def hooks(ticks, pitch):
    """Match a contiguous line with the same pitches and onsets after a gap.

    Return indices into one time-sorted instrument. A doubling at another
    pitch on any matched attack makes the line ineligible. Require that the
    *last* occurrence was at least eight bars earlier, even for an ostinato.
    """
    if len(ticks) < ATTACKS * 2:
        return
    clock = sliding_window_view(ticks, ATTACKS)
    gaps = np.diff(clock, axis=1)
    first, last = clock[:, 0], clock[:, -1]
    good = (
        (gaps.min(1) > 0)
        & (gaps.max(1) <= 8)
        & (last - first >= 12)
        & (last - first < 64)
        & (first // 16 != last // 16)
    )
    good[1:] &= first[1:] != first[:-1]
    good[:-1] &= last[:-1] != last[1:]
    starts = np.flatnonzero(good)
    if not len(starts):
        return
    times = clock[starts] - (first[starts, None] // 16) * 16
    pitches = sliding_window_view(pitch, ATTACKS)[starts]
    # One bit per pitch class. Ignore monotone figures and plain triads.
    mask = np.bitwise_or.reduce(1 << (pitches.astype(np.int32) % 12), axis=1)
    keys = (times * 128 + pitches).astype("<u2")
    recent = {}
    seen = set()
    for i, classes, key in zip(starts.tolist(), mask.tolist(), keys, strict=True):
        if classes.bit_count() < 4:
            continue
        key = key.tobytes()
        j = recent.get(key)
        recent[key] = i
        if j is None:
            continue
        a, b = int(first[j] // 16), int(first[i] // 16)
        if b - a < 8 or b - a > sc.MAX_LAG or first[i] - last[j] < 4 * 16:
            continue
        if (a, b) not in seen:
            seen.add((a, b))
            yield j, i


def _span(ticks, ends, start, stop):
    """Reject a change of voice in the middle of a held note."""
    lo, hi = ticks.searchsorted((16 * start, 16 * stop))
    if (ends[:lo] > start * 16).any() or (ends[lo:hi] > stop * 16).any():
        return None
    return slice(lo, hi)


class Reorchestrate:
    def __init__(self, codec):
        self.codec = codec
        self.meter = codec.vocab["TimeSig_4/4"]
        self.pitch = np.zeros_like(codec.pitch)
        self.duration = np.zeros_like(codec.duration)
        for key, i in codec.vocab.items():
            kind, _, value = key.partition("_")
            if kind == "Pitch":
                self.pitch[i] = int(value)
            if kind == "Duration":
                beats, rest, units = map(int, value.split("."))
                if units != 4:
                    raise ValueError("Answer extraction requires sixteenth-note ticks")
                self.duration[i] = 4 * beats + rest

    def choose(self, section, seed):
        codec = self.codec
        bar_marks = section[:, 0] == codec.bar
        bars = np.flatnonzero(bar_marks)
        if len(bars) < 12 or not np.all(section[bars + 1, 0] == self.meter):
            return None
        note = section[:, 0] == codec.note
        notes = section[note]
        pg = codec.program[notes[:, 2]] - 2
        time = 16 * (bar_marks.cumsum()[note] - 1) + codec.position[notes[:, 1]] - 1
        end = time + self.duration[notes[:, 5]]
        pitches = self.pitch[notes[:, 3]]
        palette = set(pg.tolist())
        rng = random.Random(seed)
        candidates = []
        for p in sorted(palette):
            if not (0 <= p < 32 or 40 <= p < 88):
                continue
            idx = np.flatnonzero(pg == p)
            ticks, pitch = time[idx], pitches[idx]
            for a, b in hooks(ticks, pitch):
                candidates.append((p, idx, a, b))
        rng.shuffle(candidates)
        fallback = None
        for p, idx, a, b in candidates:
            ticks, ends, pitch = time[idx], end[idx], pitches[idx]
            source, start = int(ticks[a] // 16), int(ticks[b] // 16)
            for length in (4, 8, 6, 5, 3):
                stop = start + length
                if stop > len(bars) or source + length > start - 4:
                    continue
                span = _span(ticks, ends, start, stop)
                if span is None or span.stop <= b + ATTACKS:
                    continue
                # A line, not a simultaneous chord or a collection of voices.
                when, what = ticks[span], pitch[span]
                if (np.diff(when) <= 0).any() or when[-1] < (stop - 2) * 16:
                    continue
                low, high = int(what.min()), int(what.max())
                if np.median(what) < 56:
                    continue
                sounding = set(pg[(time < 16 * stop) & (end > 16 * start)].tolist())
                possible = [
                    q
                    for q, (floor, ceiling) in SOLOISTS.items()
                    if q not in sounding
                    and floor <= low
                    and high <= ceiling
                    and q // 8 != p // 8
                ]
                if not possible:
                    continue
                reuse = [q for q in possible if q in palette]
                q = rng.choice(reuse or possible)
                # Compare the real tails after the common twelve attacks.
                sa = slice(a + ATTACKS, ticks.searchsorted(16 * (source + length)))
                sb = slice(b + ATTACKS, span.stop)
                different = not (
                    np.array_equal(pitch[sa], pitch[sb])
                    and np.array_equal(ticks[sa] + 16 * (start - source), ticks[sb])
                )
                choice = Answer(
                    source,
                    start,
                    stop,
                    p,
                    q,
                    q in palette,
                    len(what),
                    int(ticks[b] % 16),
                    different,
                )
                if different:
                    return choice
                if fallback is None:
                    fallback = choice
        return fallback

    def edit(self, section, answer):
        codec = self.codec
        pg = codec.program[section[:, 2]] - 2
        bar = (section[:, 0] == codec.bar).cumsum() - 1
        inside = (bar >= answer.start) & (bar < answer.stop)
        swap = inside & (pg == answer.program) & (section[:, 0] == codec.note)
        if swap.sum() != answer.attacks or (inside & (pg == answer.soloist)).any():
            raise ValueError("Incompatible answer and source window")
        edited = section.copy()
        edited[swap, 2] = codec.programs[answer.soloist + 2]
        return edited
