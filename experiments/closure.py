"""Compare the last played bars to a similarly sized passage inside each song.

A MIDI end event cannot distinguish a musical conclusion from a sudden cut.
These descriptors make specific, audible claims about the ending. None is a
definition of a good cadence. A repeated outro or a fade may be deliberate.
"""

import numpy as np

from experiments.metrics import table


def repeating_tail(bars):
    """Last four pitched bars repeat at a local lag, with three cycles minimum."""
    if len(bars) < 8:
        return None
    for lag in range(1, 5):
        count = max(4, 2 * lag)
        if len(bars) < lag + count:
            continue
        if all(
            a and len(a & b) >= 0.8 * len(a | b)
            for a, b in zip(bars[-count:], bars[-count - lag : -lag])
        ):
            return True
    return False


FIELDS = (
    "tail_loop",
    "last_attack_hold",
    "last_attack_space",
    "last_density_ratio",
    "last_velocity_ratio",
    "middle_loop",
    "middle_attack_hold",
    "middle_attack_space",
    "middle_density_ratio",
    "middle_velocity_ratio",
)


def endings(rows, grid, *, complete=True):
    """Describe the last bar with pitched attacks and an interior control bar.

    The control is the median played bar before the last eight bars, requiring
    eight bars of history on both sides. Space to the barline and note lengths
    use notated beats. No sustain beyond a barline is added to attack spacing.
    """
    result = dict.fromkeys(FIELDS)
    if not complete:
        return result
    at = np.flatnonzero(rows[:, 0] == grid.bar)
    pitched = (rows[:, 0] == grid.note) & (grid.program[rows[:, 2]] != -1)
    if not pitched.any():
        return result
    bar = (rows[:, 0] == grid.bar).cumsum()[pitched] - 1
    if bar[0] < 0:
        raise ValueError("Pitched note before first bar")
    notes = rows[pitched]
    pos = grid.position[notes[:, 1]]
    ticks = grid.meter[rows[at + 1, 0]]
    if np.any(pos >= ticks[bar]) or np.any(pos < 0) or (ticks <= 0).any():
        raise ValueError("Invalid meter or position at ending")
    velocity = table(grid.vocab, "Velocity")[notes[:, 4]]
    if (velocity < 1).any():
        raise ValueError("Invalid velocity")
    active = np.unique(bar)
    last = int(active[-1])
    interior = active[(active >= 7) & (active <= last - 8)]

    def describe(i, middle):
        # Ignore trailing rests and drum-only bars. Retain all intervening gaps.
        start = max(0, i - 11)
        bars = [set() for _ in range(i - start + 1)]
        sl = slice(*np.searchsorted(bar, (start, i + 1)))
        for j, event in zip(bar[sl], notes[sl, 1:4].tolist()):
            bars[j - start].add(tuple(event))
        result["middle_loop" if middle else "tail_loop"] = repeating_tail(bars)
        key = "middle_" if middle else "last_"
        here = bar == i
        pulse = pos[here].max()
        lengths = grid.duration[notes[here & (pos == pulse), 5]]
        result[key + "attack_hold"] = float(np.median(lengths) / 4)
        result[key + "attack_space"] = float((ticks[i] - pulse) / 4)
        if i >= 4:
            before = (bar >= i - 4) & (bar < i)
            if before.any():
                result[key + "density_ratio"] = float(
                    (here.sum() / ticks[i]) / (before.sum() / ticks[i - 4 : i].sum())
                )
                result[key + "velocity_ratio"] = float(
                    np.mean(velocity[here]) / np.mean(velocity[before])
                )

    describe(last, False)
    if len(interior):
        describe(interior[len(interior) // 2], True)
    return result
