"""Do different instruments change together at the bar line?

Use only pairs of instruments playing in both bars of an adjacent pair.
Compare same-bar similarities with the counterfactual that swaps one
instrument's two bars. A static backing loop has zero gain; a changing
ensemble may score lower or higher than the swapped control.
"""

import numpy as np


def bar_exchange(profiles, meter):
    """Mean cosine over all eligible instrument pairs, before and after the swap."""
    norms = np.linalg.norm(profiles, axis=-1, keepdims=True)
    unit = profiles / np.where(norms > 0, norms, 1)
    valid = (norms[:-1] > 0) & (norms[1:] > 0)
    valid &= (meter[:-1] == meter[1:])[:, None, None]
    counts = valid.sum(axis=1)
    # Use ordered pairs. An unordered pair has two same-bar comparisons
    # and two crossed comparisons, so the two denominators are identical.
    pairs = int((counts * (counts - 1)).sum())
    if not pairs:
        return None, None, 0
    a, b = unit[:-1] * valid, unit[1:] * valid

    def off_diagonal(x, y):
        return ((x.sum(1) * y.sum(1)).sum() - (x * y).sum()) / pairs

    same = (off_diagonal(a, a) + off_diagonal(b, b)) * 0.5
    swap = off_diagonal(a, b)
    return float(same), float(swap), pairs // 2


def coordination(meter, bar, pg, pos, pitch):
    """Profiles count pitched attacks by pitch class, or occupied grid positions."""
    n = len(meter)
    _, group = np.unique(pg, return_inverse=True)
    voices = int(group.max(initial=-1) + 1)
    chroma = np.zeros((n, voices, 12))
    melody = pg >= 0
    np.add.at(
        chroma,
        (bar[melody], group[melody], pitch[melody] % 12),
        1,
    )
    rhythm = np.zeros((n, voices, int(pos.max(initial=0)) + 1))
    rhythm[bar, group, pos] = 1
    result = {}
    for kind, x in [("chroma", chroma), ("onset", rhythm)]:
        actual, altered, pairs = bar_exchange(x, meter)
        result[kind + "_comparisons"] = pairs
        for axis, value in [("same", actual), ("swap", altered)]:
            result[kind + "_" + axis] = value
        result[kind + "_gain"] = actual - altered if pairs else None
    return result
