"""Model views of the original MIDI events. Never rewrite the source cache."""

from collections.abc import Mapping
from typing import Literal

import numpy as np

View = Literal["original", "unique", "ordered"]
VIEWS = ("original", "unique", "ordered")


def note_keys(rows, vocab: Mapping[str, int]):
    """Group notes at one onset without joining the same position in two bars."""
    indices = np.flatnonzero(rows[:, 0] == vocab["MASK_None"])
    fields = rows[indices, 1:4].astype(np.int64)
    # A fresh onset also starts after a silent measure or a meter change.
    new = (
        np.r_[True, (np.diff(indices) > 1) | (np.diff(fields[:, 0]) != 0)]
        if len(indices)
        else np.array([], dtype=bool)
    )
    onset = new.cumsum()
    base = len(vocab) + 1
    keys = (onset * base + fields[:, 1]) * base + fields[:, 2]
    return indices, keys


def normalize(rows, vocab: Mapping[str, int], view: View):
    """Keep the first note for a (time, program, pitch) key.

    Both cleaned views contain the same notes, velocities and durations.
    'ordered' sorts each onset by program ID then pitch ID. In this REMI
    vocabulary the drum program follows the pitched instruments.
    """
    if view not in VIEWS:
        raise ValueError(f"Unknown training view: {view}")
    if view == "original":
        return rows
    idx, keys = note_keys(rows, vocab)
    if not len(idx):
        return rows
    _, first = np.unique(keys, return_index=True)
    mask = np.ones(len(rows), dtype=bool)
    mask[idx] = False
    mask[idx[first]] = True
    result = rows[mask]
    if view == "ordered":
        result[result[:, 0] == vocab["MASK_None"]] = rows[idx[first]]
    return result


def normalized_songs(rows, lengths, vocab, view: View):
    if view not in VIEWS:
        raise ValueError("Invalid training view")
    for song in np.split(rows, lengths.cumsum()[:-1]):
        yield normalize(song, vocab, view)
