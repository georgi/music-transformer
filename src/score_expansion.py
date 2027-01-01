"""Write out selected exact references while keeping the sounding score fixed."""

import random
from itertools import islice

import numpy as np
import torch

from . import score_codec as sc

VERSION = 1


def expand(rows, selected):
    """Return the less compressed score and the new index of each original row.

    The lag field points to the most recent performance. LINK points all
    the way back to its written notes. Writing out a performance starts
    another source for subsequent uses, including after the edited region.
    """
    x = np.asarray(rows)
    selected = np.asarray(selected)
    if (
        x.ndim != 2
        or x.shape[1] != sc.COLUMNS
        or selected.dtype != bool
        or selected.shape != (len(x),)
        or np.any(selected & ((x[:, 0] != sc.TRACK) | (x[:, sc.B] <= sc.NEW)))
    ):
        raise ValueError("Select only reference headers with a boolean mask")
    add = np.where(selected, x[:, sc.COUNT], 0)
    position = np.arange(len(x)) + add.cumsum() - add
    size = int(len(x) + add.sum())
    if size > np.iinfo(x.dtype).max:
        raise ValueError("Expanded score exceeds the link index range")
    new = np.empty((size, sc.COLUMNS), dtype=x.dtype)
    new[position] = x
    notes = x[:, sc.KIND] == sc.NOTE
    new[position[notes], sc.LINK] = position[x[notes, sc.LINK]]
    roots = {}
    for i in np.flatnonzero(x[:, sc.KIND] == sc.TRACK):
        j = int(position[i])
        bar, program, lag = (int(x[i, c]) for c in (sc.MEASURE, sc.A, sc.B))
        lag -= sc.NEW
        root = j
        if selected[i]:
            origin = int(x[i, sc.LINK])
            end = origin + 1 + int(add[i])
            body = x[origin + 1 : end]
            if (
                not 0 < origin < i
                or end > i
                or not len(body)
                or not np.all(body[:, sc.KIND] == sc.NOTE)
                or not np.all(body[:, sc.LINK] == origin)
                or not np.all(body[:, sc.PROGRAM] == program)
            ):
                raise ValueError("Reference must resolve to a previous written part")
            new[j, [sc.B, sc.LINK, sc.COUNT]] = sc.NEW, 0, 0
            written = new[j + 1 : j + 1 + len(body)]
            written[:] = body
            written[:, sc.MEASURE] = bar
            written[:, sc.LEFT] = x[i, sc.LEFT]
            written[:, sc.LINK] = j
        elif lag:
            root = roots[bar - lag, program]
            new[j, sc.LINK] = root
        roots[bar, program] = root
    return new, position


def variant(raw, context, seed):
    """Hide some pitched references from the input, never from the targets.

    Draw one eight-bar span in each 24-bar group, using only the already
    declared length. Leave at least four ordinary bars before, between and
    after the spans. Reject the whole variant if it would need a new crop.
    """
    bars = int(np.count_nonzero(raw[:, sc.KIND] == sc.BAR))
    rng = random.Random(seed)
    span = np.zeros(bars + 1, dtype=np.int16)
    for group in range(5, bars - 10, 24):
        start = rng.randint(group, min(group + 12, bars - 11))
        span[start : start + 8] = group
    select = (
        (raw[:, sc.KIND] == sc.TRACK)
        & (raw[:, sc.A] != sc.DRUM)
        & (raw[:, sc.B] > sc.NEW)
        & (span[raw[:, sc.MEASURE]] != 0)
    )
    extra = int(raw[select, sc.COUNT].sum())
    if not extra:
        return None, {"empty": 1}
    if len(raw) + extra > context:
        return None, {"overflow": 1}
    expanded, indices = expand(raw, select)
    # Metadata is never embedded. At original rows restore the original
    # label for B. At new rows mask every loss, including the event kind.
    tags = np.full(len(expanded), -1, dtype=raw.dtype)
    tags[indices] = 0
    tags[indices[select]] = raw[select, sc.B]
    return np.column_stack((expanded, tags)), {
        "spans": len(np.unique(span[raw[select, sc.MEASURE]])),
        "references": int(select.sum()),
        "input_notes": extra,
    }


def targets(batch):
    """Align the unmodified next-event supervision to the longer input."""
    tags = batch[:, 1:, sc.COLUMNS]
    labels = batch[:, 1:, : sc.COLUMNS].masked_fill((tags < 0).unsqueeze(-1), sc.PAD)
    labels[..., sc.B] = torch.where(tags > 0, tags, labels[..., sc.B])
    return labels


def loss(model, batch):
    hidden = model.hidden(batch[:, :-1, : sc.COLUMNS])
    return sum(model.losses(hidden, targets(batch)))


def schedule_stats(rows, indices, total):
    stats = {"expanded_windows": 0, "spans": 0, "references": 0, "input_notes": 0}
    for key in islice(indices, total):
        if len(key) == 3:
            stats["expanded_windows"] += 1
            for k, value in rows.edits[key[0]].items():
                stats[k] += value
    return {
        "version": VERSION,
        "variants": len(rows.variants),
        "variants_sha256": rows.variants_sha,
        "extra_targets": 0,
        **stats,
    }
