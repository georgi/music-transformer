"""Generate the instrument entrances and reuse decisions separately from the notes.

The arranger never reads a note. The player sees only the headers already
reached, and chooses when each new part ends. Both priors are pretrained on
the original examples and can be evaluated independently.
"""

import numpy as np

from . import score_codec as sc
from .score_sampling import ScoreSampler, ScoreState

VERSION = 1


def headers(raw, *, counts=False):
    """Project a plain score onto its ordered subsequence of non-note events.

    LINK still addresses the original TRACK inside this shorter stream.
    COUNT is never embedded. At training time only, transfer the note counts
    to the owning TRACK so the denominator matches the full model exactly.
    The inference version counts parts, since note lengths are not yet known.
    """
    if raw.ndim != 2 or raw.shape[1] != sc.COLUMNS or not len(raw):
        raise ValueError("Expected unpadded score rows")
    kind = raw[:, sc.KIND]
    if kind[0] not in (sc.BOS, sc.CONT) or np.any((kind <= sc.PAD) | (kind > sc.MORE)):
        raise ValueError("Expected a plain score without an outline or padding")
    note = kind == sc.NOTE
    keep = ~note
    compact = raw[keep]
    index = np.cumsum(keep) - 1
    links = raw[:, sc.LINK]
    if (
        np.any(links < 0)
        or np.any(links >= len(raw))
        or np.any((links != 0) & (links >= np.arange(len(raw))))
        or np.any((note | (links != 0)) & (kind[links] != sc.TRACK))
    ):
        raise ValueError("Expected links to preceding part definitions")
    compact[:, sc.LINK] = index[compact[:, sc.LINK]]
    if counts:
        np.add.at(compact[:, sc.COUNT], index[links[note]], raw[note, sc.COUNT])
        if compact[:, sc.COUNT].sum() != raw[:, sc.COUNT].sum():
            raise ValueError("Overflow in expanded note counts")
    else:
        compact[:, sc.COUNT] = compact[:, sc.KIND] == sc.TRACK
    return compact


class ArrangementState(ScoreState):
    def push(self, kind, a=0, b=0, velocity=0, duration=0):
        if kind == sc.NOTE:
            raise ValueError("Only the player writes notes")
        row = super().push(kind, a, b, velocity, duration)
        if kind == sc.TRACK and b == sc.NEW:
            self.writing = False
            self.sizes[self.root] = row[sc.COUNT] = 1
            self.notes += 1
        return row


def verify_plan(plan, codec):
    """Replay the same legality and root-resolution rules used at inference."""
    state = ArrangementState(codec, continuation=plan[0, sc.KIND] == sc.CONT)
    if state.rows[0] != plan[0].tolist():
        raise ValueError("Unexpected arrangement start")
    for i, row in enumerate(plan[1:].tolist(), 1):
        if not state.allows(*row[:5]) or state.push(*row[:5]) != row:
            raise ValueError(f"Unreachable arrangement decision at row {i}")
    return state


class Arranger(ScoreSampler):
    def __init__(self, model, codec, seed, policy, **kwargs):
        super().__init__(model, codec, seed, policy, **kwargs)
        if (
            model.parts
            or model.outline
            or model.profile
            or model.vertical
            or model.pointer
        ):
            raise ValueError("Use a structural checkpoint without note features")
        self.state = ArrangementState(codec)


class Player(ScoreSampler):
    """Choose whether to keep writing, then take the next sampled header.

    On finishing a new part we pool the player's probabilities for all
    allowed exits. The identity of the next header comes from the arranger.
    We never condition a pitch or stopping decision on future headers.
    """

    def __init__(self, model, codec, seed, policy, *, plan, **kwargs):
        super().__init__(model, codec, seed, policy, **kwargs)
        if model.outline or model.profile or not policy.references:
            raise ValueError("Use an unconditioned note player with references")
        if self.trace is not None:
            raise ValueError("Record the arranger's trace for structural decisions")
        if self.state.rows[0] != plan[0].tolist():
            raise ValueError("Plan and score starts differ")
        self.plan = plan
        self.cursor = 0

    def draw(self, scores, allowed, *, kind=None, field=0, program=None, shift=None):
        if kind == sc.NOTE:
            return super().draw(
                scores, allowed, kind=kind, field=field, program=program, shift=shift
            )
        if field == sc.KIND:
            if (
                sc.NOTE in allowed
                and super().draw(scores, allowed, shift=shift) == sc.NOTE
            ):
                return sc.NOTE
            self.cursor += 1
            if self.cursor >= len(self.plan):
                raise ValueError("Exhausted arrangement before score ended")
        row = self.plan[self.cursor]
        if field and kind != row[sc.KIND]:
            raise ValueError("Arrangement and player lost alignment")
        value = int(row[field])
        if value not in allowed:
            raise ValueError(f"Unreachable planned field at header {self.cursor}")
        return value
