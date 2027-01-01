"""Use a planned source as a set of editable note suggestions.

A written part may borrow the next onset, the first available pitch at
the chosen onset, or the dynamics and length of a matching attack. Each
suggestion refers only to the same instrument in an earlier, complete
bar of the same meter. A learned residual controls each field separately.
No new token, deterministic copy, or external plan is required.
"""

from bisect import bisect_left, bisect_right

import torch
from torch import nn

from . import outline as ol
from . import score_codec as sc

VERSION = 1
SPAN = sc.PITCHES + 1
STRIDE = (sc.POSITIONS + 1) * SPAN


def sources(target):
    """Map each new track in a shifted target to an earlier written track.

    Track IDs are one-based offsets here. The first target is the PLAN, so
    these are also the raw LINK values plus the batch offset. Lookups never
    read the current track's reuse decision.
    """
    batch, size = target.shape[:2]
    flat = target.flatten(0, 1)
    kind = flat[:, sc.KIND]

    def table(event):
        j = torch.where(kind == event)[0]
        result = target.new_zeros(batch, sc.MAX_BARS + 1)
        result[j // size, flat[j, sc.MEASURE]] = flat[j, sc.A]
        return result

    idx = torch.where(kind == sc.TRACK)[0]
    row = flat[idx]
    b = idx // size
    bar, program, link = row[:, sc.MEASURE], row[:, sc.A], row[:, sc.LINK]
    lag = (table(ol.OUTLINE)[b, bar] - sc.NEW).clamp_min(0)
    before = (bar - lag).clamp_min(0)
    meter = table(sc.BAR)
    # A previous reference exposes the root of its original, closed part.
    roots = target.new_zeros(batch, sc.MAX_BARS + 1, sc.PROGRAMS + 1)
    roots[b, bar, program] = torch.where(link > 0, b * size + link, idx + 1)
    valid = (before > 0) & (before < bar) & (program != sc.DRUM)
    valid &= meter[b, bar] == meter[b, before]
    source = target.new_zeros(batch * size + 1)
    source[idx + 1] = torch.where(valid, roots[b, before, program], 0)
    return source


def suggestions(target):
    """Four causal hints for each pitched note in a batch of shifted scores.

    Every source key consists of (root, onset, pitch). A binary search
    finds the next source attack strictly after the last played attack.
    Only the pitch query can see the new onset. Only dynamics and length
    can see both the new onset and pitch.
    """
    size = target.size(1)
    flat = target.flatten(0, 1)
    idx = torch.where((flat[:, sc.KIND] == sc.NOTE) & (flat[:, sc.PROGRAM] != sc.DRUM))[
        0
    ]
    notes = flat[idx]
    roots = idx // size * size + notes[:, sc.LINK]
    source = sources(target)[roots]
    attack = notes[:, sc.A] * SPAN + notes[:, sc.B]
    # Notes are ordered in the codec. Sorting also handles a replay with an
    # edited chord whose pitches have changed order.
    keys, order = torch.sort(roots * STRIDE + attack)
    prev = flat[idx - 1]
    after = torch.where(
        prev[:, sc.KIND] == sc.NOTE,
        prev[:, sc.A] * SPAN + prev[:, sc.B] + 1,
        0,
    )
    limits = torch.stack(
        (after, torch.maximum(after, notes[:, sc.A] * SPAN), attack), dim=1
    )
    start = source * STRIDE
    # A sentinel outside every real track makes an empty batch valid too.
    sentinel = keys.new_full((1,), (len(flat) + 1) * STRIDE)
    keys = torch.cat((keys, sentinel))
    selected = torch.searchsorted(keys, start[:, None] + limits)
    candidates = keys[selected] - start[:, None]
    first, pitched, exact = candidates.unbind(-1)
    first = torch.where(first < STRIDE, first // SPAN, 0)
    pitch = torch.where(pitched // SPAN == notes[:, sc.A], pitched % SPAN, 0)
    values = notes[order, sc.VELOCITY : sc.DURATION + 1]
    values = torch.cat((values, values.new_zeros(1, 2)))[selected[:, 2]]
    values = torch.where((exact == attack)[:, None], values, 0)
    hints = torch.cat((first[:, None], pitch[:, None], values), 1)
    return idx, torch.where((source > 0)[:, None], hints, 0)


class SuggestedPart:
    """An incremental lookup on a sampled prefix, independent of teacher forcing."""

    def __init__(self, state):
        pg = state.program
        lag = state.guide[state.bar - 1][sc.A] - sc.NEW
        root = state.history.get((state.bar - lag, pg, state.meter)) if lag else None
        self.body = []
        if root and pg != sc.DRUM:
            self.body = state.rows[root + 1 : root + state.sizes[root] + 1]
        self.keys = [(r[sc.A], r[sc.B]) for r in self.body]
        self.next = bisect_right(self.keys, (state.position, state.pitch))

    def hint(self, field, onset=0, pitch=0):
        if field == sc.A:
            return self.keys[self.next][0] if self.next < len(self.keys) else 0
        if field == sc.B:
            j = bisect_left(self.keys, (onset, 0), self.next)
            if j < len(self.keys) and self.keys[j][0] == onset:
                return self.keys[j][1]
            return 0
        j = bisect_left(self.keys, (onset, pitch))
        if j < len(self.keys) and self.keys[j] == (onset, pitch):
            return self.body[j][field]
        return 0


class EchoHead(nn.Module):
    """A signed logit adjustment learned independently for each note field."""

    def __init__(self, dim):
        super().__init__()
        self.read = nn.ModuleList(
            nn.Sequential(nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, 1))
            for _ in range(4)
        )
        for layer in self.read:
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)

    def forward(self, logits, state, lookup, field):
        idx, suggestions = lookup
        value = suggestions[:, field - 1]
        delta = self.read[field - 1](state.flatten(0, 1)[idx])[:, 0]
        delta = (delta * (value > 0)).to(logits.dtype)
        dest = idx * logits.size(-1) + (value - 1).clamp_min(0)
        return logits.flatten().index_add(0, dest, delta).view_as(logits)

    def step(self, logits, state, field, value):
        if not value:
            return logits
        out = logits.clone()
        out[..., value - 1] += self.read[field - 1](state).squeeze(-1).to(out.dtype)
        return out

    def query(self, logits, state, prefix, target, field):
        """A single common source hint for a batch of hidden interventions."""
        if int(target[sc.KIND]) != sc.NOTE or int(target[sc.PROGRAM]) == sc.DRUM:
            return logits
        y = target.clone()
        # Spelling out a retrieved part can move the response's track header.
        prev = prefix[-1]
        if int(prev[sc.KIND]) == sc.TRACK:
            y[sc.LINK] = len(prefix) - 1
        elif int(prev[sc.KIND]) == sc.NOTE:
            y[sc.LINK] = prev[sc.LINK]
        else:
            raise ValueError("A note must follow its track or another note")
        raw = torch.cat((prefix[1:], y[None]))
        _, hints = suggestions(raw[None])
        return self.step(logits, state, field, int(hints[-1, field - 1]))
