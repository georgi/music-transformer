"""Auxiliary bar forecasts for causal Score pretraining.

The readout sees the state immediately after a meter token, before any
instrument plays in that bar. Future music is used only to build labels.
The score likelihood and the sampler do not need this readout.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import score_codec as sc

VERSION = 1
OFFSETS = (0, 1, 3, 7)
FIELDS = ("lag", "chroma", "density")
SIZES = (sc.MAX_LAG + 2, 13, 7)
WEIGHT = 0.25


def config():
    return {"version": VERSION, "offsets": list(OFFSETS), "weight": WEIGHT}


def bars(rows):
    """Return indices of actual meter tokens. Unused slots contain zero."""
    valid = rows[..., sc.KIND] == sc.BAR
    axis = torch.arange(rows.shape[1], device=rows.device)
    positions = rows.new_zeros((rows.shape[0], sc.MAX_BARS + 1), dtype=torch.long)
    return positions.scatter_add_(1, rows[..., sc.MEASURE].long(), valid * axis)[:, 1:]


def distribution(counts):
    """Reserve category zero for a bar with no pitched instruments."""
    total = counts.sum(-1, keepdim=True)
    return torch.cat(((total == 0).float(), counts / total.clamp_min(1)), -1)


@torch.no_grad()
def labels(rows):
    """Build bar targets with the performed pitches of every borrowed part.

    Reference targets give each active player one vote. Chroma gives each
    sounding attack one vote, regardless of how its part was encoded.
    """
    b, t = rows.shape[:2]
    device = rows.device
    kind, measure = rows[..., sc.KIND], rows[..., sc.MEASURE].long()
    link = rows[..., sc.LINK].long()
    pitched = rows[..., sc.PROGRAM] > sc.DRUM
    headers = pitched & (kind == sc.TRACK)
    notes = pitched & (kind == sc.NOTE)
    lag = torch.where(headers, rows[..., sc.B].long() - sc.NEW, 0)
    width = sc.MAX_LAG + 1
    count = torch.zeros(b, (sc.MAX_BARS + 1) * width, device=device)
    count.scatter_add_(1, measure * width + lag, headers.float())
    refs = distribution(count.view(b, -1, width)[:, 1:])

    # First accumulate into the written header at LINK. For each performed
    # header, gather from its written root (possibly itself) exactly once.
    pc = (rows[..., sc.B].long() + 20) % 12
    source = torch.zeros(b, t * 12, device=device)
    source.scatter_add_(1, link * 12 + pc, notes.float())
    roots = torch.where(headers & (lag == 0), torch.arange(t, device=device), link)
    parts = source.view(b, t, 12).gather(1, roots[..., None].expand(-1, -1, 12))
    played = torch.zeros(b, sc.MAX_BARS + 1, 12, device=device)
    played.scatter_add_(
        1, measure[..., None].expand_as(parts), parts * headers[..., None]
    )
    played = played[:, 1:]
    total = played.sum(-1)
    # Empty, 1–3, 4–7, 8–15, 16–31, 32–63, or at least 64 attacks.
    bins = torch.bucketize(total, total.new_tensor((1, 4, 8, 16, 32, 64)), right=True)
    density = (bins[..., None] == torch.arange(SIZES[-1], device=device)).float()
    return refs, distribution(played), density


class Forecast(nn.Module):
    def __init__(self, width):
        super().__init__()
        dim = min(width, 256)
        self.net = nn.Sequential(
            nn.Linear(width, dim), nn.SiLU(), nn.Linear(dim, len(OFFSETS) * sum(SIZES))
        )

    def readout(self, hidden, index):
        x = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        scores = self.net(x).unflatten(-1, (len(OFFSETS), sum(SIZES)))
        return scores.float().split(SIZES, dim=-1)

    def costs(self, hidden, rows):
        """Return summed nats by target and offset, plus the paired bar counts."""
        index = bars(rows)
        predictions = self.readout(hidden, index)
        targets = labels(rows)
        mask = index != 0
        axis = torch.arange(sc.MAX_BARS, device=rows.device)
        at = axis[:, None] + axis.new_tensor(OFFSETS)
        dest = at.clamp_max(sc.MAX_BARS - 1)
        valid = mask[..., None] & (at < sc.MAX_BARS) & mask[:, dest]
        losses = []
        for pred, truth in zip(predictions, targets, strict=True):
            cost = -(truth[:, dest] * F.log_softmax(pred, -1)).sum(-1)
            losses.append((cost * valid).sum((0, 1)))
        return torch.stack(losses), valid.sum((0, 1))

    def forward(self, hidden, rows):
        return WEIGHT * self.costs(hidden, rows)[0].sum()
