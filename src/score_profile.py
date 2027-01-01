"""Predict coarse reuse rates once, then track the realized rates causally.

The PLAN event's second field encodes the fraction of pitched track choices
that refer to the prior seven bars and the fraction that reach further. A
zero has its own bin. Positive fractions are rounded up to tenths. The two
rates are predicted jointly from the length and start marker. At generation
time everything, including this pair, is sampled by the model.
"""

import numpy as np
import torch
from torch import nn

from . import score_codec as sc

VERSION = 1
LEVELS = 10
PAIRS = tuple(
    (near, far)
    for near in range(LEVELS + 1)
    for far in range(LEVELS + 1)
    if near + far <= LEVELS + 1
)


def encode(lags):
    """Include new parts (lag 0) in the denominator, excluding drums."""
    lags = np.asarray(lags)
    n = len(lags)
    if not n:
        return 1
    far = int(np.sum(lags >= 8))
    near = int(np.sum(lags > 0)) - far
    pair = tuple((v * LEVELS + n - 1) // n for v in (near, far))
    return PAIRS.index(pair) + 1


def counts(target):
    """Strict prefix totals at each track query. Column zero counts all parts."""
    kind, pg, ref = target[..., :3].unbind(-1)
    track = kind == sc.TRACK
    pitched = track & (pg != sc.DRUM)
    lag = ref - sc.NEW
    obs = torch.stack(
        (pitched, pitched & (lag > 0) & (lag < 8), pitched & (lag >= 8)), -1
    ).long()
    before = obs.cumsum(1) - obs
    plan = torch.where(kind == sc.PLAN, ref, 0).cummax(dim=1).values
    return track, pitched, plan, before


class ProfileBias(nn.Module):
    """A learned adjustment to local and distant reference scores.

    The basic lag classifier still chooses the specific part. All inputs
    to this module are known before choosing the current lag. No rule
    forces a song to reach its predicted rates.
    """

    def __init__(self):
        super().__init__()
        rates = ((torch.tensor(PAIRS).float() - 0.5) / LEVELS).clamp_min(0)
        self.register_buffer(
            "rates", nn.functional.pad(rates, (0, 0, 1, 0)), persistent=False
        )
        self.net = nn.Sequential(nn.Linear(7, 48), nn.SiLU(), nn.Linear(48, 2))
        lag = torch.arange(sc.MAX_LAG + 1)
        self.register_buffer(
            "zone", (lag > 0).long() + (lag >= 8).long(), persistent=False
        )

    def adjustment(self, plan, totals):
        goal = self.rates[plan]
        n = totals[:, :1].float()
        observed = totals[:, 1:].float() / n.clamp_min(1)
        x = torch.cat((goal, observed, goal - observed, n / (n + 16)), -1)
        bias = self.net(x)
        return nn.functional.pad(bias, (1, 0))[:, self.zone]

    def forward(self, logits, target, *, selected=False, last=False):
        tracks, pitched, plan, before = counts(target)
        if last:
            if not torch.all(tracks[:, -1]):
                raise ValueError("The final query must be a track")
            delta = self.adjustment(plan[:, -1], before[:, -1])
            return logits + (delta * pitched[:, -1:]).to(logits.dtype)
        change = self.adjustment(plan[tracks], before[tracks])
        delta = (change * pitched[tracks][:, None]).to(logits.dtype)
        if selected:
            return logits + delta
        indices = torch.where(tracks.flatten())[0]
        return logits.flatten(0, 1).index_add(0, indices, delta).view_as(logits)

    def step(self, logits, score, program):
        if program == sc.DRUM:
            return logits
        code = torch.tensor([score.profile], device=logits.device)
        totals = torch.tensor([score.reuse], device=logits.device)
        return logits + self.adjustment(code, totals)[0].to(logits.dtype)
