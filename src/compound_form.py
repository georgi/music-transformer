"""Causal bar summaries and lag-aware attention for compound event sequences."""

import torch
from torch import nn
from torch.nn import functional as F


class BarMemory(nn.Module):
    """Retrieve previous bar summaries, with a bias for musical distances.

    The query for bar t includes bar t-1 and a metrical phase embedding.
    Keys and values stop at t-1. Position zero is a learned song-start prior.
    """

    def __init__(self, width, bar_id):
        super().__init__()
        self.bar_id = bar_id
        dim = min(width, 64)
        self.encode = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, dim), nn.SiLU()
        )
        self.phase = nn.Embedding(16, dim)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, width, bias=False)
        self.start = nn.Parameter(torch.zeros(dim))
        self.register_buffer(
            "lags", torch.tensor([1, 2, 4, 8, 16, 32]), persistent=False
        )
        self.lag_bias = nn.Parameter(torch.ones(6))
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def attend(self, summaries, last=False):
        # Index j holds completed bar j. Output i conditions bar i+1.
        length = summaries.size(1)
        idx = torch.arange(length, device=summaries.device)
        qpos = idx[-1:] if last else idx
        qinput = summaries[:, -1:] if last else summaries
        phase = self.phase(qpos % 16)
        query = self.query(self.norm(qinput + phase))
        distance = qpos[:, None] - idx[None, :] + 1
        bias = ((distance[..., None] == self.lags) * self.lag_bias).sum(-1)
        mask = bias.masked_fill(distance < 1, float("-inf"))
        h = self.norm(summaries)
        memory = F.scaled_dot_product_attention(
            query[:, None],
            self.key(h)[:, None],
            self.value(h)[:, None],
            attn_mask=mask.to(query.dtype),
        )
        return self.out(memory[:, 0] + phase) * self.gate.sigmoid()

    def forward(self, embeddings, events, *, return_state=False):
        bar = (events == self.bar_id).long().cumsum(1)
        n = int(bar[:, -1].max().item())
        if return_state and (len(events) != 1 or not n):
            raise ValueError("A generation prefix needs one song and at least one bar")
        if not n:
            return embeddings
        encoded = self.encode(embeddings).float()
        totals = encoded.new_zeros((len(events), n + 1, encoded.size(-1)))
        totals.scatter_add_(1, bar.unsqueeze(-1).expand_as(encoded), encoded)
        counts = encoded.new_zeros((len(events), n + 1))
        counts.scatter_add_(1, bar, torch.ones_like(bar, dtype=encoded.dtype))
        means = totals[:, 1:n] / counts[:, 1:n, None].clamp_min(1)
        summaries = torch.cat((self.start.expand(len(events), 1, -1), means), 1)
        memory = F.pad(self.attend(summaries), (0, 0, 1, 0))
        adjusted = embeddings + memory.gather(
            1, bar[..., None].expand_as(embeddings)
        ).to(embeddings.dtype)
        if return_state:
            return adjusted, (
                summaries,
                totals[:, -1:],
                int(counts[0, -1]),
                memory[:, -1:].to(embeddings.dtype),
            )
        return adjusted

    def step(self, embeddings, events, memory):
        """Cache completed bars plus the running sum of the open bar, batch one."""
        if memory is None:
            completed = self.start.view(1, 1, -1)
            total = None
            count = 0
            context = 0
        else:
            completed, total, count, context = memory
        encoded = self.encode(embeddings).float()
        if int(events.item()) == self.bar_id:
            if count:
                completed = torch.cat((completed, total / count), 1)
            context = self.attend(completed, last=True).to(embeddings.dtype)
            total = encoded
            count = 1
        elif count:
            total = total + encoded
            count += 1
        return embeddings + context, (completed, total, count, context)
