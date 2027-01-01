"""Factor the rotary channels into distances measured in the score and in tokens.

Only coordinates of already consumed rows are used. In particular, a note's
pitch does not enter the model until *after* sampling that pitch. Causality
and KV cache addresses always use the monotonically increasing token index,
including when many tracks start at the same bar or the detail pass returns
to the beginning of a generated outline.
"""

import math

import torch
from torch import nn
from transformers import LlamaModel
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast

from . import score_codec as sc


class ScoreRotary(nn.Module):
    """Split each head's complex pairs. All frequencies are fixed."""

    def __init__(self, head_dim, mode):
        super().__init__()
        if head_dim % 16 or mode not in ("clock", "pitch"):
            raise ValueError("Score rotary requires a head size divisible by 16")
        self.mode = mode
        unit = head_dim // 16
        # The token axis retains the full frequency range of ordinary RoPE.
        token = 10000 ** (-torch.arange(4 * unit, dtype=torch.float32) / (4 * unit))
        # Integer multiples of two bars and two grid steps have exact phases.
        bar = math.pi * 0.5 ** torch.arange(2 * unit, dtype=torch.float32)
        grid = bar if mode == "clock" else bar[:unit]
        self.register_buffer("token", token, persistent=False)
        self.register_buffer("bar", bar, persistent=False)
        self.register_buffer("grid", grid, persistent=False)
        if mode == "pitch":
            # Resolve octave, six-semitone, two-octave and register distances.
            rates = torch.tensor([2 * math.pi / p for p in (12, 6, 24, 128)])
            self.register_buffer(
                "pitch", rates.repeat((unit + 3) // 4)[:unit], persistent=False
            )

    @torch.no_grad()
    def forward(self, x, index, rows):
        if x.shape[:2] != rows.shape[:2] or len(index) != rows.size(1):
            raise ValueError("One score coordinate per consumed token is required")
        note = rows[..., sc.KIND] == sc.NOTE
        time = torch.where(note, rows[..., sc.A] - 1, 0)
        angles = [
            (index[:, None] * self.token).expand(len(x), -1, -1),
            rows[..., sc.MEASURE, None] * self.bar,
            time[..., None] * self.grid,
        ]
        if self.mode == "pitch":
            pitched = note & (rows[..., sc.PROGRAM] != sc.DRUM)
            value = torch.where(pitched, rows[..., sc.B], 0)
            angles.append(value[..., None] * self.pitch)
        # Llama pairs dimension i with i + head_dim/2.
        phase = torch.cat(angles, -1).repeat(1, 1, 2)
        return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


class ScoreBackbone(LlamaModel):
    """Use Llama's causal mask, decoder layers, and cache with score coordinates."""

    def __init__(self, config, mode):
        super().__init__(config)
        self.rotary_emb = ScoreRotary(config.head_dim, mode)

    def forward(self, *, inputs_embeds, score_rows, use_cache, past_key_values=None):
        cache = past_key_values
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        x = inputs_embeds
        start = cache.get_seq_length() if cache is not None else 0
        index = torch.arange(start, start + x.size(1), device=x.device)
        mask = create_causal_mask(
            config=self.config,
            input_embeds=x,
            attention_mask=None,
            cache_position=index,
            past_key_values=cache,
            position_ids=index[None],
        )
        rotations = self.rotary_emb(x, index, score_rows)
        for block in self.layers:
            x = block(
                x,
                attention_mask=mask,
                position_embeddings=rotations,
                position_ids=index[None],
                cache_position=index,
                past_key_values=cache,
                use_cache=use_cache,
            )
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(x), past_key_values=cache
        )
