"""Batch the transformer while keeping the grammar and random draws independent.

All songs consume one row at a time. Finished streams contribute padding only
to their own disabled slots. A resume replays the *entire* incomplete batch,
including slots whose output has already been published. This keeps the
matrix shapes stable across restarts. Single-stream panels remain the default.
"""

from copy import deepcopy

import numpy as np
import torch

from src import score_codec as sc
from src.score_sampling import ScoreSampler, append_cache


class BatchedDecoder:
    def __init__(self, model, codec, device="cpu"):
        if model.training or model.a_start.device.type != "cpu":
            raise ValueError("Use an evaluation checkpoint on the CPU")
        self.model = model
        self.codec = codec
        self.device = torch.device(device)
        # Grammar, per-song memories and conditional draws remain on CPU.
        # Every transformer layer runs on the chosen accelerator.
        self.decoder = (
            model.backbone
            if self.device.type == "cpu"
            else deepcopy(model.backbone).to(self.device)
        )

    @torch.inference_mode()
    def generate(
        self, seeds, policy, limit, *, capture=0, trace=True, sampler=ScoreSampler
    ):
        model = self.model
        if not seeds or not 3 <= limit <= model.context:
            raise ValueError("Need at least one seed and a valid generation budget")
        streams = [
            sampler(model, self.codec, seed, policy, trace=trace, reserve=False)
            for seed in seeds
        ]
        cache = append_cache(model, limit)
        recorded = [[] for _ in streams]
        for s in streams:
            s.cache = None, None, {}
            s.limit = limit
        pad = [sc.PAD] + [0] * (sc.COLUMNS - 1)
        for step in range(limit - 1):
            live = [i for i, s in enumerate(streams) if not s.state.ended]
            if not live:
                break
            rows = [s.state.rows[-1] if not s.state.ended else pad for s in streams]
            x = torch.as_tensor(rows, dtype=torch.long)[:, None]
            embeds = model.embed(x)
            prepared = [None] * len(streams)
            for i in live:
                s = streams[i]
                _, bars, parts = s.cache
                prepared[i], bars = model.contextualize_step(
                    embeds[i : i + 1], x[i : i + 1], rows[i], bars, parts
                )
                s.cache = None, bars, parts
            merged = torch.cat(
                [
                    emb if emb is not None else embeds[i : i + 1]
                    for i, emb in enumerate(prepared)
                ]
            )
            extra = {} if model.rotary == "token" else {"score_rows": x.to(self.device)}
            result = self.decoder(
                inputs_embeds=merged.to(self.device),
                past_key_values=cache,
                use_cache=True,
                **extra,
            )
            cache = result.past_key_values
            states = result.last_hidden_state[:, 0].cpu()
            for i in live:
                s, h = streams[i], states[i]
                if model.pointer:
                    model.pointer.remember(s.cache[2], h, rows[i])
                if step < capture:
                    recorded[i].append(h.clone())
                s.choose(h)
        return [
            (np.asarray(s.state.rows, dtype=np.int16), s, history)
            for s, history in zip(streams, recorded, strict=True)
        ]
