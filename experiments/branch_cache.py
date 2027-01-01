"""Replay edits at known positions without recomputing the shared history."""

import torch
from transformers.cache_utils import DynamicCache


class SharedPrefix:
    """Keep the original trajectory intact while trying different edits."""

    def __init__(self, model, inputs, rows):
        if model.training or len(rows) != 1 or inputs.shape[:2] != rows.shape[:2]:
            raise ValueError("Expected one evaluated trajectory")
        self.model = model
        self.inputs = inputs
        self.rows = rows
        result = model.decode_embeddings(inputs, rows, cache=True)
        self.last = result.last_hidden_state[:, -1]
        self.cache = result.past_key_values

    def replay(self, inputs, rows, start):
        n = len(rows)
        if n < 1 or inputs.shape[:2] != rows.shape[:2]:
            raise ValueError("Mismatched intervention batch")
        if not 0 < start < rows.shape[1] or start > self.rows.shape[1]:
            raise ValueError("Invalid common prefix length")
        if not torch.equal(rows[:, :start], self.rows[:, :start].expand(n, -1, -1)):
            raise ValueError("An earlier event changed before the intervention")
        # A shape change can slightly affect rounding in earlier projections.
        torch.testing.assert_close(
            inputs[:, :start],
            self.inputs[:, :start].expand(n, -1, -1),
            atol=2e-6,
            rtol=2e-5,
        )
        past = DynamicCache()
        for i, cache in enumerate(self.cache.layers):
            keys, values = (
                v[:, :, :start].expand(n, -1, -1, -1)
                for v in (cache.keys, cache.values)
            )
            past.update(keys, values, i)
        result = self.model.decode_embeddings(
            inputs[:, start:], rows[:, start:], past=past, cache=True
        )
        return result.last_hidden_state[:, -1]


def retrieval_paths(model, inputs, batch, trial):
    """Five trajectories with a pair of earlier and a pair of current edits."""
    prefix = SharedPrefix(model, inputs[:1], batch[:1])
    return prefix, torch.cat(
        [
            prefix.last,
            prefix.replay(inputs[1:3], batch[1:3], trial["earlier"]),
            prefix.replay(inputs[3:5], batch[3:5], trial["now"]),
        ]
    )
