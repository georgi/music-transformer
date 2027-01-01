import torch

from src.compound_form import BarMemory


def test_bar_memory_is_causal_and_cached():
    torch.manual_seed(7)
    model = BarMemory(32, 4)
    events = torch.tensor(
        [
            [1, 4, 6, 3, 3, 4, 6, 4, 6, 3, 4, 6, 3],
            [1, 4, 6, 3, 4, 6, 3, 3, 3, 3, 3, 0, 0],
        ]
    )
    emb = torch.randn(2, events.size(1), 32)
    result = model(emb, events)
    for b in range(2):
        state = None
        for i in range(events.size(1)):
            y, state = model.step(
                emb[b : b + 1, i : i + 1], events[b : b + 1, i : i + 1], state
            )
            torch.testing.assert_close(y[0, 0], result[b, i])
    altered = emb.clone()
    altered[:, 7:] = torch.randn_like(altered[:, 7:])
    torch.testing.assert_close(result[:, :7], model(altered, events)[:, :7])
    result.square().mean().backward()
    assert model.lag_bias.grad.abs().sum() > 0
