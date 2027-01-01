import pytest
import torch

from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_binding import OutlineBinding, destinations
from src.score_sampling import ScoreState


def chart():
    codec = ol.OutlineCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 6)
    for program in (2, 3):
        state.push(sc.DECLARE, program)
    for lag in (0, 0, 2, 3, 2, 3):
        state.push(ol.OUTLINE, sc.NEW + lag, 2, 2, 2)
    # Bar four points at bar one. The legal choice for instrument 2 is
    # actually bar three. Instrument 3 was absent at the planned source.
    for bar, meter in enumerate((1, 1, 1, 1, 2, 1), 1):
        state.push(sc.BAR, meter)
        if bar == 3:
            state.push(sc.TRACK, 2, sc.NEW + 2)
        else:
            state.push(sc.TRACK, 2, sc.NEW)
            state.push(sc.NOTE, 1, 35 + bar, 3, 2)
        if bar == 4:
            state.push(sc.TRACK, 3, sc.NEW)
            state.push(sc.NOTE, 1, 55, 4, 2)
    state.push(sc.EOS)
    return codec, torch.tensor(state.rows)


def test_follows_latest_occurrence_even_when_outline_names_a_reference():
    _, x = chart()
    targets = torch.nn.utils.rnn.pad_sequence([x, x[:-8]], batch_first=True)[:, 1:]
    starts, lag = destinations(targets)
    assert lag[:7].tolist() == [0, 0, 2, 1, 0, 0, 3]
    assert torch.equal(lag[7:], lag[: len(lag) - 7])
    for i, t in enumerate(starts[:7]):
        trial = targets[:1, : t + 1].clone()
        trial[:, t, sc.B] = 0
        trial[:, t, sc.LINK :] = 9123
        assert destinations(trial)[1][-1] == lag[i]
    assert not len(destinations(targets[:, :2])[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mass_preservation_and_incremental_equivalence(dtype):
    codec, x = chart()
    binding = OutlineBinding(32).to(dtype)
    targets = x[None, 1:]
    starts, lag = destinations(targets)
    states = torch.randn(1, targets.shape[1], 32, dtype=dtype, requires_grad=True)
    base = torch.zeros(
        1, targets.shape[1], sc.MAX_LAG + 1, dtype=dtype, requires_grad=True
    )
    full = binding(base, states, targets)
    selected = binding(base[0, starts], states[0, starts], targets, selected=True)
    torch.testing.assert_close(full[0, starts], selected)
    assert (full > 0).sum() == (lag > 0).sum()
    changes = binding.score(states[0, starts]).float().exp().flatten()
    torch.testing.assert_close(
        selected.float().exp().sum(-1) - (sc.MAX_LAG + 1),
        changes * (lag > 0),
        atol=2e-5,
        rtol=0.02 if dtype == torch.bfloat16 else 1e-5,
    )
    score = ScoreState(codec)
    for j, row in enumerate(x[1:].tolist()):
        if row[sc.KIND] == sc.TRACK:
            options = score.options_b(sc.TRACK, row[sc.A])
            stepped = binding.step(base[0, j], states[0, j], score, row[sc.A], options)
            torch.testing.assert_close(stepped, full[0, j])
            last = binding(base[:, j], states[:, j], targets[:, : j + 1], last=True)
            torch.testing.assert_close(last, full[:, j])
        score.push(*row[:5])
    full.sum().backward()
    assert (
        states.grad[0].abs().sum(1).nonzero().flatten().tolist()
        == starts[lag > 0].tolist()
    )
    assert torch.isfinite(base.grad).all()
    assert binding.score[-1].weight.grad.abs().sum() > 0
