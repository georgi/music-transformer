import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.heldout import field_nll
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import verify
from src import score_codec as sc
from src import score_onsets as so
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


def example():
    torch.manual_seed(893)
    codec = sc.ScoreCodec(tokenizer().vocab)
    model = ScoreModel(len(codec.meters) - 1, 150, 64, 2, onsets=True)
    s = ScoreState(codec)
    s.push(sc.PLAN, 2)
    s.push(sc.DECLARE, sc.DRUM)
    s.push(sc.DECLARE, 72)
    s.push(sc.BAR, 1)
    s.push(sc.TRACK, sc.DRUM, sc.NEW)
    s.push(sc.NOTE, 1, 2, 1, 2)
    s.push(sc.NOTE, 1, 8, 2, 3)
    s.push(sc.TRACK, 72, sc.NEW)
    for pitch in [19, 23, 26]:
        s.push(sc.NOTE, 1, pitch, 7, 2)
    s.push(sc.NOTE, 3, 25, 2, 3)
    s.push(sc.BAR, 1)
    s.push(sc.TRACK, 72, sc.NEW + 1)
    s.push(sc.EOS)
    return model, codec, torch.tensor(s.rows)[None]


def test_prior_counts_written_groups_only_and_shares_mass_for_rare_programs():
    model, _, rows = example()
    prior = so.train_prior(rows, strength=2)
    assert torch.isfinite(prior).all()
    probs = prior.exp()
    torch.testing.assert_close(probs.sum(1), torch.ones(sc.PROGRAMS + 1))
    pooled = torch.full((sc.PITCHES,), 1 / sc.PITCHES)
    pooled[:3] += 1
    pooled /= 4
    torch.testing.assert_close(probs[13], pooled)  # unseen instrument
    expected = 2 * pooled
    expected[[0, 2]] += 1
    torch.testing.assert_close(probs[72], expected / 4)
    expected = 2 * pooled
    expected[1] += 1
    torch.testing.assert_close(probs[sc.DRUM], expected / 3)
    model.onsets.prior.copy_(prior)
    zero = torch.zeros(2, 64)
    sizes = model.onsets.predict(zero, zero, zero, torch.tensor([sc.DRUM, 72]))
    torch.testing.assert_close(sizes[1], prior[72])
    assert sizes[0, sc.DRUMS :].softmax(0).isfinite().all()
    assert sizes[0].softmax(0)[sc.DRUMS :].sum() == 0


def test_sizes_are_purchased_once_and_references_are_free_of_size_cost():
    model, _, rows = example()
    targets = rows[:, 1:]
    left = so.remaining(targets)
    assert left[0].tolist() == [0, 0, 0, 0, 0, 2, 1, 0, 3, 2, 1, 1, 0, 0, 0]
    pending = so.carried(left)
    assert pending[0].tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 1, 0, 0, 0, 0]
    outputs = list(model.outputs(model.hidden(rows[:, :-1]), targets))
    for i, (scores, extra) in enumerate(outputs):
        if i == sc.A:
            assert (extra > 0).sum() == 3
            assert torch.equal(extra > 0, (left > 0) & (pending == 0))
        else:
            assert extra is None
        if i <= sc.A:
            probs = scores[pending > 0].softmax(-1)
            labels = targets[..., i][pending > 0] - i
            assert torch.all(probs.gather(1, labels[:, None]) == 1)
    loss, notes = model(rows)
    assert notes == 10
    loss.backward()
    for param in model.onsets.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    bits, counts, events, roles, _ = field_nll(
        model, rows, score=True, by_event=True, by_role=True
    )
    assert notes == counts.item()
    for v in (bits, events, roles):
        torch.testing.assert_close(v.sum() * math.log(2), loss)


@torch.inference_mode()
def test_size_probability_precedes_pitches_and_cannot_see_its_own_label():
    model, _, rows = example()
    first = 9
    variants = [
        rows,
        torch.cat((rows[:, : first + 1], rows[:, first + 3 :]), 1),
        rows.clone(),
    ]
    variants[-1][0, first : first + 3, sc.B] += 4
    costs = []
    for raw in variants:
        target = raw[:, 1:]
        h = model.hidden(raw[:, :-1])
        values = list(model.outputs(h, target))
        ids = model._ids(target)
        j = first - 1
        state = model.project(h[:, j])
        state, _ = model.attribute_step(state, 0, ids[0][:, j])
        sizes = model.onsets.predict(
            state,
            model.attribute(ids[1][:, j]),
            model.attribute(ids[5][:, j]),
            target[:, j, sc.PROGRAM],
        )
        n = so.remaining(target)[0, j]
        torch.testing.assert_close(
            -sizes.log_softmax(-1)[0, n - 1], values[sc.A][1][0, j]
        )
        costs.append((h[:, j], sizes, values[sc.KIND][0][:, j], values[sc.A][0][:, j]))
    for test in costs[1:]:
        for a, b in zip(costs[0], test, strict=True):
            torch.testing.assert_close(a, b)


@pytest.mark.parametrize("program", [sc.DRUM, 72])
@torch.inference_mode()
def test_decoder_reserves_space_for_a_full_chord_and_then_advances(program):
    model, codec, _ = example()
    model.eval()
    s = ScoreSampler(model, codec, 842, Policy(), trace=True)
    st = s.state
    st.push(sc.PLAN, 2)
    st.push(sc.DECLARE, program)
    st.push(sc.BAR, 1)
    st.push(sc.TRACK, program, sc.NEW)
    model.onsets.size[-1].bias.fill_(-1000)
    model.onsets.size[-1].bias[st.pitch_limit - 1] = 1000
    with torch.no_grad():
        model.heads[0][-1].bias[codec.limits[1] - 1] = 1000
    s.cache = model.prefill(np.array(st.rows[:-1]))
    for j in range(st.pitch_limit):
        row = s.advance()
        assert row[sc.KIND] == sc.NOTE
        assert row[sc.A] == codec.limits[1]
        assert row[sc.B] == j + 1
        assert s.pending == st.pitch_limit - j - 1
    assert s.advance()[sc.KIND] == sc.BAR
    assert len([r for r in s.trace if r[1] == so.SIZE]) == 1


@torch.inference_mode()
def test_batched_counts_reproduce_the_same_song_and_pitch_probabilities():
    model, codec, _ = example()
    model.eval()
    policy = Policy(length=5)
    model.event_head.bias[sc.NOTE] += 8
    batch = BatchedDecoder(model, codec).generate([51, 52], policy, 87)
    for seed, (raw, sampler, _) in zip([51, 52], batch, strict=True):
        solo = ScoreSampler(model, codec, seed, policy, trace=True)
        np.testing.assert_array_equal(raw, solo.generate(87))
        assert not sampler.pending and not solo.pending
        verify(raw, codec)
        x = torch.tensor(raw, dtype=torch.long)[None]
        left = so.remaining(x)[0]
        observed = [
            (j, width) for j, field, width, *_ in sampler.trace if field == so.SIZE
        ]
        assert observed
        assert [(j, int(left[j])) for j, _ in observed] == observed
        # Compare the live sorted-pitch probabilities with teacher forcing.
        pitch = list(model.logits(model.hidden(x[:, :-1]), x[:, 1:]))[sc.B][0]
        for i, field, value, _, probability, _ in sampler.trace:
            if field != sc.B or raw[i, sc.KIND] != sc.NOTE:
                continue
            limit = sc.DRUMS if raw[i, sc.PROGRAM] == sc.DRUM else sc.PITCHES
            lo = raw[i - 1, sc.B] if left[i - 1] > 1 else 0
            hi = limit - int(left[i]) + 1
            probs = F.softmax(pitch[i - 1, lo:hi] / policy.temperature, -1)
            assert abs(float(probs[value - lo - 1]) - probability) < 1e-5
