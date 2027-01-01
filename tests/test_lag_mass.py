import numpy as np
import pytest
import torch

from experiments.lag_mass import alternatives_for_mass, measure, redirects
from experiments.rollout import score
from experiments.score_probe import alternatives
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreState


def phrase():
    codec = sc.ScoreCodec(tokenizer().vocab)
    s = ScoreState(codec)
    s.push(sc.PLAN, 12)
    s.push(sc.DECLARE, 2)
    s.push(sc.DECLARE, 6)
    for bar in range(1, 13):
        s.push(sc.BAR, 1)
        if bar in (1, 10, 11):
            s.push(sc.TRACK, 2, sc.NEW)
            s.push(sc.NOTE, 1, 17 + bar, 2, 1)
        if bar in (2, 10, 12):
            s.push(
                sc.TRACK, 6, sc.NEW if bar == 2 else sc.NEW + (8 if bar == 10 else 2)
            )
            if bar == 2:
                s.push(sc.NOTE, 3, 14, 2, 1)
    s.push(sc.EOS)
    return codec, np.array(s.rows, dtype=np.int16)


def test_lag_aliases_resolve_only_the_latest_name_of_same_program_and_root():
    codec, rows = phrase()
    names = redirects(rows)
    _, legal = alternatives(torch.as_tensor(rows).long(), codec, True)
    assert torch.equal(names == torch.arange(sc.MAX_LAG + 1), legal)
    assert names[-1, :12].tolist() == [0, -1, 2, -1, -1, -1, -1, -1, -1, -1, 2, -1]
    assert names[-2, 1] == 1 and names[-2, 10] == 10
    # The query lag has no effect on its own available choices.
    rows[-2, sc.B] = sc.NEW
    assert torch.equal(names, redirects(rows))


def test_redirect_and_redistribute_are_distinct_and_normalized():
    raw = torch.tensor([[0.4, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2]])
    names = torch.tensor([[0, 1, -1, -1, -1, -1, -1, -1, 8, 1]])
    legal = names == torch.arange(raw.size(1))
    d = alternatives_for_mass(raw, legal, names, 1.0)
    assert d["sample"][0, 0].item() == pytest.approx(4 / 6)
    assert d["alias"][0, 1].item() == pytest.approx(3 / 8)
    assert d["groups"][0, 1].item() == pytest.approx(0.3)
    assert d["groups"][0, 8].item() == pytest.approx(0.3)
    for p in d.values():
        assert p.sum() == pytest.approx(1.0)
        assert not p[~legal].any()
    names[0, 8:] = -1
    legal[0, 8] = False
    d = alternatives_for_mass(raw, legal, names, 0.95)
    assert d["groups_unit"][0, 0].item() == pytest.approx(4 / 7)
    assert d["groups"][0, 8:].sum() == 0
    legal[0, 2] = True
    with pytest.raises(ValueError, match="disagree"):
        alternatives_for_mass(raw, legal, names, 1.0)


def test_replay_matches_previous_sampler():
    torch.manual_seed(727)
    codec, rows = phrase()
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2).eval()
    old = score(model, codec, rows, Policy(), 1, 11)["all"]
    new = measure(model, codec, rows, 1, 11, 0.95)
    assert new["illegal"] == pytest.approx(new["alias_mass"] + new["missing_mass"])
    assert new["alternatives"]["sample"]["reuse"] == pytest.approx(
        old["mass"], abs=1e-6
    )
    assert new["alternatives"]["sample"]["distant"] == pytest.approx(
        old["far_mass"], abs=1e-6
    )


def test_pooling_survives_extreme_odds_and_ignores_absent_parts():
    from src.score_sampling import merge_lags

    logits = torch.tensor([2.0, -1000.0, 500.0, 50.0, 4.0])
    names = torch.tensor([0, 1, -1, 1, 4])
    result = merge_lags(logits, names, 0.95)
    assert result.tolist() == pytest.approx([2.0, 50.0, -torch.inf, -torch.inf, 4.0])
    with pytest.raises(ValueError):
        Policy(lag_pooling="aliases", references=False)


@torch.inference_mode()
def test_alias_replay_agrees_with_independent_sum_and_live_sampler():
    from experiments.score_playback import reference_probs
    from src.score_sampling import ScoreSampler

    torch.manual_seed(2392)
    codec, rows = phrase()
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2).eval()
    x = torch.tensor(rows).long()
    h = model.hidden(x[None, :-1])[0]
    _, legal = alternatives(x, codec, True)
    policy = Policy(lag_pooling="aliases")
    actual = reference_probs(model, h, x[1:], legal, policy)
    raw = reference_probs(
        model, h, x[1:], torch.ones_like(legal), Policy(temperature=1)
    )
    other = alternatives_for_mass(raw, legal, redirects(rows), 0.95)
    torch.testing.assert_close(actual.double(), other["alias"], atol=2e-6, rtol=0)
    sampler = ScoreSampler(model, codec, 3435, policy, trace=True)
    s = sampler.state
    for row in rows[1:-2]:
        s.push(*row[:5])
    options = s.options_b(sc.TRACK, 6)
    assert options == [sc.NEW, sc.NEW + 2]
    selected = sampler.draw(
        raw[-1].log(), options, kind=sc.TRACK, field=sc.B, program=6
    )
    chosen = actual[-1, selected - sc.NEW].item()
    assert sampler.trace[-1][4] == pytest.approx(chosen, abs=1e-6)
