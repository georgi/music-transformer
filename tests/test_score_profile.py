import numpy as np
import pytest
import torch

from experiments.profile_analysis import achieved, response, summarize, trace
from experiments.score_playback import measure
from src import outline as ol
from src import score_codec as sc
from src import score_profile as sr
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


def example(guide):
    v = tokenizer().vocab
    c = (ol.OutlineCodec if guide else sc.ScoreCodec)(v, profile=True)
    rows = []
    for bar in range(10):
        rows.extend([[v[k]] + [0] * 5 for k in ("Bar_None", "TimeSig_4/4")])
        for pg, pitch in [
            (-1, "PitchDrum_40"),
            (0, f"Pitch_{60 + (bar if bar < 8 else 0)}"),
        ]:
            rows.append(
                [
                    v[k]
                    for k in (
                        "MASK_None",
                        "Position_0",
                        f"Program_{pg}",
                        pitch,
                        "Velocity_63",
                        "Duration_0.2.4",
                    )
                ]
            )
    (x,) = c.windows(np.array(rows, dtype=np.int16))
    return c, x


def test_joint_bins_have_support_and_do_not_confuse_absence_with_low_reuse():
    assert sr.PAIRS[sr.encode([]) - 1] == (0, 0)
    assert sr.PAIRS[sr.encode([0] * 100 + [1]) - 1] == (1, 0)
    assert sr.PAIRS[sr.encode([1, 1, 8]) - 1] == (7, 4)
    assert len(sr.PAIRS) <= sc.MAX_LAG + 1


def test_profile_achievement_includes_incomplete_and_silent_cases():
    _, raw = example(False)
    stats = achieved(raw)
    assert stats["n"] == 10
    for zone in ("near", "far"):
        assert stats[zone]["actual"] == 0.1
        assert stats[zone]["hit"]
    silent = achieved(raw[:2])
    assert silent["near"]["actual"] is None
    assert silent["achieved_code"] is None
    out = summarize({"one": {"outcome": stats}, "two": {"outcome": silent}})
    assert out["pitched"] == out["finished"] == out["both"] == 1
    assert out["songs"] == 2
    with pytest.raises(ValueError):
        achieved(raw[:1])


@pytest.mark.parametrize("outline", [False, True])
@torch.inference_mode()
def test_profile_path_intervention_and_frozen_head_control(outline):
    codec, raw = example(outline)
    original = raw.copy()
    model = ScoreModel(
        len(codec.meters) - 1, 128, 64, 2, profile=True, outline=outline
    ).eval()
    model.profile.net[-1].weight.zero_()
    model.profile.net[-1].bias.zero_()
    curves = response(model.profile)
    assert sum(abs(row[1]) for row in curves["near"]["100"]) == 0
    results = trace(model, codec, raw, Policy())
    assert np.array_equal(raw, original)
    assert results["base"]["near_n"] == 9
    assert results["base"]["far_n"] == 2
    for zone in ("near", "far"):
        assert results["base"] == results[zone + "_direct"]
        assert results[zone + "_both"] == results[zone + "_transformer"]
    item = {"outcome": achieved(raw), "interventions": results}
    out = summarize({"song": item})
    assert out["effects"]["near_direct"]["near"]["mean_change"] == 0


@pytest.mark.parametrize("guide", [False, True])
@torch.inference_mode()
def test_profile_uses_predicted_code_and_strict_prefix(guide):
    codec, raw = example(guide)
    assert sr.PAIRS[raw[1, sc.B] - 1] == (1, 1)
    assert len(codec.decode(raw)) == 40
    model = ScoreModel(
        len(codec.meters) - 1,
        128,
        64,
        2,
        outline=guide,
        binding=guide,
        profile=True,
        vertical=True,
        pointer=True,
        rotary="pitch",
    ).eval()
    x = torch.tensor(raw, dtype=torch.long)
    rows = torch.nn.utils.rnn.pad_sequence([x, x[:-8]], batch_first=True)
    target = rows[:, 1:]
    track, _, code, prefixes = sr.counts(target)
    base = torch.randn(*target.shape[:2], sc.MAX_LAG + 1)
    adjusted = model.profile(base, target)
    torch.testing.assert_close(
        model.profile(base[track], target, selected=True), adjusted[track]
    )
    state = ScoreState(codec)
    for i, row in enumerate(raw[1:].tolist()):
        if row[sc.KIND] == sc.TRACK:
            assert code[0, i] == state.profile
            assert prefixes[0, i].tolist() == state.reuse
            stepped = model.profile.step(base[0, i], state, row[sc.A])
            torch.testing.assert_close(stepped, adjusted[0, i])
            if row[sc.A] == sc.DRUM:
                torch.testing.assert_close(stepped, base[0, i])
            chopped = target[:1, : i + 1].clone()
            chopped[0, -1, sc.B] = sc.NEW + 128
            last = model.profile(base[:1, i], chopped, last=True)
            torch.testing.assert_close(last[0], stepped)
        state.push(*row[:5])
    assert state.reuse == [10, 1, 1]
    h = model.hidden(rows[:1, :-1])
    logits = list(model.logits(h, target[:1]))[sc.B]
    assert (logits[0, 0, len(sr.PAIRS) :] < -1e3).all()
    changed = target[:1].clone()
    changed[0, 0, sc.B] = 1
    torch.testing.assert_close(list(model.logits(h, changed))[sc.B][0, 0], logits[0, 0])
    replay = measure(model, codec, raw, Policy())
    assert "no_profile" in replay["decisions"][-1]["reuse"]
    sampler = ScoreSampler(model, codec, 19, Policy(length=4), trace=True)
    generated = sampler.generate()
    assert 1 <= generated[1, sc.B] <= len(sr.PAIRS)
    if np.any(generated[:, sc.KIND] == sc.TRACK):
        report = measure(
            model, codec, generated, sampler.policy, trace=np.asarray(sampler.trace)
        )
        assert report["diagnostics"]["max_probability_error"] < 1e-4


def test_gradient_to_profile_is_from_played_instruments_only():
    codec, raw = example(False)
    model = ScoreModel(len(codec.meters) - 1, 128, 32, 1, profile=True)
    x = torch.tensor(raw[None], dtype=torch.long)
    loss, notes = model(x)
    assert notes == 20
    loss.backward()
    assert torch.isfinite(loss)
    assert model.profile.net[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("guide", [False, True])
def test_verify_requires_nonzero_profile_and_all_attributes(guide):
    from experiments.score_panel import verify

    c, raw = example(guide)
    verify(raw, c)
    for kind, field in (
        (sc.PLAN, sc.B),
        (sc.DECLARE, sc.A),
        (sc.NOTE, sc.VELOCITY),
        (sc.NOTE, sc.DURATION),
        (sc.TRACK, sc.B),
    ):
        broken = raw.copy()
        idx = np.flatnonzero(broken[:, sc.KIND] == kind)[0]
        broken[idx, field] = 0
        with pytest.raises(ValueError, match="Unreachable"):
            verify(broken, c)
    broken = raw.copy()
    broken[1, sc.VELOCITY] = 1
    with pytest.raises(ValueError, match="Unreachable"):
        verify(broken, c)
