import numpy as np
import pytest
import torch

from experiments import guide_sweep
from experiments.part_cue import candidates, histories, interventions, measure, readout
from experiments.score_panel import verify
from src import outline as ol
from src import score_arranger as sa
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreState


def phrase(outline=False):
    codec = (ol.OutlineCodec if outline else sc.ScoreCodec)(tokenizer().vocab)
    s = ScoreState(codec)
    s.push(sc.PLAN, 17)
    for pg in (sc.DRUM, 2, 7):
        s.push(sc.DECLARE, pg)
    if outline:
        for i in range(17):
            s.push(ol.OUTLINE, sc.NEW + (16 if i == 16 else 0), 2, 2, 2)
    for bar in range(1, 18):
        s.push(sc.BAR, 1)
        if bar in (1, 5):
            for pg in (2, 7):
                s.push(sc.TRACK, pg, sc.NEW)
                s.push(sc.NOTE, 1, 18 + bar + pg, 2, 2)
                if pg == 2 and bar == 5:
                    s.push(sc.NOTE, 3, 33, 3, 2)
        elif bar == 17:
            s.push(sc.TRACK, sc.DRUM, sc.NEW)
            s.push(sc.NOTE, 1, 15, 2, 2)
            s.push(sc.TRACK, 2, sc.NEW + 16)
            s.push(sc.TRACK, 7, sc.NEW + 16)
    s.push(sc.EOS)
    return codec, np.array(s.rows, dtype=np.int16)


def test_second_decision_does_not_determine_cue_selection():
    codec, raw = phrase()
    (trial,) = candidates(raw)
    assert trial["lag"] == 16 and trial["alternative"] == 12
    assert trial["first"] and trial["gap"]
    assert trial["legal"] == [0, 12, 16]
    assert trial["bar"] == 17
    four = histories(raw, trial)
    verify(four[1], codec)
    assert four[1, -1, sc.COUNT] == 2
    assert four[2, -1, sc.COUNT] == 1
    assert four[2, -1, sc.B] == sc.NEW + 12
    assert four[3, -1, sc.LINK] == trial["root"]
    raw[-2, sc.B] = sc.NEW
    assert list(candidates(raw)) == [trial]
    np.testing.assert_array_equal(histories(raw, trial), four)
    early = raw.copy()
    early[(early[:, sc.KIND] == sc.BAR) & (early[:, sc.MEASURE] == 5), sc.A] = 2
    assert not list(candidates(early))


def test_generated_clip_moves_both_parts_then_only_the_first():
    from experiments.cue_audio import clips

    codec, raw = phrase()
    (trial,) = candidates(raw)
    original = raw.copy()
    trial["sampled_lag"] = [16, 12, 16]
    takes = dict(clips(raw, codec, trial))
    np.testing.assert_array_equal(original, raw)
    assert list(takes) == ["original", "redirect", "restore"]

    def notes(mode, pg):
        rows = takes[mode]
        assert np.sum(rows[:, 0] == codec.bar) == 3
        assert rows[-1, 0] == codec.vocab["EOS_None"]
        return rows[
            (rows[:, 0] == codec.note) & (rows[:, 2] == codec.programs[pg])
        ].tolist()

    assert len(notes("original", 2)) == len(notes("original", 7)) == 1
    assert len(notes("redirect", 2)) == 2
    assert notes("redirect", 2) == notes("restore", 2)
    assert notes("redirect", 7) != notes("restore", 7) == notes("original", 7)
    trial["sampled_lag"] = [16, 16, 12]
    takes = dict(clips(raw, codec, trial, transfer=True))
    assert list(takes) == ["original", "random", "donor"]
    assert notes("original", 2) == notes("random", 2) == notes("donor", 2)
    assert notes("original", 7) == notes("random", 7) != notes("donor", 7)
    trial["sampled_lag"][1] = 0
    with pytest.raises(ValueError, match="complete earlier"):
        list(clips(raw, codec, trial))


@torch.inference_mode()
def test_new_part_reuses_the_original_rng_stream_after_the_header():
    from experiments.cue_audio import clips, write_response
    from src.score_sampling import ScoreSampler

    torch.manual_seed(47)
    codec, raw = phrase()
    (trial,) = candidates(raw)
    history = histories(raw, trial)[1]
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2).eval()
    policy = Policy()
    p = torch.tensor([1.0, 0.0, 0.0])
    direct = ScoreSampler(model, codec, 552, policy)
    written = write_response(
        model, codec, history, trial["follower"], p, direct.rng.get_state(), policy
    )
    for row in history[1:].tolist():
        _, direct.cache = model.step(direct.state.rows[-1], direct.cache)
        direct.state.push(*row[:5])
    _, direct.cache = model.step(direct.state.rows[-1], direct.cache)
    torch.multinomial(p, 1, generator=direct.rng)
    direct.state.push(sc.TRACK, trial["follower"], sc.NEW)
    for event in written:
        assert direct.advance()[:5] == event
    assert direct.advance()[0] != sc.NOTE
    trial.update(sampled_lag=[16, 0, 16], written=written)
    takes = dict(clips(raw, codec, trial))
    assert np.sum(takes["redirect"][:, 0] == codec.note) == 2 + len(written)


@pytest.mark.parametrize("arranger", [True, False])
@torch.inference_mode()
def test_single_block_exchange_agrees_with_full_forward_hook(arranger):
    torch.manual_seed(17391)
    codec, raw = phrase()
    (trial,) = candidates(raw)
    x = torch.tensor(histories(raw, trial, arranger), dtype=torch.long)
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 3, parts=not arranger).eval()
    if arranger:
        sa.verify_plan(x[1].numpy(), codec)
    modes, states, error = interventions(model, x)
    assert error < 1e-4
    expected = model.hidden(x)[:, -1]
    torch.testing.assert_close(states[:4], expected, atol=2e-5, rtol=2e-5)
    for layer, module, label in (
        (0, model.backbone.layers[0].self_attn.o_proj, "attention"),
        (1, model.backbone.layers[1].mlp, "mlp"),
    ):

        def exchange(_, inputs, out):
            result = out.clone()
            result[:, -1] = out.flip(0)[:, -1]
            return result

        with module.register_forward_hook(exchange):
            h = model.hidden(x[:2])[:, -1]
        for j, mode in enumerate(("insert", "restore")):
            target = modes.index(f"{mode}_{label}_{layer + 1}")
            torch.testing.assert_close(states[target], h[j], atol=2e-5, rtol=2e-5)
    result = measure(model, raw, trial, arranger)
    if arranger:
        assert result["choices"]["content_only"]["lag"] == pytest.approx(
            result["choices"]["original"]["lag"], abs=1e-6
        )
    probabilities = readout(model, states, trial)
    true = torch.tensor(raw[-2:-1], dtype=torch.long)
    logits = list(model.logits(states[:1, None], true[None]))[sc.B]
    torch.testing.assert_close(
        probabilities[0], logits[0, 0, trial["legal"]].softmax(-1)
    )


@torch.inference_mode()
def test_bonus_sweep_counts_present_instruments_and_uses_actual_temperature():
    torch.manual_seed(7)
    codec, rows = phrase(outline=True)
    model = ScoreModel(
        len(codec.meters) - 1, 128, 64, 3, outline=True, binding=True
    ).eval()
    out = guide_sweep.measure(model, codec, rows, None, Policy())
    assert len(out["positions"]) == out["followed"] == 2
    assert all(0 <= p <= 1 for p in out["probabilities"])
    p = np.asarray(out["probabilities"])
    for bonus in (0, 1.25, 4):
        expected = 1 / (1 + np.exp(-np.log(p / (1 - p)) - bonus / 0.95))
        np.testing.assert_allclose(guide_sweep.shift(p, bonus, 0.95), expected)


def percussion():
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 12)
    for pg in [1, 2, 3, 7]:
        state.push(sc.DECLARE, pg)
    for bar in range(1, 13):
        state.push(sc.BAR, 1)
        if bar in (1, 10, 11):
            state.push(sc.TRACK, sc.DRUM, sc.NEW)
            state.push(sc.NOTE, 1, 1 + bar, 2, 2)
            state.push(sc.TRACK, 7 if bar == 10 else 2, sc.NEW)
            state.push(sc.NOTE, 2, 11 + bar, 2, 2)
        elif bar == 12:
            state.push(sc.TRACK, sc.DRUM, sc.NEW + 11)
            state.push(sc.TRACK, 2, sc.NEW + 11)
    state.push(sc.EOS)
    return codec, np.array(state.rows, dtype=np.int16)


@pytest.mark.parametrize("arranger", [True, False])
@torch.inference_mode()
def test_drum_cue_hides_pitched_player_and_preserves_percussion_length(arranger):
    from experiments import drum_cue, entry

    torch.manual_seed(781)
    codec, raw = percussion()
    trial = drum_cue.first(raw)
    assert (trial["bar"], trial["lag"], trial["alternative"]) == (12, 11, 1)
    assert trial["palette"] == [2, 3, 7]
    assert trial["options"] == [[0, 1, 11], [0], [0, 2]]
    h = histories(raw, trial, arranger)
    (sa.verify_plan if arranger else verify)(h[1], codec)
    assert np.array_equal(h[0, :-1], h[1, :-1])
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2, parts=not arranger).eval()
    result = drum_cue.measure(model, raw, trial, arranger)
    score = entry.measure(model, raw, entry.structure(raw), None, arranger=arranger)
    assert result["choices"]["original"]["far"] == pytest.approx(
        score["probabilities"][-1], abs=1e-6
    )
    assert result["choices"]["original"]["far"] == result["choices"]["original"]["lag"]
    # A different answer can alter the observed label alone.
    raw[-2, sc.A] = raw[-2, sc.PROGRAM] = 7
    raw[-2, sc.B] = sc.NEW + 2
    raw[-2, sc.LINK] = np.where((raw[:, sc.KIND] == sc.TRACK) & (raw[:, sc.A] == 7))[0][
        0
    ]
    verify(raw, codec)
    assert drum_cue.first(raw) == trial
    alt = drum_cue.measure(model, raw, trial, arranger)
    assert alt["observed"] != result["observed"]
    assert alt["choices"] == result["choices"]


@pytest.mark.parametrize("scope", ["drums", "pitched"])
@torch.inference_mode()
def test_instrument_scope_same_during_incremental_choice_and_replay(scope):
    from experiments.score_playback import reference_probs
    from experiments.score_probe import alternatives
    from src.score_sampling import ScoreSampler

    torch.manual_seed(9070)
    codec, raw = percussion()
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2).eval()
    z = torch.tensor(raw, dtype=torch.long)
    hidden = model.hidden(z[None, :-1])[0]
    history = []
    _, legal = alternatives(z, codec, True, history_features=history)
    prior = torch.as_tensor(np.asarray(history))
    opts = {"distant_bias": 1.5, "revisit_cost": 1.5}
    policy = Policy(**opts, distant_scope=scope)
    values = [
        reference_probs(model, hidden, z[1:], legal, p, prior)
        for p in (Policy(), Policy(**opts), policy)
    ]
    default, both, one = values
    sampler = ScoreSampler(model, codec, 0, policy, trace=True)
    j = 0
    for i, row in enumerate(raw[1:].tolist(), 1):
        k, pg = row[:2]
        if k == sc.TRACK:
            active = scope == ("drums" if pg == sc.DRUM else "pitched")
            torch.testing.assert_close(one[j], (both if active else default)[j])
            options = sampler.state.options_b(k, pg)
            state, _ = model.attribute_step(
                model.project(hidden[i - 1]), 0, torch.tensor(k)
            )
            _, logits = model.attribute_step(state, 1, torch.tensor(pg + model.pg))
            choice = sampler.draw(logits, options, kind=k, field=sc.B, program=pg)
            assert sampler.trace[-1][4] == pytest.approx(
                float(one[j, choice - sc.NEW]), abs=1e-6
            )
            j += 1
        sampler.state.push(*row[:5])
    assert (both[-2:, 11] > default[-2:, 11]).all()
    with pytest.raises(ValueError, match="current instrument"):
        policy.adjust_references(torch.zeros(2), torch.tensor([0, 8]))


def test_revisit_cost_changes_only_the_selected_instruments():
    lags = torch.tensor([0, 1, 8, 16])
    history = torch.tensor([[[0, 0], [1, 0], [0, 0], [2, 0]]] * 2)
    policy = Policy(distant_bias=1.5, revisit_cost=1.5, distant_scope="pitched")
    x = policy.adjust_references(
        torch.zeros(2, 4), lags, history, program=torch.tensor([1, 4])
    )
    assert x.tolist() == [[0, 0, 0, 0], [0, 0, 1.5, -1.5]]
    with pytest.raises(ValueError):
        Policy(distant_scope="drums")
    with pytest.raises(ValueError):
        Policy(distant_bias=1.5, distant_scope="brass")
