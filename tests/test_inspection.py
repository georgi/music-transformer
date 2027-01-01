"""Cross-check probability interventions and metrics with small known examples."""

import numpy as np
import pytest
import torch

from experiments.history import prefixes, score
from experiments.inspect_compound import (
    describe_next,
    inspect,
    meter_limits,
    nucleus,
    repeat_spans,
)
from experiments.intervene import ablate, repeated_probe
from experiments.metrics import bootstrap_delta, event_metrics, tonal_coverage
from src.compound_model import CompoundModel
from src.music_corpus import tokenizer


@pytest.fixture
def example():
    v = tokenizer().vocab
    model = CompoundModel(v, context=512, width=32, layers=2, form=True).eval()
    a = [
        v[k]
        for k in (
            "MASK_None",
            "Position_1",
            "Program_0",
            "Pitch_61",
            "Velocity_63",
            "Duration_0.2.4",
        )
    ]
    d = [*a[:2], v["Program_-1"], v["PitchDrum_36"], *a[4:]]
    bar = [[v[name]] + [v["PAD_None"]] * 5 for name in ("Bar_None", "TimeSig_4/4")]
    rows = torch.tensor(
        [
            [v["BOS_None"]] + [0] * 5,
            *bar,
            a,
            d,
            d,
            d,
            *bar,
            a,
            [v["EOS_None"]] + [0] * 5,
        ]
    )
    return model, v, rows


def test_drum_intro_replays_observed_program_decisions(example):
    from experiments.drum_branch import treatment
    from experiments.drum_intro import measure

    model, v, x = example
    x[3] = x[4]
    d = measure(model, v, x.numpy())
    assert d["first_pitched"] == 2 and d["count"] == 5
    assert set(d["modes"]) == {"1.1", "2.1", "no_form", "clean", "unit_temperature"}
    assert all(0 <= p <= 1 for p in d["p"])
    for mode in ("entry", "2.1", "clean"):
        with treatment(model, v["Program_-1"], mode, 3.0):
            model.generate(32, 7, history=x[:7], new_bars=1)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_policy_matches_product_of_field_probabilities(example):
    model, v, x = example
    note = x[:, 0] == model.note
    target = x[note]
    limits = meter_limits(model, x)[note]
    h = torch.randn(len(target), 32)
    result = describe_next(model, h, target, limits, 1.0)
    for i, t in enumerate(target):
        expected = (model.event_head(h[i])[:3] / 0.95).softmax(-1)[1]
        for j, scores in enumerate(model._note_logits(h[i], t), 1):
            if j == 1:
                positions = model.positions
                valid = (positions >= 1) & (positions < 16)
                scores = scores.masked_fill(~valid, -torch.inf)
            if j == 3:
                drums = model.drum_pitches
                scores = scores.masked_fill(
                    drums != (t[2] == v["Program_-1"]), -torch.inf
                )
            expected = expected * (scores / 0.95).softmax(-1)[model.labels[j, t[j]]]
        torch.testing.assert_close(
            result["same_row"][i], expected, atol=1e-14, rtol=2e-5
        )
    assert torch.all(result["same_row"] <= result["stay"])
    assert torch.equal(
        nucleus(torch.tensor([[0.0, -50.0]]), 0.95), torch.tensor([[1.0, 0.0]])
    )


def test_cached_replay_and_independent_heads(example):
    model, _v, x = example
    assert repeat_spans(x.numpy(), model.note).tolist() == [
        0,
        0,
        0,
        1,
        1,
        2,
        3,
        0,
        0,
        1,
        0,
    ]
    with torch.inference_mode():
        hidden = []
        cache = memory = None
        for row in x[:-1]:
            z = model._embed(row.view(1, 1, 6))
            z, memory = model.form.step(z, row[0].view(1, 1), memory)
            out = model.backbone(inputs_embeds=z, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            hidden.append(out.last_hidden_state[0, 0])
        base = inspect(model, x, torch.stack(hidden))
        assert base["cached_cosine_min"] > 0.99999
        test = ablate(model, x[:-1], torch.where(x[:-1, 0] == model.note)[0])
        assert len(test["ablations"]) == 2
        assert test["baseline"]["same_row"] == pytest.approx(
            base["policy"]["1.0"]["all"]["same_row"], rel=0.0001
        )
        probes = repeated_probe(model, x[:4], [1, 2, 4])
        assert len(probes["normal-1.0"]["stay"]) == 3
        assert not any(
            b.self_attn.o_proj._forward_pre_hooks for b in model.backbone.layers
        )


def test_history_target_preserved(example):
    model, v, x = example
    bars = np.tile(x[1:4].numpy(), (1, 1))
    bars = np.concatenate((bars[:2], np.repeat(bars[2:], 6, axis=0)))
    song = np.tile(bars, (69, 1))
    song[2::8, 3] = 5 + np.arange(69)
    tests = {name: (r, n) for name, r, n in prefixes(song, v, 4)}
    for rows, size in tests.values():
        np.testing.assert_array_equal(rows[-size:], song[64 * 8 : 68 * 8])
    assert not np.array_equal(tests["permuted"][0], tests["64"][0])
    np.testing.assert_array_equal(
        tests["permuted"][0][-20 * 8 :], tests["64"][0][-20 * 8 :]
    )
    assert tests["2"][0][0, 0] == len(v)
    assert score(model, *tests["2"])["notes"] == 24


def test_measure_empty_and_silent_and_paired(example):
    _model, v, x = example
    summary = event_metrics(x.numpy(), v)
    assert summary["duplicate_notes"] == 2
    assert summary["programs"] == 2 and summary["pitched_notes"] == 2
    assert summary["return_32_eligible"] is None
    assert not summary["return_32"]
    assert event_metrics(x[:3].numpy(), v, complete=False)["diatonic"] is None
    assert tonal_coverage(np.arange(12)) == 7 / 12
    a = {1: {"t": 2}, 2: {"t": 1}}
    b = {2: {"t": 2}, 1: {"t": 3}}
    assert bootstrap_delta(a, b, "t")["low"] == 1
    with pytest.raises(ValueError):
        bootstrap_delta(a, {2: b[2]}, "t")


def test_head_interchange_is_local(example):
    from experiments.patch import patch

    model, _, x = example
    probe = patch(model, x[:4], x[4], copies=4)
    reference = repeated_probe(model, x[:4], [1, 4])["normal-1.0"]
    for i, key in enumerate(["clean", "corrupt"]):
        assert probe[key][0] == pytest.approx(reference["same_row"][i], rel=0.0001)
    assert set(probe) == {"clean", "corrupt", "1.1", "2.1"}
    assert all(
        not layer.self_attn.o_proj._forward_pre_hooks for layer in model.backbone.layers
    )


def test_matched_reference_steering(example):
    from experiments.steer import Focus, Steer

    model, _, x = example
    config = Focus(layer=1, head=1, bias=4, first=2, lag=1, period=4, span=1)
    assert [config.source(i) for i in range(1, 7)] == [0, 1, 0, 0, 0, 5]

    def run():
        memory = cache = None
        h = []
        for row in x:
            r = row[None, None]
            emb, memory = model.form.step(model._embed(r), r[..., 0], memory)
            out = model.backbone(
                inputs_embeds=emb, past_key_values=cache, use_cache=True
            )
            cache = out.past_key_values
            h.append(out.last_hidden_state)
        return torch.cat(h, 1)

    with torch.inference_mode():
        baseline = run()
        with Steer(model, config) as steering:
            changed = run()
        assert len(steering.trace) == 4
        torch.testing.assert_close(changed[:, :7], baseline[:, :7], atol=0, rtol=0)
        assert not torch.equal(changed[:, 7:], baseline[:, 7:])
        assert all(
            shifted > original and error < 1e-5
            for *_, original, shifted, error in steering.trace
        )
        torch.testing.assert_close(run(), baseline, atol=0, rtol=0)


def test_measured_attention_and_ablations(example):
    from experiments.recall_heads import inspect as recall

    model, _, x = example
    repeated = torch.cat([x[:1], x[1:4].repeat(9, 1), x[-1:]])
    data = recall(model, repeated, heads=[(1, 1), (2, 1)])
    assert data["cohorts"]["return"]["n"] == 5
    assert 0 < data["layer-1"]["attention"][0] < 1
    assert data["cohorts"]["return"]["1.1"]["total"] > 0
    pair = recall(model, repeated, heads=[(1, 1), (2, 1)], joint=True)
    stats = pair["cohorts"]["return"]
    assert stats["joint"]["total"] > 0
    assert stats["1.1"]["total"] == pytest.approx(
        data["cohorts"]["return"]["1.1"]["total"]
    )
    assert all(
        not layer.self_attn._forward_pre_hooks for layer in model.backbone.layers
    )


def test_adjustment_zero_matches_original(example):
    from experiments.policies import sampler_adjustment

    model, _, _ = example
    original = model.generate(48, seed=8)
    with sampler_adjustment(model):
        assert model.generate(48, seed=8) == original
    assert not model.backbone.embed_tokens._forward_pre_hooks


def test_pitch_counterfactual_changes_only_the_donor(example):
    from experiments.pitch_intervention import choose, measure, summarize

    model, v, x = example
    # Three matching notes. The second follows a different two-event cue.
    bar = x[1:4].clone()
    control = bar.clone()
    control[1, 0] = v["TimeSig_3/4"]
    seq = torch.cat([x[:1], bar, control, bar])
    assert choose(seq.numpy(), model, 42, width=2, distance=2) is None
    trial = choose(seq.numpy(), model, 42, width=2, distance=1)
    assert (trial["source"], trial["control"], trial["query"]) == (3, 6, 9)
    assert abs(trial["altered_pitch"] - trial["original_pitch"]) == 1
    before = seq.clone()
    outcomes = measure(model, seq, trial, layer=1, head=1)
    assert torch.equal(before, seq)
    assert not model.backbone.layers[0].self_attn.o_proj._forward_pre_hooks
    for mode in outcomes.values():
        assert 0 < mode["original"] + mode["altered"] < 1
    summary = summarize({0: {"data": outcomes}})
    assert summary["donor_vs_control"]["original"]["mean_change"] == pytest.approx(
        outcomes["source_changed"]["original"] - outcomes["control_changed"]["original"]
    )
    with pytest.raises(ValueError, match="Head index"):
        measure(model, seq, trial, layer=1, head=100)
    with pytest.raises(ValueError, match="Layer index"):
        measure(model, seq, trial, layer=0, head=1)


def test_cached_pitch_trace_matches_full_forward_per_head(example):
    from experiments.pitch_intervention import measure
    from experiments.pitch_trace import trace

    _, v, x = example
    # Two heads per layer, both early and late. All four final-query swaps
    # must agree with the independent full-sequence hook implementation.
    model = CompoundModel(v, context=128, width=128, layers=2, form=True).eval()
    trial = {
        "query": 9,
        "source": 3,
        "control": 6,
        "original_pitch": v["Pitch_61"],
        "altered_pitch": v["Pitch_62"],
    }
    seq = torch.cat([x[:1], x[1:4].repeat(3, 1)])
    result = trace(model, seq, trial)
    assert result["error"] < 1e-4
    for layer in (1, 2):
        for head in (1, 2):
            ref = measure(model, seq, trial, layer, head)
            for name, condition in [
                ("clean", "original"),
                ("edited", "source_changed"),
                (f"{layer}.{head}:whole", "source_changed_head_restored"),
            ]:
                orig, alt, odds = result["outputs"][name]
                assert orig == pytest.approx(ref[condition]["original"], abs=1e-6)
                assert alt == pytest.approx(ref[condition]["altered"], abs=1e-6)
                assert odds == pytest.approx(-ref[condition]["log_odds"], abs=5e-5)
    # A pitch change cannot alter first-layer values upstream of it.
    # With bar memory off only that note's value is changed at layer one.
    model.form = None
    out = trace(model, seq, trial)["outputs"]
    for head in (1, 2):
        assert out[f"1.{head}:note_value"] == pytest.approx(
            out[f"1.{head}:values"], abs=5e-5
        )
        assert out[f"1.{head}:other_values"] == pytest.approx(out["edited"], abs=5e-5)


def test_audio_trace_discards_each_counterfactual_before_the_next(example):
    from experiments.playback import midi_clock, replay
    from experiments.steer import Focus

    model, v, x = example
    rows = torch.cat([x[:1], x[1:4].repeat(5, 1), x[-1:]])
    clock = midi_clock(rows.numpy(), v)
    assert clock[6] == (2125, 2, 61, 0)
    records, error, _ = replay(
        model, rows, clock, 0, 10000, Focus(layer=1, head=1, bias=0)
    )
    assert len(records) == 4 and error < 1e-5
    assert not model.backbone.embed_tokens._forward_pre_hooks
    head = model.backbone.layers[0].self_attn.o_proj
    assert not head._forward_pre_hooks

    def zero(mod, args):
        y = args[0].clone()
        y[:, -1] = 0  # one head in the test model
        return (y,)

    @torch.inference_mode()
    def conditional(j):
        prefix = rows[None, :j]
        emb = model.form(model._embed(prefix), prefix[..., 0])
        h = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1]
        logits = list(model._note_logits(h, rows[j : j + 1]))[2]
        return float(logits.softmax(-1)[0, model.labels[3, rows[j, 3]]])

    for r in records:
        assert r["source"][1] < r["target"][1]
        assert r["with"] == pytest.approx(conditional(r["index"]), abs=1e-6)
        handle = head.register_forward_pre_hook(zero)
        try:
            assert r["without_head"] == pytest.approx(conditional(r["index"]), abs=1e-6)
        finally:
            handle.remove()


@torch.inference_mode()
def test_prefilled_prefix_matches_incremental_state(example):
    from experiments.policies import sampler_adjustment
    from experiments.priming import prompts
    from experiments.priming import score as phrase_score

    model, v, x = example
    sequence = torch.cat([x[:1], x[1:4].repeat(25, 1), x[-1:]])
    cases = list(prompts(sequence.numpy(), v))
    assert len(cases) == 3
    _, raw, ref, control = cases[-1]
    original, cache, memory = model._prefill_bars(raw)
    assert cache.get_seq_length() == len(raw)
    step_cache = state = None
    for row in torch.from_numpy(raw):
        xrow = row.view(1, 1, 6)
        emb, state = model.form.step(model._embed(xrow), xrow[..., 0], state)
        step_cache = model.backbone(
            inputs_embeds=emb, past_key_values=step_cache, use_cache=True
        ).past_key_values
    for a, b in zip(memory, state, strict=True):
        torch.testing.assert_close(a, b)
    for a, b in zip(cache.layers, step_cache.layers, strict=True):
        torch.testing.assert_close(a.keys, b.keys, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(a.values, b.values, atol=2e-5, rtol=2e-5)
    with sampler_adjustment(model, ramp=8, program_prior=3):
        generated = model.generate(138, 832, history=raw, new_bars=3)
    assert generated[: len(raw)] == original
    new = np.array(generated[len(raw) :])
    assert 1 <= (new[:, 0] == model.bar).sum() <= 3
    assert phrase_score(new, ref, control, v)["specificity"] == 0
    with pytest.raises(ValueError, match="complete bars"):
        model.generate(128, 1, history=sequence)
