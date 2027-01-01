"""Lossless reference encoding, training causality and score sampling invariants."""

import numpy as np
import pytest
import torch

from src import outline as ol
from src import score_codec as sc
from src import score_vertical as sv
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState, append_cache


@pytest.fixture(params=[sc.ScoreCodec, ol.OutlineCodec])
def example(request):
    v = tokenizer().vocab
    codec = request.param(v)

    def marker(name):
        return [v[name]] + [v["PAD_None"]] * 5

    def note(pos, pg, pitch):
        name = "PitchDrum" if pg == -1 else "Pitch"
        return [
            v[k]
            for k in (
                "MASK_None",
                f"Position_{pos}",
                f"Program_{pg}",
                f"{name}_{pitch}",
                "Velocity_63",
                "Duration_0.2.4",
            )
        ]

    start = [marker("Bar_None"), marker("TimeSig_4/4")]
    drums = note(0, -1, 36)
    part = [note(0, 0, 66), note(0, 0, 60), drums, drums, note(1, 0, 68)]
    diff = [note(0, 0, 66), drums, note(1, 0, 68)]
    change = [marker("Bar_None"), marker("TimeSig_3/4")]
    packed = np.asarray(
        start
        + part
        + start
        + diff
        + start
        + start
        + part
        + start
        + part
        + change
        + part,
        dtype=np.int16,
    )
    return codec, packed


def test_context_masks_are_relative_and_unchanged_by_future_events(example):
    from src.score_train import Windows

    c, x = example
    header = x[:2]
    a = x[3].copy()
    b = a.copy()
    b[2] = c.vocab["Program_33"]
    b[3] = c.vocab["Pitch_67"]
    b2 = b.copy()
    b2[3] = c.vocab["Pitch_68"]
    after = x[6].copy()
    after[2] = c.vocab["Program_42"]
    (raw,) = c.windows(np.vstack([header, a, b, header, a, b2, after]))
    sv.verify_vocabulary(c)
    bits = sv.encode(raw)
    hits = np.flatnonzero(raw[:, sc.KIND] == sc.NOTE)
    bass, next_note = 1 << ((60 - 21) % 12), 1 << ((68 - 21) % 12)
    np.testing.assert_array_equal(
        bits[hits], [[0, 0], [bass, 0], [bass, 0], [0, bass | next_note]]
    )
    # A bad link must never turn a future target into context.
    invalid = raw.copy()
    recalled = (raw[:, sc.KIND] == sc.TRACK) & (raw[:, sc.B] > sc.NEW)
    invalid[recalled, sc.LINK] = len(raw)
    with pytest.raises(ValueError):
        sv.encode(invalid)
    corpus = Windows([raw], transpose=5, vertical=True)
    for delta in [-5, -1, 0, 3, 5]:
        shifted = corpus[0, delta].numpy()
        np.testing.assert_array_equal(
            shifted[:, sc.COLUMNS :], sv.encode(shifted[:, : sc.COLUMNS])
        )
    for j in hits:
        changed = raw.copy()
        changed[j, sc.B] += 1
        changed[j, sc.DURATION] = 4
        np.testing.assert_array_equal(sv.encode(changed)[: j + 1], bits[: j + 1])


def test_interval_head_is_equivariant_and_zero_on_empty_context():
    head = sv.VerticalHead(32)
    h = torch.randn(4, 32)
    logits = torch.zeros(4, sc.MAX_LAG + 1)
    mask = torch.tensor([[0, 0], [1, 0], [8, 41], [2049, 1]])
    x = head(logits, h, mask)
    assert torch.count_nonzero(x[0]) == 0
    assert torch.count_nonzero(x[:, sc.PITCHES :]) == 0
    assert torch.count_nonzero(x[1:, :12])
    for k in (-5, -1, 0, 4, 6, 12):
        y = head(logits, h, sv.rotate(mask, k))
        torch.testing.assert_close(y[:, :12], torch.roll(x[:, :12], k, 1))


@pytest.mark.parametrize("rotary", ["token", "pitch"])
def test_live_vertical_logits_match_teacher_forced_and_cached(example, rotary):
    from src.score_train import Windows

    codec, x = example
    (raw,) = codec.windows(x)
    packed = Windows([raw], vertical=True)[0].long()[None]
    core = packed[:, :, : sc.COLUMNS]
    model = ScoreModel(
        len(codec.meters) - 1,
        128,
        32,
        1,
        outline=isinstance(codec, ol.OutlineCodec),
        rotary=rotary,
        vertical=True,
    )
    loss, _ = model(packed)
    loss.backward()
    assert model.vertical.relative[0].weight.grad.abs().max() > 0
    model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(core)[0], loss)
        h = model.hidden(core[:, :-1])
        expected = list(model.logits(h, core[:, 1:]))[sc.B][0]
        sampler = ScoreSampler(model, codec, 931)
        seen = []

        def replay(scores, allowed, *, field=0, **kwargs):
            step = len(sampler.state.rows)
            value = int(raw[step, field])
            assert value in allowed
            if field == sc.B and raw[step, sc.KIND] == sc.NOTE:
                n = sc.DRUMS if raw[step, sc.PROGRAM] == sc.DRUM else sc.PITCHES
                torch.testing.assert_close(
                    scores[:n], expected[step - 1, :n], atol=2e-6, rtol=2e-5
                )
                seen.append(step)
            return value

        sampler.draw = replay
        np.testing.assert_array_equal(sampler.generate(), raw)
        assert len(seen) == (raw[:, sc.KIND] == sc.NOTE).sum()


@pytest.mark.parametrize("rotary", ["token", "pitch"])
@pytest.mark.parametrize("vertical", [True, False])
def test_ensemble_pitch_replay_changes_only_the_source(example, rotary, vertical):
    from experiments.ensemble import candidates, measure, predict, summarize

    c, x = example
    header = x[:2]
    a, b = x[2].copy(), x[3].copy()
    b[2] = c.vocab["Program_33"]
    a2, b2 = a.copy(), b.copy()
    a2[4] = b2[4] = c.velocities[1]
    song = np.vstack([header, a, b, header, header, a2, b2])
    (raw,) = c.windows(song)
    (trial,) = candidates(raw)
    assert trial["separation"] == 2 and trial["bar"] == 3
    before = raw.copy()
    model = ScoreModel(
        len(c.meters) - 1,
        128,
        32,
        1,
        outline=isinstance(c, ol.OutlineCodec),
        rotary=rotary,
        vertical=vertical,
    ).eval()
    r = measure(model, raw, trial, 1)
    assert r["max_error"] < 1e-4 and not model.backbone.layers[0]._forward_pre_hooks
    np.testing.assert_array_equal(raw, before)
    with torch.inference_mode():
        q = trial["query"]
        rows = torch.tensor(raw[:q], dtype=torch.long)[None]
        rows[0, trial["source"], sc.B] += 1
        h = model.hidden(rows)[0, -1:]
        y = torch.tensor(raw[q]).long()
        probs = predict(model, h, y, masks=sv.query_context(rows, y))
    assert r["p_target"]["edited"] == pytest.approx(
        float(probs[0, r["target"] - 1]), abs=1e-6
    )
    stats = summarize({"a": r, "b": measure(model, raw, trial, -1)})
    assert stats["selected"] in r["attention"]
    assert ("vertical_restored" in stats["held_back"]) == vertical
    # A previous matching part that was replayed in the interim is ineligible.
    (retrieved,) = c.windows(np.vstack([header, a, b, header, a, header, a2, b2]))
    assert list(candidates(retrieved)) == []


def test_sounding_intervals_match_expanded_instruments(example):
    from experiments.intervals import analyze, describe, pairs
    from experiments.texture import Grid

    start = np.array([4, 0, 0, 2, 1])
    end = np.array([6, 4, 2, 4, 3])
    i, j = pairs(start, end)
    expected = {(1, 2), (1, 4), (1, 3), (2, 4), (3, 4)}
    assert len(i) == len(expected)
    assert {tuple(sorted(t)) for t in zip(i, j)} == expected
    out = describe(
        start,
        end,
        np.array([0, 0, 1, 1, 0]),
        np.array([65, 60, 61, 64, 72]),
        np.array([0, 0, 0, 1, 0], bool),
    )
    assert out["within"] is None  # The octave is excluded.
    assert out["cross_attack"] == 1
    assert out["cross_held"] == 1 / 4
    assert out["mixed_pair"] == 0
    assert out["written_pair"] == 1
    assert out["all_ticks"] == 6 and out["all"] == 0.5
    c, x = example
    (raw,) = c.windows(x)
    out = analyze(raw, c.decode(raw), Grid(c.vocab))
    assert out["cross_ticks"] == 0
    assert out["within_ticks"] > 0


def test_chain_statistics_use_previous_instrument_and_meter(example):
    from experiments.feedback import rates, summarize

    codec, x = example
    (raw,) = codec.windows(x)
    stats = summarize(raw)
    # The third bar is empty and the last bar changes meter.
    for k in ("pitched", "drums"):
        assert stats[k]["parts"] == 5
        assert stats[k]["after_gap"] == stats[k]["reuse_gap"] == 1
        assert stats[k]["after_0"] == 1 and stats[k]["after_1"] == 1
        assert rates(stats[k])["chain"]["1"]["p"] == 1
        assert stats[k]["implicit_notes"] == 0
    assert stats["pitched"]["copies"] == 2
    assert stats["drums"]["copies"] == 3
    (written,) = codec.windows(x, references=False)
    baseline = summarize(written)
    assert baseline["pitched"]["implicit_notes"] == stats["pitched"]["copied_notes"]
    assert baseline["drums"]["copies"] == 0


def test_round_trip_and_chain(example):
    from experiments.arrangement import analyze

    c, x = example
    (score,) = c.windows(x)
    expected = c.prepare(x)
    np.testing.assert_array_equal(c.decode(score[:, :5]), expected)
    assert score[1, sc.A] == 6 and int(score[:, sc.COUNT].sum()) == 19
    plan = analyze(score, c)
    assert plan["realized"] == 1 and plan["unused"] == 0
    if isinstance(c, ol.OutlineCodec):
        assert plan["program_count_agreement"] == 1
        assert plan["density_agreement"] == 1
        assert plan["harmony_agreement"] == 1 and plan["return_satisfied"] == 1
    track = score[(score[:, 0] == sc.TRACK) & (score[:, sc.A] == 2)]
    # The first phrase returns after two bars of contrast and then repeats.
    # A time signature change prevents further reuse.
    assert track[:, sc.B].tolist() == [1, 1, 4, 2, 1]
    assert track[2, sc.LINK] == track[3, sc.LINK] > 0
    assert (score[:, sc.LINK] < np.arange(len(score)) + 1).all()
    (uncompressed,) = c.windows(x, references=False)
    assert len(uncompressed) > len(score)
    np.testing.assert_array_equal(c.decode(uncompressed), expected)
    blocks = list(c.windows(x, context=14))
    assert len(blocks) > 1 and max(map(len, blocks)) <= 14
    assert blocks[0][0, 0] == sc.BOS and blocks[1][0, 0] == sc.CONT
    assert blocks[0][-1, 0] == sc.MORE and blocks[-1][-1, 0] == sc.EOS
    np.testing.assert_array_equal(
        np.concatenate([c.decode(w) for w in blocks]), expected
    )


def test_reconstruct_inputs_incrementally(example):
    c, x = example
    (score,) = c.windows(x)
    state = ScoreState(c)
    for row in score[1:].tolist():
        kind, a, b = row[:3]
        assert kind in state.kinds()
        if a:
            assert a in state.options_a(kind)
        if b:
            assert b in state.options_b(kind, a)
        assert state.push(*row[:5]) == row
    assert state.ended and state.notes == 19
    damaged = score.copy()
    damaged[np.flatnonzero(score[:, 0] == sc.TRACK)[0], sc.B] = 2
    with pytest.raises(ValueError, match="Reference"):
        c.decode(damaged)
    with pytest.raises(ValueError, match="missing"):
        c.decode(score[:-1])
    np.testing.assert_array_equal(c.decode(score[:-1], partial=True), c.prepare(x))


@pytest.mark.parametrize("memory", [True, False])
@pytest.mark.parametrize("rotary", ["token", "clock", "pitch"])
def test_score_loglikelihood_and_cache(example, memory, rotary):
    c, x = example
    (raw,) = c.windows(x)
    rows = torch.as_tensor(raw, dtype=torch.long)
    model = ScoreModel(
        len(c.meters) - 1,
        context=128,
        width=32,
        layers=2,
        form=memory,
        parts=memory,
        outline=isinstance(c, ol.OutlineCodec),
        rotary=rotary,
    )
    loss, count = model(rows[None])
    loss.backward()
    assert count == 19 and torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    model.eval()
    with torch.inference_mode():
        padded = torch.nn.functional.pad(rows[None], (0, 0, 0, 12))
        torch.testing.assert_close(model(padded)[0], loss)
        full = model.hidden(rows[None])
        cache = None
        for i, row in enumerate(rows.tolist()):
            step, cache = model.step(row, cache)
            torch.testing.assert_close(step, full[0, i], rtol=3e-5, atol=3e-5)
        store = append_cache(model)
        state = (store, None, {})
        for i, row in enumerate(rows.tolist()):
            step, state = model.step(row, state)
            torch.testing.assert_close(step, full[0, i], rtol=3e-5, atol=3e-5)
            assert store.get_seq_length() == i + 1
            if not i:
                ptr = store.layers[0].keys.data_ptr()
            assert store.layers[0].keys.data_ptr() == ptr
        store.reset()
        assert store.get_seq_length() == 0
        # No information about the contents of a new part can leak into its header.
        changed = rows.clone()
        first = int(torch.where(rows[:, 0] == sc.NOTE)[0][0])
        changed[first, sc.B] += 1
        future = model.hidden(changed[None])
        torch.testing.assert_close(future[:, :first], full[:, :first])
        if memory:
            part = model.parts(model.embed(rows[None]), rows[None])
            part2 = model.parts(model.embed(changed[None]), changed[None])
            refs = (
                (rows[:, sc.KIND] == sc.TRACK)
                & (rows[:, sc.B] > sc.NEW)
                & (rows[:, sc.PROGRAM] == sc.DRUM)
            )
            assert not torch.equal(part[:, refs], part2[:, refs])
        counts = rows.clone()
        counts[:, sc.COUNT] += 11
        torch.testing.assert_close(model.hidden(counts[None]), full)
        if model.outline:
            i = int(torch.where(rows[:, 0] == ol.OUTLINE)[0][-1])
            changed = rows.clone()
            changed[i, sc.B] = (changed[i, sc.B] % ol.HARMONIES) + 1
            altered = model.hidden(changed[None])
            torch.testing.assert_close(altered[:, :i], full[:, :i])
            assert not torch.equal(altered[:, i], full[:, i])
            torch.testing.assert_close(
                model.contextualize(changed[None])[:, i + 1],
                model.contextualize(rows[None])[:, i + 1],
            )


def test_conditional_fields(example):
    c, x = example
    (raw,) = c.windows(x)
    target = torch.tensor(raw[None], dtype=torch.long)
    model = ScoreModel(
        len(c.meters) - 1, 128, 32, 1, outline=isinstance(c, ol.OutlineCodec)
    ).eval()
    h = torch.randn(1, len(raw), 32)
    baseline = list(model.logits(h, target))
    for j in range(1, 5):
        changed = target.clone()
        changed[:, :, j] = torch.where(changed[:, :, j] > 1, 1, changed[:, :, j])
        altered = list(model.logits(h, changed))
        for idx in range(j + 1):
            torch.testing.assert_close(baseline[idx], altered[idx])


@pytest.mark.parametrize("rotary", ["token", "clock", "pitch"])
@pytest.mark.parametrize("memory", [False, True])
def test_prime_matches_the_full_stream(example, rotary, memory):
    codec, x = example
    (raw,) = codec.windows(x)
    model = ScoreModel(
        len(codec.meters) - 1,
        128,
        64,
        2,
        memory,
        memory,
        outline=isinstance(codec, ol.OutlineCodec),
        rotary=rotary,
    ).eval()
    full = model.hidden(torch.tensor(raw[None], dtype=torch.long))[0]
    starts = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    for stop in starts[[0, 3, 5]]:
        sampler = ScoreSampler(model, codec, 13).prime(raw[: stop + 1])
        assert sampler.cache[0].get_seq_length() == stop
        assert np.array_equal(sampler.state.rows, raw[: stop + 1])
        cache = sampler.cache
        for i in range(stop, len(raw)):
            step, cache = model.step(raw[i].tolist(), cache)
            torch.testing.assert_close(step, full[i], rtol=3e-5, atol=3e-5)
    prefix = raw[: starts[-1] + 1]
    broken = prefix.copy()
    broken[-1, sc.LEFT] = 15
    with pytest.raises(ValueError, match="inconsistent state"):
        ScoreSampler(model, codec, 13).prime(broken)
    a = ScoreSampler(model, codec, 13, trace=True).prime(prefix)
    b = ScoreSampler(model, codec, 13, reserve=False).prime(prefix)
    assert torch.equal(a.rng.get_state(), torch.Generator().manual_seed(13).get_state())
    with pytest.raises(ValueError):
        a.prime(prefix)
    np.testing.assert_array_equal(a.generate(), b.generate())
    assert a.trace[0][0] == len(prefix)


def test_last_bar_keeps_boundary_probability():
    from experiments.ending_branch import merge_end

    logits = torch.randn(4, 10)
    for temp in (0.7, 0.95, 1.2):
        merged = merge_end(logits, temp)
        p = (logits / temp).softmax(-1)
        p[:, sc.EOS] += p[:, sc.BAR]
        p[:, sc.BAR] = 0
        torch.testing.assert_close((merged / temp).softmax(-1), p)


@pytest.mark.parametrize("merge", [False, True])
def test_ending_shadow_uses_only_the_current_branch(example, merge):
    from experiments.ending_branch import MODES, branch

    codec, x = example
    (raw,) = codec.windows(x)
    prefix = raw[: np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[-2] + 1]
    model = ScoreModel(
        len(codec.meters) - 1, 128, 64, 2, outline=isinstance(codec, ol.OutlineCodec)
    ).eval()
    # Equal embeddings make the intervention a no-op, even across a
    # reference, multiple programs, or a new bar.
    with torch.no_grad():
        table = model.backbone.embed_tokens.weight
        last = model.left + sc.FINAL_BARS + 1
        table[model.left + 1 : last] = table[last]
    expected = (
        branch(model, codec, prefix, Policy(), 45, "clock", merge=True)[0]
        if merge
        else ScoreSampler(model, codec, 45).prime(prefix).generate()
    )
    for mode in MODES:
        result, _ = branch(model, codec, prefix, Policy(), 45, mode, merge=merge)
        np.testing.assert_array_equal(result, expected)
        assert not model.backbone.embed_tokens._forward_pre_hooks
        assert not model.backbone.layers[0].mlp._forward_hooks
        assert not model.event_head._forward_hooks


def test_score_bias_only_shifts_eligible_lags():
    policy = Policy(copy_bias=-0.25, distant_bias=1.5)
    lags = torch.tensor([0, 1, 7, 8, 128])
    expected = torch.tensor([0, -0.25, -0.25, 1.25, 1.25])
    torch.testing.assert_close(policy.adjust_references(torch.zeros(5), lags), expected)
    with pytest.raises(ValueError):
        Policy(distant_bias=float("inf"))


def test_generation_and_budgets(example):
    c, _ = example
    model = ScoreModel(
        len(c.meters) - 1, 128, 32, 1, outline=isinstance(c, ol.OutlineCodec)
    ).eval()
    for seed in range(3):
        policy = Policy(length=5)
        sampler = ScoreSampler(model, c, seed, policy, trace=True)
        a = sampler.generate()
        b = ScoreSampler(model, c, seed, policy, reserve=False).generate()
        np.testing.assert_array_equal(a, b)
        assert a[1, 1] == 5 and len(a) <= 128 and sampler.trace
        decoded = c.decode(a, partial=True)
        assert int((decoded[:, 0] == c.note).sum()) == int(a[:, sc.COUNT].sum())
        assert 1 <= (decoded[:, 0] == c.bar).sum() <= 5
    with pytest.raises(ValueError):
        Policy(length=0)


def test_long_silence(example):
    c, x = example
    silence = np.tile(x[:2], (sc.MAX_BARS + 1, 1))
    blocks = list(c.windows(silence))
    assert [int(w[1, 1]) for w in blocks] == [sc.MAX_BARS, 1]
    np.testing.assert_array_equal(
        np.concatenate([c.decode(w) for w in blocks]), silence
    )


def test_outline_features_and_transposition():
    meters = np.array([4, 4, 4, 4, 4, 3])
    idx = np.repeat([0, 1, 3, 4, 5], [3, 2, 3, 3, 3])
    rows = np.array([4, 7, 9, 7, 9, 4, 7, 9, 4, 7, 9, 4, 7, 9])
    assert ol.similar_bars(idx, rows, meters).tolist() == [0, 1, 0, 3, 1, 0]
    pitch = np.array([48, 52, 55, 45, 48, 52, 50, 57])
    bars = np.repeat([0, 1, 2], [3, 3, 2])
    mask = ol.harmony(bars, pitch, np.ones(8), 4)
    assert mask.tolist() == [
        2 + 12 * ol.MAJOR,
        2 + 9 + 12 * ol.MINOR,
        2 + 2,
        ol.NO_TONE,
    ]
    for delta in range(-12, 13):
        codes = ol.harmony(bars, pitch + delta, np.ones(8), 4)
        np.testing.assert_array_equal(codes[:3], ol.transpose(mask[:3], delta))
        assert codes[3] == ol.NO_TONE


def test_memory_probes_read_only_prior_parts(example):
    from experiments.score_probe import alternatives, measure

    c, x = example
    (raw,) = c.windows(x)
    rows = torch.tensor(raw, dtype=torch.long)
    altered, legal = alternatives(rows, c, True)
    swaps = torch.where(altered[:, sc.LINK] != rows[:, sc.LINK])[0]
    assert len(swaps) > 0 and legal.shape[1] == sc.MAX_LAG + 1
    assert torch.equal(rows[:, :5], altered[:, :5])
    for j in swaps:
        origin = altered[j, sc.LINK]
        assert 0 < origin < j
        assert rows[origin, sc.A] == rows[j, sc.A] and rows[origin, sc.B] == sc.NEW
    model = ScoreModel(
        len(c.meters) - 1, 128, 32, 1, outline=isinstance(c, ol.OutlineCodec)
    ).eval()
    trial = measure(model, c, raw)
    assert 0 < trial["calibration"]["legal_mass"] <= 1
    assert trial["calibration"]["observed_reference"] > 0
    expected, count = model(rows[None])
    assert trial["modes"]["clean"]["bpn"] == pytest.approx(
        float(expected.detach()) / float(count) / np.log(2), rel=1e-5
    )
    assert ("wrong_outline" in trial["modes"]) == bool(model.outline)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_return_cost_and_guide_alignment_track_canonical_sources(example):
    from experiments.score_probe import alternatives

    c, x = example
    has_guide = isinstance(c, ol.OutlineCodec)
    onset = x[: np.flatnonzero(x[:, 0] == c.bar)[1]]
    segment = np.vstack([onset, np.tile(onset[:2], (7, 1))])
    (raw,) = c.windows(np.vstack([segment, segment, onset]))
    if has_guide:
        # Point at the first bar, while only its latest reuse (bar 9) is legal.
        last = np.flatnonzero(raw[:, sc.KIND] == ol.OUTLINE)[-1]
        raw[last, sc.A] = sc.NEW + 16
    model = ScoreModel(len(c.meters) - 1, 128, 32, 1, outline=has_guide).eval()
    stop = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[-1]
    state = ScoreSampler(model, c, 13).prime(raw[: stop + 1]).state
    pg = c.program[c.vocab["Program_0"]]
    choices = state.options_b(sc.TRACK, pg)
    assert choices == [sc.NEW, sc.NEW + 8]
    features = state.reference_features(pg, choices)
    assert features.tolist() == [[0, 0], [1, int(has_guide)]]
    np.testing.assert_array_equal(
        features, state.reference_features(pg, choices, min_lag=16)
    )
    assert state.reference_features(pg, choices, min_lag=17).tolist() == [
        [0, 0],
        [1, 0],
    ]
    descriptors = []
    _, legal = alternatives(
        torch.tensor(raw).long(), c, True, history_features=descriptors
    )
    np.testing.assert_array_equal(descriptors[-1][legal[-1].numpy()], features)
    policy = Policy(distant_bias=1.5, revisit_cost=1.5, alignment_bias=2)
    logits = policy.adjust_references(
        torch.zeros(2), torch.tensor([0, 8]), torch.tensor(features)
    )
    assert logits.tolist() == [0, 2 * int(has_guide)]
    # Local repetitions incur no cost and a long history caps at 3 returns.
    changed = policy.adjust_references(
        torch.zeros(2), torch.tensor([1, 16]), torch.tensor([[2, 0], [5, 0]])
    )
    assert changed.tolist() == [0, -3]


@pytest.mark.parametrize("rotary", ["token", "pitch"])
def test_score_decisions_replay_matches_live_logits(example, rotary):
    from experiments.score_playback import measure

    c, x = example
    (raw,) = c.windows(x)
    model = ScoreModel(
        len(c.meters) - 1,
        128,
        32,
        1,
        outline=isinstance(c, ol.OutlineCodec),
        rotary=rotary,
    ).eval()
    policy = Policy(
        temperature=1.1, copy_bias=0.3, alignment_bias=0.8 if model.outline else 0
    )
    state = ScoreState(c)
    trace = []
    hidden = []
    cache = None
    with torch.inference_mode():
        for i, row in enumerate(raw[1:].tolist(), 1):
            h, cache = model.step(state.rows[-1], cache)
            hidden.append(h.numpy())
            k, a, b = row[:3]
            if k == sc.TRACK:
                options = state.options_b(k, a)
                u, _ = model.attribute_step(model.project(h), 0, torch.tensor(k))
                _, logits = model.attribute_step(u, 1, torch.tensor(a + model.pg))
                lags = torch.tensor(options) - sc.NEW
                features = torch.tensor(state.reference_features(a, options))
                logits = policy.adjust_references(logits[lags], lags, features)
                p = (logits / policy.temperature).softmax(-1)
                trace.append([i, sc.B, b, 0, p[options.index(b)].item(), 0])
            state.push(*row[:5])
    out = measure(model, c, raw, policy, hidden=np.array(hidden), trace=np.array(trace))
    assert out["diagnostics"]["min_cosine"] > 0.99999
    assert out["diagnostics"]["max_probability_error"] < 1e-5
    assert sum(r["notes"] for r in out["decisions"]) == 19
    assert any(r["root"] == 1 for r in out["decisions"])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
