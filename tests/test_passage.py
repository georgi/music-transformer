import numpy as np
import pytest
import torch

from experiments.heldout import field_nll
from experiments.passage_audit import describe
from experiments.passage_query import closed_prefix, predict, priors, questions, scores
from experiments.rollout import bounds, branch, passage_prompt
from experiments.rollout import score as score_rollout
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import verify
from experiments.score_probe import alternatives
from src import score_binding as sb
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


def music(sequence="abcdwxyzabcdjkmn", drums=False):
    codec = sb.PassageCodec(tokenizer().vocab)
    state = ScoreState(sc.ScoreCodec(codec.vocab))
    state.push(sc.PLAN, len(sequence))
    state.push(sc.DECLARE, sc.DRUM if drums else 2)
    for symbol in sequence:
        state.push(sc.BAR, 1)
        if symbol != "-":
            state.push(sc.TRACK, sc.DRUM if drums else 2, sc.NEW)
            state.push(sc.NOTE, 1, 1 + ord(symbol) - ord("a"), 4, 1)
    state.push(sc.EOS)
    packed = codec.decode(np.asarray(state.rows))
    (raw,) = codec.windows(packed)
    return codec, packed, raw


def test_closed_question_removes_overlap_and_does_not_read_current_notes():
    codec, packed, raw = music("abcdefghijklmabcdefghijklm")
    bars = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    assert raw[bars[13], sc.B] == 14 and not raw[bars[16], sc.B]
    assert list(questions(raw, packed, codec)) == [(16, 0, 13)]
    prefix, meter, lags = closed_prefix(raw, 16)
    assert list(lags) == [0] + list(range(8, 17))
    assert np.all(prefix[bars[13:16], sc.B] == sc.NEW)
    assert len(prefix) == bars[16]
    fixed = raw.copy()
    fixed[bars[13:17], sc.B] = 0
    fixed[bars[16] + 1 :] = 0
    assert np.array_equal(prefix, closed_prefix(fixed, 16)[0])
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 2, passage=True).eval()
    p = predict(model, prefix, meter, lags)
    assert p.shape == lags.shape and p.sum() == pytest.approx(1)
    assert scores(p, lags, 13)["lag_probability"] == pytest.approx(p[6])
    with pytest.raises(ValueError, match="complete"):
        closed_prefix(raw, 24)


def test_lag_prior_uses_only_legal_options_and_smooths_rare_history():
    hist = {"16": [3] + [0] * 7 + [41, 3], "16.8": [0] * 9 + [20]}
    legal = np.array([0, 9])
    basic, second = priors(hist, 16, 8, legal)
    np.testing.assert_allclose(basic, [0.5, 0.5])
    np.testing.assert_allclose(second, [0.25, 0.75])
    np.testing.assert_allclose(priors(hist, 16, 11, legal)[1], basic)
    assert scores(second, legal, 9)["lag_given_return"] == 1
    assert scores(second, legal, 0)["lag_top"] is None
    with pytest.raises(ValueError, match="Illegal"):
        scores(second, legal, 8)


def test_round_trip_and_one_charge_for_a_four_bar_return():
    codec, packed, raw = music()
    verify(raw, codec)
    labels = raw[raw[:, sc.KIND] == sc.BAR, sc.B]
    assert labels.tolist() == [0] * 8 + [9, 0, 0, 0, 1, 0, 0, 0]
    (plain,) = sc.ScoreCodec(codec.vocab).windows(packed)
    bare = raw.copy()
    bare[bare[:, sc.KIND] == sc.BAR, sc.B] = 0
    np.testing.assert_array_equal(bare, plain)
    np.testing.assert_array_equal(codec.decode(raw[:, :5]), packed)
    stats, cues = describe(raw)
    assert stats["followed"] == stats["active"] == 4 and cues == [(9, 8)]
    with pytest.raises(ValueError):
        verify(plain, codec)
    with pytest.raises(ValueError):
        verify(raw, sc.ScoreCodec(codec.vocab))


@torch.inference_mode()
def test_continuations_cannot_see_passage_labels_for_the_future():
    torch.manual_seed(5807)
    codec, _, raw = music("abcdwxyzabcdjkmnqrst")
    _, _, alt = music("abcdwxyzabttjkmnqrst")
    at, stop = next(bounds(raw, 11, 6))
    k = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    assert raw[k[8], sc.B] == 9
    assert alt[k[8], sc.B] == 1
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 2, passage=True).eval()
    policy = Policy()
    for mode in ("choices", "free"):
        first = branch(model, codec, raw, at, stop, mode, 111, policy)
        # Both recordings through bar ten sound identical. A cue at
        # bar nine or ten is allowed to see bars eleven and twelve in labels.
        changed = raw.copy()
        changed[k[8:11], sc.B] = alt[k[8:11], sc.B]
        second = branch(model, codec, changed, at, stop, mode, 111, policy)
        np.testing.assert_array_equal(first, second)
        assert first[k[8:10], sc.B].tolist() == [1, 1]
        assert score_rollout(model, codec, first, policy, 11, 6)["complete"]
    forced = branch(model, codec, raw, at, stop, "notes", 111, policy)
    np.testing.assert_array_equal(forced[:at], raw[:at])
    prompt = passage_prompt(
        model, ScoreSampler(model, codec, 45, policy), raw[: k[12] + 1]
    )
    assert prompt[k[8:12], sc.B].tolist() == [9, 0, 0, 0]
    assert prompt[k[12], sc.B] >= 1
    frozen = ScoreSampler(model, codec, 111, Policy(passage_bias=1e3))
    assert passage_prompt(model, frozen, raw[:at])[-1, sc.B] >= 9


def test_generated_cue_does_not_offer_part_if_meter_changes_mid_passage():
    codec, _, _ = music()
    state = ScoreState(codec)
    state.push(sc.PLAN, 12)
    state.push(sc.DECLARE, 2)
    for k in range(1, 13):
        state.push(sc.BAR, 2 if k == 10 else 1, 9 if k == 9 else 0)
        if k <= 8 or k == 10:
            state.push(sc.TRACK, 2, sc.NEW)
            state.push(sc.NOTE, 1, k, 4, 1)
        else:
            state.push(sc.TRACK, 2, 9)
    state.push(sc.EOS)
    raw = np.asarray(state.rows)
    verify(raw, codec)
    stats, cues = describe(raw)
    assert cues == [(9, 8)] and stats["under_cue"] == 4
    assert stats["offered"] == stats["followed"] == 3


def test_nearby_vamp_beats_an_older_identical_part_and_no_drum_cues():
    for text, drums in [
        ("abcd" * 5, False),
        ("abcdwxyzabcd", True),
        ("----" * 4, False),
    ]:
        _, _, raw = music(text, drums)
        assert not (raw[raw[:, sc.KIND] == sc.BAR, sc.B] > sc.NEW).any()
    # A close but edited final bar still qualifies.
    _, _, raw = music("abcdwxyzabce")
    assert describe(raw)[0]["followed"] == 3


def test_meter_and_past_only_bounds():
    state = sb.Passage()
    for i in range(10):
        assert (sb.MIN_LAG + 1 in state.options(14, 1)) == (i >= 8)
        assert sb.MIN_LAG + 1 not in state.options(14, 2)
        state.start_bar(1, sc.NEW if i >= 8 else 0)
    assert state.options(13, 1) == (0,)
    state.start_bar(1, 9)
    for _ in range(3):
        assert state.options(21, 1) == (0,)
        state.start_bar(1, 0)
        assert state.lag == 8
    assert 9 in state.options(21, 1)
    state.start_bar(1, sc.NEW)
    assert state.lag == 0
    while len(state.meters) < 144:
        state.start_bar(1, sc.NEW)
    assert max(state.options(200, 1)) == sc.NEW + sc.MAX_LAG


def test_alias_lookup_parallel_and_incremental_across_padded_pieces():
    codec, _, raw = music("abcdwxazabcdjkmn")
    _, _, short = music("pqrs")
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(a).long() for a in (raw, short)], batch_first=True
    )
    target = x[:, 1:]
    starts, lag = sb.destinations(target, passage=True)
    # Bar 9 is aligned to bar 1, whose exact sound is also available
    # in bar 7. A legal reference must name the most recent occurrence.
    assert lag.tolist() == [0] * 8 + [2, 8, 8, 8] + [0] * 8
    assert describe(raw)[0]["alias"] == 1
    rows = target.flatten(0, 1)
    assert rows[starts, sc.KIND].eq(sc.TRACK).all()
    for part in (x[0], x[1, : len(short)]):
        history = []
        alternatives(part, codec, True, history_features=history)
        for i, item in enumerate(history):
            assert item[:, 1].sum() == int(8 <= i < 12)
            if 8 <= i < 12:
                assert item[lag[i], 1] == 1
    # A new cue in a later bar cannot affect the earlier query.
    late = target.clone()
    later = (late[0, :, sc.KIND] == sc.BAR) & (late[0, :, sc.MEASURE] == 13)
    late[0, later, sc.B] = 9
    assert sb.destinations(late, passage=True)[1][:12].tolist() == lag[:12].tolist()


def test_future_notes_not_visible_when_selecting_cue_and_costs_add_up():
    codec, _, raw = music()
    torch.manual_seed(704)
    model = ScoreModel(len(codec.meters) - 1, 160, 64, 2, passage=True)
    changed = raw.copy()
    i = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[8]
    changed[i, sc.B] = sc.NEW
    batch = torch.from_numpy(np.stack((raw, changed))).long()
    h = model.hidden(batch[:, :-1])
    assert not torch.equal(h[0, i], h[1, i])
    b = list(model.logits(h, batch[:, 1:]))[sc.B]
    torch.testing.assert_close(b[0, i - 1], b[1, i - 1])
    nll, notes = model(batch)
    fields, n, _, roles, (labels, events) = field_nll(
        model, batch, True, by_event=True, by_role=True
    )
    assert n.sum() == notes and "passage" in labels
    assert events[0, labels.index("passage"), 1] == 2
    torch.testing.assert_close(fields.sum(), roles.sum())
    torch.testing.assert_close(fields.sum() * np.log(2), nll)
    nll.backward()
    assert model.binding.score[-1].weight.grad.abs().sum() > 0
    assert model.backbone.embed_tokens.weight.grad[model.ref + 9].abs().sum() > 0


@torch.inference_mode()
def test_batched_sampling_and_incremental_replay():
    torch.manual_seed(200)
    codec, _, raw = music()
    model = ScoreModel(len(codec.meters) - 1, 256, 64, 1, passage=True).eval()
    policy = Policy(length=16, alignment_bias=2.0, alignment_min_lag=8)
    results = BatchedDecoder(model, codec).generate([13, 15], policy, 256, capture=256)
    for seed, (score, _, hidden) in zip([13, 15], results, strict=True):
        verify(score, codec)
        sampler = ScoreSampler(model, codec, seed, policy)
        np.testing.assert_array_equal(sampler.generate(256), score)
        torch.testing.assert_close(
            torch.stack(hidden),
            model.hidden(torch.from_numpy(score[None, :-1]).long())[0],
            atol=2e-5,
            rtol=2e-5,
        )
    sampler = ScoreSampler(model, codec, 61, policy)
    i = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[8]
    sampler.prime(raw[: i + 1])
    assert sampler.state.passage.lag == 8 and sampler.state.passage.left == 3
    with pytest.raises(ValueError, match="Passage"):
        ScoreSampler(model, sc.ScoreCodec(codec.vocab), 60, policy)


def test_cue_bonus_changes_only_the_probability_of_starting():
    codec, _, _ = music()
    model = ScoreModel(len(codec.meters) - 1, 128, 32, 1, passage=True).eval()
    with pytest.raises(ValueError):
        Policy(passage_bias=float("nan"))
    for bonus in (0, 1.5):
        test = ScoreSampler(
            model, codec, 45, Policy(temperature=1, passage_bias=bonus), trace=True
        )
        logits = torch.zeros(sc.MAX_LAG + 1)
        for kind in (sc.BAR, sc.TRACK):
            choice = test.draw(logits, [1, 9, 10], kind=kind, field=sc.B)
            expected = np.exp(bonus if kind == sc.BAR else 0)
            assert test.trace[-1][4] == pytest.approx(
                (1 if choice == 1 else expected) / (1 + 2 * expected)
            )
    with pytest.raises(ValueError, match="passage bonus"):
        ScoreSampler(
            ScoreModel(len(codec.meters) - 1, 128, 32, 1).eval(),
            sc.ScoreCodec(codec.vocab),
            45,
            Policy(passage_bias=1),
        )
