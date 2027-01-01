import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.beat_density import beats, thresholds
from experiments.chord_branch import branch, describe, select, summarize
from experiments.chord_branch_audio import clips
from experiments.chord_tail import beat_condition, condition, cutoffs
from src import score_codec as sc
from src import score_onsets as so
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler


@pytest.mark.parametrize("extra", [0, 1, 2, 20])
@pytest.mark.parametrize("last", [True, False])
def test_joint_limit_preserves_every_other_ratio(last, extra):
    event = torch.tensor([6.0, -0.5, 0.1], dtype=torch.float64)
    position = torch.tensor([4.3] if last else [4.3, 0.9, 0.1, -8], dtype=torch.float64)

    def joint():
        event_p = event.softmax(0)
        return torch.cat([event_p[0] * position.softmax(0), event_p[1:]])

    original = joint()
    event_bias, onset_bias = so.tail_shift(
        event[0],
        event[1:].logsumexp(0),
        position[0],
        position[1:].logsumexp(0),
        torch.tensor(float(extra), dtype=torch.float64),
    )
    event[0] += event_bias
    position[0] += onset_bias
    adjusted = joint()
    assert float(adjusted[0]) == pytest.approx(
        0.25 ** (extra + 1), rel=1e-12, abs=1e-20
    )
    torch.testing.assert_close(
        original[1:] / original[1:].sum(), adjusted[1:] / adjusted[1:].sum()
    )
    assert float(adjusted.sum()) == pytest.approx(1)


def test_lower_scores_unchanged_and_saturated_one_finite():
    z = torch.tensor(0.0)
    assert so.tail_shift(z - 10, z, z, z, z) == (0, 0)
    event_bias, onset_bias = so.tail_shift(z + 100, z, z + 100, z, z)
    assert math.isfinite(event_bias) and math.isfinite(onset_bias)
    assert event_bias < 0 and onset_bias < 0


def test_offline_cost_matches_both_choices_and_reweights_exits():
    event = torch.zeros(2, sc.MORE + 1, dtype=torch.float64)
    event[:, sc.NOTE] = math.log(9)
    legal = torch.zeros_like(event, dtype=torch.bool)
    legal[:, [sc.NOTE, sc.BAR]] = True
    position = torch.tensor([[math.log(3), 0.0]] * 2, dtype=torch.float64)
    report = condition(
        event,
        position,
        legal,
        torch.ones_like(position, dtype=torch.bool),
        torch.tensor([1, 1]),
        torch.zeros(2, dtype=torch.float64),
        torch.tensor([1, 0]),
    )
    p = 0.9 * 0.75
    assert report["adjusted"] == 2
    assert report["initial"] == pytest.approx(2 * p)
    assert report["limited"] == pytest.approx(0.5)
    assert report["added_bits"] == pytest.approx(math.log2(p * (1 - p) / (0.25 * 0.75)))


def test_percentile_boundary_is_inclusive():
    pg = {str(i): {"histogram": [0, 900, 99, 1]} for i in range(128)}
    pg["0"]["histogram"] = [0, 900, 98, 2]
    assert cutoffs({"programs": pg}) == (3, *([2] * 127))


def player(pg=72, **kwargs):
    torch.manual_seed(97)
    codec = sc.ScoreCodec(tokenizer().vocab)
    model = ScoreModel(len(codec.meters) - 1, 100, 64, 1, **kwargs).eval()
    sampler = ScoreSampler(
        model, codec, 783, Policy(chord_tail="lakh", note_temperature=0.73), trace=True
    )
    s = sampler.state
    s.push(sc.PLAN, 2)
    s.push(sc.DECLARE, pg)
    s.push(sc.BAR, 1)
    s.push(sc.TRACK, pg, sc.NEW)
    return sampler


def test_branch_selection_ignores_the_future_and_drums():
    sampler = player()
    s = sampler.state
    cap = so.LAKH_Q999[70]
    for pitch in range(1, cap):
        s.push(sc.NOTE, 1, pitch, 1, 1)
    last = s.codec.limits[s.meter]
    assert last > 1
    for pitch in range(1, cap + 1):
        s.push(sc.NOTE, last, pitch, 1, 1)
    stop = len(s.rows)
    prefix = np.asarray(s.rows)
    assert select(prefix[:-1]) is None
    assert select(prefix) == stop and select(prefix, True) is None
    for pitch in range(cap + 1, 14):
        s.push(sc.NOTE, last, pitch, 1, 1)
    raw = np.asarray(s.rows)
    assert select(raw) == select(raw, True) == stop
    trial = branch(sampler.model, s.codec, raw, stop, [99, 102], 2)
    assert branch(sampler.model, s.codec, prefix, stop, [99, 102], 2) == trial
    stats = summarize({"one": trial})["measures"]
    assert stats["later_notes"]["plain"] == stats["later_notes"]["tail"] == 0
    raw[:, sc.PROGRAM] = sc.DRUM
    assert select(raw) is None


def test_followup_chord_can_trigger_a_second_burst():
    notes = [[sc.NOTE, tick] for tick in [3] * 2 + [4] * 13 + [6]]
    assert describe(notes, 3, 5) == {
        "width": 7,
        "burst": 1,
        "later_notes": 14,
        "later_attacks": 2,
        "notes": 21,
    }


def test_paired_audio_preserves_unedited_program_and_removes_only_suffix():
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreSampler(
        ScoreModel(len(codec.meters) - 1, 128, 32, 1).eval(), codec, 891, Policy()
    ).state
    state.push(sc.PLAN, 2)
    state.push(sc.DECLARE, 2)
    state.push(sc.DECLARE, 4)
    state.push(sc.BAR, 1)
    state.push(sc.TRACK, 4, sc.NEW)
    state.push(sc.NOTE, 1, 39, 4, 1)
    state.push(sc.BAR, 1)
    state.push(sc.TRACK, 2, sc.NEW)
    for pitch in range(1, 14):
        state.push(sc.NOTE, 1, pitch, 4, 1)
    state.push(sc.TRACK, 4, sc.NEW + 1)
    state.push(sc.EOS)
    raw = np.array(state.rows)
    case = {
        "stop": select(raw, True),
        "tick": 0,
        "bar": 2,
        "program": 0,
        "arms": {
            "plain": {"takes": [[[1, j, 4, 1] for j in range(11, 14)]]},
            "tail": {"takes": [[]]},
        },
    }
    pairs = clips(raw, codec, case, 0)
    assert len(pairs["plain"]) == len(pairs["tail"]) + 3
    tracks = [r[r[:, 2] == codec.programs[4]] for r in pairs.values()]
    np.testing.assert_array_equal(*tracks)
    assert len(tracks[0]) == 2


def test_real_draw_at_last_slot_shifts_event_and_reports_original_legal_mass():
    sampler = player()
    s = sampler.state
    last = s.codec.limits[s.meter]
    for pitch in range(1, so.LAKH_Q999[70] + 1):
        assert so.excess_width(s.rows) < 0
        s.push(sc.NOTE, last, pitch, 1, 1)
    assert so.excess_width(s.rows) == 0
    logits = torch.zeros(sampler.model.event_head.out_features)
    logits[sc.NOTE] = 15
    sampler.model.event_head.forward = lambda _: logits
    sampler.choose(torch.zeros(64))
    _, field, token, mass, probability, _ = sampler.trace[0]
    assert field == 0 and mass > 0.999
    assert token in (sc.NOTE, sc.BAR)
    assert probability == pytest.approx(0.25 if token == sc.NOTE else 0.75, abs=1e-5)


def test_joint_sampling_at_nonfinal_tick_uses_the_note_temperature():
    sampler = player()
    s = sampler.state
    end = int(s.codec.limits[s.meter])
    for pitch in range(1, so.LAKH_Q999[70] + 2):
        s.push(sc.NOTE, 1, pitch, 1, 1)
    assert so.excess_width(s.rows) == 1
    event = torch.zeros(sampler.model.event_head.out_features)
    event[sc.NOTE] = 6
    state = torch.ones(64)
    with torch.inference_mode():
        net = sampler.model
        _, positions = net.attribute_step(net.project(state), 0, torch.tensor(sc.NOTE))
        p = positions[:end] / sampler.policy.note_temperature
        e = event[[sc.NOTE, sc.BAR]] / sampler.policy.temperature
        old = float(e.softmax(0)[0] * p.softmax(0)[0])
        a, b = sampler.chord_adjustment(state, event, s.kinds())
        e[0] += a
        p[0] += b
    assert float(e.softmax(0)[0] * p.softmax(0)[0]) == pytest.approx(
        min(old, 0.25**2), abs=1e-6
    )
    s.push(sc.NOTE, 2, 5, 1, 1)
    assert sampler.chord_adjustment(state, event, s.kinds()) is None


def test_drums_untouched_and_commitments_declined():
    sampler = player(sc.DRUM)
    for pitch in range(1, 12):
        sampler.state.push(sc.NOTE, 1, pitch, 1, 1)
    assert so.excess_width(np.asarray(sampler.state.rows)) < 0
    with pytest.raises(ValueError, match="ordinary position"):
        player(onsets=True)
    with pytest.raises(ValueError, match="distribution"):
        Policy(chord_tail="unknown")


def test_beats_count_pitches_per_program_across_attacks_and_reset_each_bar():
    grouped = tuple(
        np.asarray(x)
        for x in [
            [1, 1, 1, 1, 2],
            [0, 0, 3, 4, 0],
            [1, 2, 1, 1, 1],
            [0] * 5,
            [3, 2, 4, 2, 6],
        ]
    )
    assert [v.tolist() for v in beats(grouped)] == [
        [1, 1, 1, 2],
        [0, 0, 1, 0],
        [1, 2, 1, 1],
        [7, 2, 2, 6],
        [4, 2, 2, 6],
    ]
    assert thresholds(np.array([[0, 999, 1], [0, 998, 2]])).tolist() == [1, 2]


@pytest.mark.parametrize("at_limit", [False, True])
def test_combined_adjustments_and_offline_increment_agree(at_limit):
    s = player(59)
    state = s.state
    for pos in (1, 2):
        for pitch in range(1, 7):
            state.push(
                sc.NOTE, pos, sc.PITCHES if at_limit and pitch == 6 else pitch, 2, 1
            )
    assert so.excess_beat(state.rows) == so.excess_width(state.rows) == 0
    event = torch.zeros(s.model.event_head.out_features)
    event[sc.NOTE] = 9
    h = torch.ones(64)
    kinds = state.kinds()
    options = list(state.options_a(sc.NOTE))
    with torch.inference_mode():
        _, scores = s.model.attribute_step(s.model.project(h), 0, torch.tensor(sc.NOTE))
        p = scores[: sc.POSITIONS].double() / s.policy.note_temperature
        e = event.double() / s.policy.temperature
        chord = s.chord_adjustment(h, event, kinds)
        s.policy = replace(s.policy, chord_tail="lakh-beat")
        a, b = s.chord_adjustment(h, event, kinds)

        def joint(es, ps):
            events = e.clone()
            events[sc.NOTE] += es
            return events[kinds].softmax(0)[kinds.index(sc.NOTE)] * (
                p[np.array(options) - 1] + ps
            ).softmax(0)

        old = torch.zeros_like(b)
        if chord is not None:
            old[0] = chord[1]
        initial = joint(0 if chord is None else chord[0], old)
        adjusted = joint(a, b)
        within = torch.tensor(options) <= 4
        assert float(adjusted[within].sum()) == pytest.approx(
            min(float(initial[within].sum()), 0.5), abs=1e-6
        )
        if not at_limit:
            assert adjusted[0] <= 0.25 + 1e-6
        allow = torch.zeros_like(e, dtype=torch.bool)
        allow[kinds] = True
        valid = torch.zeros_like(p, dtype=torch.bool)
        valid[np.array(options) - 1] = True
        result = beat_condition(
            e[None],
            p[None],
            allow[None],
            valid[None],
            torch.tensor([2]),
            torch.zeros(1),
            torch.zeros(1),
            torch.ones(1),
        )
        assert result["limited"] == pytest.approx(
            float(adjusted[within].sum()), abs=1e-6
        )
        assert result["added_bits"] == pytest.approx(
            float((initial[0] / adjusted[0]).log2()), abs=1e-5
        )
        s.draw(scores, options, kind=sc.NOTE, field=sc.A, shift=b)
        idx = options.index(s.trace[-1][2])
        assert s.trace[-1][4] == pytest.approx(
            float(adjusted[idx] / adjusted.sum()), abs=1e-6
        )
    if max(options) > 4:
        state.push(sc.NOTE, 5, 1, 1, 1)
        assert so.excess_beat(state.rows) == 1 - so.LAKH_BEAT_Q999[57]
