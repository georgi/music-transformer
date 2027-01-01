"""Attack matches with the planned source, including replayed sources."""

import numpy as np
import pytest
import torch

from experiments.echo import count, parts, summary
from experiments.score_probe import intervention
from src import outline as ol
from src import score_codec as sc
from src import score_echo as se
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def example():
    state = ScoreState(ol.OutlineCodec(tokenizer().vocab))
    state.push(sc.PLAN, 10)
    for program in (sc.DRUM, 2, 3):
        state.push(sc.DECLARE, program)
    for lag in (0, 1, 1, 1, 0, 0, 0, 0, 0, 8):
        state.push(ol.OUTLINE, sc.NEW + lag, 2, 2, 2)
    for bar in range(1, 11):
        state.push(sc.BAR, 2 if bar == 4 else 1)
        if bar == 1:
            state.push(sc.TRACK, sc.DRUM, sc.NEW)
            state.push(sc.NOTE, 1, 15, 2, 2)
        if bar > 4 and bar < 10:
            continue
        state.push(sc.TRACK, 2, sc.NEW + int(bar == 2))
        if bar == 2:
            continue
        state.push(sc.NOTE, 1, 35, 2, 2)
        if bar in (1, 3, 10):
            state.push(sc.NOTE, 3, 45, 3, 4 if bar == 3 else 3)
        if bar == 10:
            state.push(sc.NOTE, 3, 46, 1, 1)
            state.push(sc.NOTE, 5, 47, 1, 1)
            state.push(sc.TRACK, 3, sc.NEW)
            state.push(sc.NOTE, 5, 47, 1, 1)
    state.push(sc.EOS)
    return np.array(state.rows, dtype=np.int16)


@torch.inference_mode()
def test_direct_cost_preserves_each_field_and_uses_sounding_notes():
    from experiments.echo_cost import measure, summarize

    raw = example()
    codec = ol.OutlineCodec(tokenizer().vocab)
    control = ScoreModel(
        len(codec.meters) - 1, 128, 64, 2, outline=True, binding=True
    ).eval()
    model = ScoreModel(
        len(codec.meters) - 1, 128, 64, 2, outline=True, binding=True, echo=True
    ).eval()
    x = torch.tensor(raw[None], dtype=torch.long)
    initial = measure(control, model, raw)
    assert initial["total"]["removed"] == initial["total"]["echo"]
    for read in model.echo.read:
        read[-1].bias.fill_(2.25)
    row = measure(control, model, raw)
    assert row["total"]["removed"] == initial["total"]["echo"]
    assert row["rest"]["removed"] == pytest.approx(row["rest"]["echo"])
    assert row["fields"]["far_pitch"]["n"] == 2
    assert row["fields"]["near_duration"]["matched"] == 1
    assert (
        row["fields"]["far_pitch"]["p_echo"] > row["fields"]["far_pitch"]["p_removed"]
    )
    expected, notes = model(x)
    assert row["notes"] == int(notes)
    assert row["total"]["echo"] == pytest.approx(float(expected) / np.log(2), rel=1e-5)
    summary = summarize({"first": row, "second": row})
    assert summary["total"]["echo"] == pytest.approx(row["total"]["echo"] / int(notes))
    assert summary["rest"]["vs_removed"]["mean_change"] == pytest.approx(0)


def test_dynamics_timing_and_reference_aliases_are_distinct():
    rows = example()
    events = list(parts(rows))
    assert len(events) == 6
    assert events[1][1]
    assert events[-2][3] == events[0][0]
    assert events[3][3] is None  # different meter
    assert events[-1][3] is None  # different program
    c = count(rows)
    stats = summary(c)
    assert c["notes"] == 12
    assert c["references"] == 2
    assert stats["available"] == pytest.approx(0.6)
    assert stats["matched"] == pytest.approx(0.4)
    assert stats["near"] == {
        "n": 2,
        "timing": 1,
        "pitch": 1,
        "exact": 0.5,
        "part": 1,
        "next": 1,
        "first": 1,
        "velocity": 1,
        "duration": 0.5,
    }
    assert stats["far"] == {
        "n": 4,
        "timing": 0.75,
        "pitch": 0.5,
        "exact": 0.5,
        "part": 0,
        "next": 0.5,
        "first": 0.5,
        "velocity": 0.5,
        "duration": 0.5,
    }


def test_incomplete_bar_ignored_and_absent_outline_rejected():
    rows = example()
    assert summary(count(rows[:-1]))["far"]["pitch"] is None
    with pytest.raises(ValueError, match="Missing outline"):
        count(rows[rows[:, sc.KIND] != ol.OUTLINE])
    assert summary(count(rows[:2]))["available"] is None


def test_batched_hints_match_independent_incremental_lookup_and_prefixes():
    rows = torch.tensor(example(), dtype=torch.long)
    batch = rows[None].repeat(3, 1, 1)
    batch[1, :, :] = 0
    batch[2, -3:] = 0
    idx, hints = se.suggestions(batch[:, 1:])
    table = torch.zeros(len(batch) * (len(rows) - 1), 4, dtype=torch.long)
    table[idx] = hints
    full = table.view(len(batch), -1, 4)
    assert not full[1].any()
    assert torch.equal(full[0, :-3], full[2, :-3])
    state = ScoreState(ol.OutlineCodec(tokenizer().vocab))
    for j, r in enumerate(rows.tolist()[1:]):
        if r[sc.KIND] == sc.NOTE and r[sc.PROGRAM] != sc.DRUM:
            part = se.SuggestedPart(state)
            expected = [part.hint(f, r[sc.A], r[sc.B]) for f in (1, 2, 3, 4)]
            assert full[0, j].tolist() == expected
            _, partial = se.suggestions(rows[None, 1 : j + 2])
            assert partial[-1].tolist() == expected
            if r[sc.MEASURE] == 4 or r[sc.PROGRAM] == 3:
                assert expected == [0] * 4
        assert state.push(*r[:5]) == r
    assert (full[0] > 0).sum(0).tolist() == [4, 4, 4, 4]
    assert (hints > 0).sum(0).tolist() == [8, 8, 8, 8]
    assert se.suggestions(rows[None, 1:4])[1].shape == (0, 4)


def test_current_and_future_targets_cannot_change_earlier_suggestions():
    rows = torch.tensor(example(), dtype=torch.long)[None, 1:]
    idx, hints = se.suggestions(rows)
    target = int(idx[2])
    assert hints[2].tolist() == [1, 35, 2, 2]
    for field in (sc.A, sc.B, sc.VELOCITY, sc.DURATION):
        edited = rows.clone()
        edited[0, target:, field] = torch.where(
            edited[0, target:, sc.KIND] == sc.NOTE,
            edited[0, target:, field] + 1,
            edited[0, target:, field],
        )
        _, changed = se.suggestions(edited)
        assert torch.equal(hints[:2], changed[:2])
        assert torch.equal(hints[2, :field], changed[2, :field])


def test_echo_residual_learning_patch_and_head_replay():
    rows = torch.tensor(example(), dtype=torch.long)
    with pytest.raises(ValueError, match="outline"):
        ScoreModel(2, 128, 64, 2, echo=True)
    model = ScoreModel(2, 128, 64, 2, outline=True, binding=True, echo=True)
    x = rows[None, :-1]
    y = rows[None, 1:]
    h = model.hidden(x)
    original = list(model.logits(h, y))
    with intervention(model, "no_echo"):
        for a, b in zip(original, model.logits(h, y), strict=True):
            torch.testing.assert_close(a, b)
    sum(model.losses(h, y)).backward()
    for block in model.echo.read:
        assert block[-1].weight.grad.abs().sum() > 0
        with torch.no_grad():
            block[-1].weight.normal_(std=0.1)
    model.eval()
    row_index, hints = se.suggestions(y)
    actual = list(model.logits(h, y))
    for i, t in enumerate(row_index.tolist()):
        state = model.project(h[0, t])
        for k, token in enumerate(model._ids(y[0, t])[:4], start=1):
            state, logit = model.attribute_step(state, k - 1, token)
            step = model.echo.step(logit, state, k, int(hints[i, k - 1]))
            valid = original[k][0, t] > -1e3
            torch.testing.assert_close(step[valid], actual[k][0, t, valid])
            replay = model.echo.query(
                logit.repeat(2, 1), state.repeat(2, 1), rows[: t + 1], y[0, t], k
            )
            torch.testing.assert_close(step.repeat(2, 1), replay)
