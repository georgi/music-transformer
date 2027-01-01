"""Check the first-entrance forecast against independent sequential decoding."""

import copy

import numpy as np
import pytest
import torch

from experiments.entry import (
    choices,
    compare,
    distribution,
    entrances,
    matched,
    measure,
    structure,
    summarize,
)
from src import score_arranger as sa
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def example():
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 24)
    for pg in [1, 2, 4, 9]:
        state.push(sc.DECLARE, pg)
    for t in range(24):
        state.push(sc.BAR, 1)
        state.push(sc.TRACK, 1, sc.NEW)
        state.push(sc.NOTE, 1, 1, 2, 2)
        for pg in [2, 4]:
            lag = 16 if 16 <= t <= 19 else (8 if t == 8 and pg == 4 else 0)
            state.push(sc.TRACK, pg, sc.NEW + lag)
            if not lag:
                state.push(sc.NOTE, 1, 6 + pg + t, 3, 2)
    state.push(sc.EOS)
    return codec, np.asarray(state.rows, dtype=np.int16)


def test_source_recency_control_and_gap():
    _, raw = example()
    meters, palette, seq, roots = structure(raw)
    assert palette.tolist() == [2, 4, 9]
    assert seq[0] == seq[16]
    assert matched(seq, meters) == (0, 4, 16, 12)
    bars, q, gap = entrances(raw)
    assert bars[0] == 8 and (raw[q, sc.A] == 2).all()
    assert gap[:6].tolist() == [True, False, False, False, False, True]
    assert gap[8] and not gap[9]
    legal, named = choices(bars, meters, roots, 0)
    assert named[8, 0, 16] and named[8, 1, 8] and not legal[8, 1, 16]
    assert (named <= legal).all()
    assert legal[:, 2].sum() == len(bars)
    # All choices before the query must be unchanged by any future roots.
    roots[16:, :] = 0
    _, now = choices(bars, meters, roots, 0)
    np.testing.assert_array_equal(named[:9], now[:9])


@pytest.mark.parametrize("arranger", [False, True])
@torch.inference_mode()
def test_program_and_reference_joint_matches_sequential_prefix(arranger):
    codec, raw = example()
    info = structure(raw)
    meters, pgs, seq, roots = info
    rows = sa.headers(raw) if arranger else raw
    model = ScoreModel(1, 512, 64, 2, parts=not arranger).eval()
    bars, q, _ = entrances(rows)
    legal, _ = choices(bars, meters, roots)
    p = distribution(model, rows, q, pgs, legal)
    i = 8
    state = (sa.ArrangementState if arranger else ScoreState)(codec)
    for r in rows[1 : q[i]].tolist():
        assert state.push(*r[:5]) == r
    assert state.options_a(sc.TRACK) == pgs.tolist()
    h = model.hidden(torch.tensor(rows[None, : q[i]], dtype=torch.long))[:, -1:]
    for j, pg in enumerate(pgs):
        target = torch.zeros(1, 1, sc.COLUMNS, dtype=torch.long)
        target[0, 0, sc.KIND] = sc.TRACK
        target[0, 0, sc.A] = int(pg)
        target[0, 0, sc.PROGRAM] = int(pg)
        _, a, b, *_ = model.logits(h, target)
        allowed = np.array(state.options_b(sc.TRACK, pg)) - 1
        np.testing.assert_array_equal(np.isfinite(p[i, j]).nonzero()[0], allowed)
        ap = a[0, 0, pgs.astype(np.int64) - 1].log_softmax(0)[j]
        bp = b[0, 0, allowed].log_softmax(0)
        torch.testing.assert_close(
            torch.from_numpy(p[i, j, allowed]), ap + bp, atol=2e-5, rtol=0
        )
    # Remove the true next program and all later events.
    prefix = distribution(model, rows[: q[i]], q[i : i + 1], pgs, legal[i : i + 1])
    np.testing.assert_allclose(np.exp(p[i]), np.exp(prefix[0]), atol=1e-6)
    result = measure(model, raw, info, matched(seq, meters), arranger=arranger)
    assert result["contrast"]["y_return"] and not result["contrast"]["y_control"]
    assert result["bars"][0] == 9 and result["gap"]["n"] < result["all"]["n"]
    result["ordinary"] = True
    report = {"songs": {"1": result}, "version": 1, "device": "cpu"}
    assert summarize(report["songs"])["all"]["events"] == 16
    assert compare(report, report)["gap"]["brier"]["mean_change"] == 0
    other = copy.deepcopy(report)
    other["songs"]["1"]["contrast"]["control"] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        compare(report, other)


@pytest.mark.parametrize("arranger", [False, True])
@torch.inference_mode()
def test_drum_probe_reuses_the_legal_set_at_the_earlier_query(arranger):
    from experiments import drum_entry

    torch.manual_seed(155)
    codec, raw = example()
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 2, parts=not arranger).eval()
    original = measure(model, raw, structure(raw), None, arranger=arranger)
    result = drum_entry.measure(model, raw, original, arranger)
    assert all(result["drums"]) and not any(result["drum_lag"])
    rows, q, palette, legal, _ = drum_entry.queries(raw, arranger)
    a, b = np.split(q, 2)
    assert np.all(rows[a - 1, sc.KIND] == sc.BAR)
    assert np.all(b - a == (1 if arranger else 2))
    np.testing.assert_array_equal(*np.split(legal, 2))
    # Read a truncated prefix, with neither drums nor pitched players for bar nine.
    p = distribution(model, rows[: a[0]], a[:1], palette, legal[:1])
    assert np.exp(p)[:, :, 8:].sum() == pytest.approx(result["before"][0], abs=2e-6)
    assert drum_entry.one(result, "gap_drums")["hits"] == 1
    assert drum_entry.one(result, "gap_no_drums") is None
    original["probabilities"][0] += 0.01
    with pytest.raises(ValueError, match="Different control"):
        drum_entry.measure(model, raw, original, arranger)


def test_drum_forecast_is_unchanged_in_measures_without_percussion():
    from experiments import drum_entry

    codec, raw = example()
    s = ScoreState(codec)
    for r in raw[1:].tolist():
        if r[sc.PROGRAM] == sc.DRUM and r[sc.KIND] in (sc.TRACK, sc.NOTE):
            continue
        s.push(*r[:5])
    x = np.array(s.rows, dtype=raw.dtype)
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 2).eval()
    original = measure(model, x, structure(x), None)
    r = drum_entry.measure(model, x, original)
    assert not any(r["drums"])
    np.testing.assert_allclose(r["before"], r["after"], rtol=0, atol=2e-6)
    d = drum_entry.summarize({"1": r}, "gap_no_drums")
    assert d["after_minus_before"]["brier"]["mean_change"] == pytest.approx(0, abs=1e-6)
