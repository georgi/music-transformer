"""Distant history interventions preserve song headers and target positions."""

import numpy as np
import pytest
import torch

from experiments import classical_attention
from experiments.score_history import (
    attack_cohorts,
    compact,
    compare,
    excerpt,
    summarize,
    trajectories,
    trial,
)
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def example():
    state = ScoreState(sc.ScoreCodec(tokenizer().vocab))
    state.push(sc.PLAN, 69)
    state.push(sc.DECLARE, 2)
    state.push(sc.DECLARE, 3)
    for bar in range(1, 70):
        state.push(sc.BAR, 1)
        if bar in (1, 49, 65):
            state.push(
                sc.TRACK, 2, sc.NEW + (0 if bar == 1 else bar - 1 if bar == 49 else 16)
            )
            if bar == 1:
                state.push(sc.NOTE, 1, 31, 1, 2)
        if bar == 65:
            state.push(sc.TRACK, 3, sc.NEW + 37)
        else:
            state.push(sc.TRACK, 3, sc.NEW)
            state.push(sc.NOTE, 1, 5 + bar, 3, 2)
    state.push(sc.EOS)
    return np.array(state.rows, dtype=np.int16)


def test_stale_sources_are_zero_and_live_links_are_renumbered():
    rows = example()
    assert excerpt(rows) is None
    data, a = excerpt(rows, minimum=2)
    assert data[a, sc.MEASURE] == 65
    assert data[-1, sc.MEASURE] == 68
    bars = np.flatnonzero(data[:, sc.KIND] == sc.BAR)
    x = torch.tensor(data, dtype=torch.long)
    cropped, idx = compact(x, int(bars[0]), int(bars[48]))
    assert torch.equal(cropped[:, : sc.LINK], x[idx, : sc.LINK])
    assert torch.equal(x, torch.tensor(data))
    assert cropped[cropped[:, sc.KIND] == sc.TRACK, sc.LINK].sum() == 0
    notes = cropped[cropped[:, sc.KIND] == sc.NOTE]
    assert (cropped[notes[:, sc.LINK], sc.KIND] == sc.TRACK).all()


def test_attack_history_counts_expanded_replays_and_new_pitches():
    raw, a = excerpt(example(), minimum=2)
    idx = np.flatnonzero(raw[a:, sc.KIND] == sc.NOTE)
    assert attack_cohorts(raw, a)[idx].tolist() == [0, 0, 0]
    # Program 3 played 33 in bar 28, replayed it at 65. Pitch 34 was last
    # heard before the cut and 50 has not occurred in the recent window.
    raw[a + idx, sc.B] = [33, 34, 50]
    assert attack_cohorts(raw, a)[idx].tolist() == [2, 1, 1]


@pytest.mark.parametrize("backbone", ["llama", "qwen3"])
def test_meter_attention_matches_the_real_projected_heads(backbone):
    rows, start = excerpt(example(), minimum=2)
    model = ScoreModel(1, 512, 128, 2, backbone=backbone).eval()
    before = len(model.backbone.layers[0].self_attn.o_proj._forward_pre_hooks)
    result = classical_attention.trace(model, rows, start)
    assert len(model.backbone.layers[0].self_attn.o_proj._forward_pre_hooks) == before
    assert result["rows_sha256"] == trial(model, rows, start)["rows_sha256"]
    assert result["max_error"] < 2e-5
    data = classical_attention.summarize({"song": {**result, "group": "work"}})
    assert data["queries"] == 4
    assert len(data["by_layer"]["peak"]) == 2
    assert sum(
        data["means"][k][0] for k in ("header", "distant", "recent", "self")
    ) == pytest.approx(1.0)
    assert data["means"]["entropy_bits"][0] > 0
    matched = {"song": {**result, "group": "test"}}
    delta = classical_attention.paired_attention(matched, matched, matched)
    assert delta["distant"] == [0] * 3
    wrong = {"song": {**matched["song"], "rows_sha256": "wrong"}}
    with pytest.raises(ValueError, match="passages differ"):
        classical_attention.paired_attention(matched, matched, wrong)


@pytest.mark.parametrize("memory", [False, True])
@torch.inference_mode()
def test_full_matches_original_loss_and_attention_intervention_keeps_inputs(memory):
    rows, a = excerpt(example(), minimum=2)
    x = torch.tensor(rows, dtype=torch.long)
    model = ScoreModel(1, 512, 64, 2, form=memory, parts=memory).eval()
    full = model.contextualize(x[None, :-1])
    for name, embeddings, idx in trajectories(model, x[:-1], a):
        if not memory or name.startswith("attention"):
            torch.testing.assert_close(embeddings, full[:, idx])
        assert idx[-len(x[a:])].item() == a - 1
    clean = model.hidden(x[None, :-1])
    baseline = sum(model.losses(clean[:, a - 1 :], x[None, a:]))
    t = trial(model, rows, a)
    assert max(t["cache_error"].values()) < 2e-5
    assert {"no_direct", "no_relay"}.issubset(t["modes"])
    assert abs(t["modes"]["no_direct"]["bpn"] - t["modes"]["full"]["bpn"]) > 1e-7
    count = int(x[a:, sc.COUNT].sum())
    assert t["modes"]["full"]["bpn"] == pytest.approx(
        float(baseline) / count / np.log(2), abs=5e-6
    )
    assert t["counts"]["local"] == t["counts"]["remote"] == 1
    s = {"song": t}
    assert summarize(s)["full"]["delta"]["pitch"]["mean_change"] == 0
    assert compare(s, s)["attention_16"]["bpn"]["mean_change"] == 0
    with pytest.raises(ValueError, match="different passages"):
        compare(s, {"song": dict(t, rows_sha256="changed")})
