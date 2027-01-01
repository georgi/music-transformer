"""Integration and exact interventions on the gated MLP channels."""

import numpy as np
import pytest
import torch

from experiments.guide_channels import Query, screen
from experiments.guide_intervention import candidates
from experiments.guide_trace import measure
from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def example():
    codec = ol.OutlineCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 17)
    state.push(sc.DECLARE, 2)
    for i in range(17):
        state.push(ol.OUTLINE, sc.NEW + (16 if i == 16 else 0), 2, 1, 1)
    for i in range(17):
        state.push(sc.BAR, 1)
        state.push(sc.TRACK, 2, sc.NEW)
        state.push(sc.NOTE, 1, 35 + i, 3, 2)
    raw = np.array(state.rows, dtype=np.int16)
    return raw, next(candidates(raw))


@pytest.mark.parametrize("layer", [1, 3])
@pytest.mark.parametrize("extras", [True, False])
def test_channel_replay_equals_full_patch_and_reproduces_endpoints(layer, extras):
    rows, trial = example()
    model = ScoreModel(
        1,
        128,
        64,
        3,
        outline=True,
        binding=extras,
        pointer=extras,
        rotary="pitch" if extras else "token",
    ).eval()
    model.requires_grad_(False)
    result = measure(model, rows, trial)["margin"]
    q = Query(model, rows, trial, layer)
    effect, error = q.rank()
    assert error < 1e-5
    assert (effect != 0).any()
    assert torch.isfinite(effect).all()
    groups = screen(effect, q.magnitude, sizes=[8], repeats=3)
    assert groups["top-8"].sum() == 8
    assert (groups["top-8"] + groups["omit-8"] == 1).all()
    assert (groups["random-8"].sum(1) == 8).all()
    masks = torch.stack([torch.zeros_like(effect), torch.ones_like(effect)])
    original, edited, full, endpoints = q.check(masks)
    assert original == pytest.approx(result["original"], abs=1e-6)
    assert edited == pytest.approx(result["redirect"], abs=1e-6)
    assert full == pytest.approx(result[f"{layer}:mlp"], abs=1e-6)
    assert float(endpoints[0]) == pytest.approx(edited, abs=1e-6)
    assert float(endpoints[1]) == pytest.approx(full, abs=1e-6)
    assert float(effect.sum()) == pytest.approx(full - edited, abs=1e-5)
