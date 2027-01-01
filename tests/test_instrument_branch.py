"""The sound effect intervention changes only the tail of the declared palette."""

import numpy as np
import pytest
import torch

from experiments.instrument_branch import paired, palettes
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import verify
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler


def test_branch_replays_control_and_synchronizes_start_of_music(monkeypatch):
    torch.manual_seed(3437)
    codec = sc.ScoreCodec(tokenizer().vocab)
    model = ScoreModel(len(codec.meters) - 1, 96, 64, 2).eval()
    decoder = BatchedDecoder(model, codec)
    policy = Policy(length=5)
    original = ScoreSampler.draw
    programs = [1, 9, 121, 122, 129]

    def example(self, scores, allowed, **kwargs):
        if not self.state.bar:
            i = len(self.state.palette)
            if not kwargs.get("field", 0) and sc.DECLARE in allowed:
                # Use the normal random stream even for the known declaration.
                original(self, scores, allowed, **kwargs)
                return sc.DECLARE
            if kwargs.get("kind") == sc.DECLARE and kwargs["field"] == sc.A:
                assert programs[i] in allowed
                original(self, scores, allowed, **kwargs)
                return programs[i]
        return original(self, scores, allowed, **kwargs)

    monkeypatch.setattr(ScoreSampler, "draw", example)
    src = decoder.generate([7, 7], policy, 80, trace=False)[0][0]
    intro, prefix = palettes(src)
    assert intro[2:, sc.A].tolist() == programs
    edited, sampler, _ = paired(decoder, 7, policy, 80, src, 2)
    assert np.array_equal(edited[: len(prefix)], prefix)
    assert sampler.state.palette == programs[:3]
    verify(edited, codec)
    with pytest.raises(ValueError, match="Baseline"):
        changed = src.copy()
        changed[-1, sc.A] += 1
        paired(decoder, 7, policy, 80, changed, 2)


def test_require_a_pitched_alternative_to_effects():
    raw = np.zeros((5, sc.COLUMNS), dtype=np.int16)
    raw[:, 0] = [sc.BOS, sc.PLAN, sc.DECLARE, sc.DECLARE, sc.BAR]
    for pair in ([1, 129], [9, 121]):
        raw[2:4, sc.A] = pair
        with pytest.raises(ValueError, match="both pitched"):
            palettes(raw)
