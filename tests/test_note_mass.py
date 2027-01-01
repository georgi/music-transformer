import math

import numpy as np
import pytest
import torch

from experiments.answer_demo import performance
from experiments.note_mass import allowed, condition
from experiments.stack_trace import masks
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import Policy


def test_same_choices_as_incremental_grammar():
    codec = sc.ScoreCodec(tokenizer().vocab)
    (raw,) = codec.windows(performance(codec))
    ids, counts, last, kinds, positions = masks(codec, raw, Policy())
    x = torch.tensor(raw, dtype=torch.long)
    legal, valid, end, size = allowed(x, torch.tensor(ids), codec.limits)
    assert end.tolist() == last
    assert size.tolist() == counts
    for j in range(len(ids)):
        assert torch.where(legal[j])[0].tolist() == list(kinds[j])
        assert (torch.where(valid[j])[0] + 1).tolist() == positions[j]


@pytest.mark.parametrize("event", ["stop", "advance", "stay"])
def test_joint_probability_matches_enumeration(event):
    # Half of the event mass is on writing a note. There are four positions,
    # of which three are possible. Half the pitches fit at the current tick.
    logits = torch.zeros((1, sc.MORE + 1))
    legal = torch.zeros_like(logits, dtype=torch.bool)
    legal[0, [sc.NOTE, sc.BAR]] = True
    pos = torch.zeros((1, sc.POSITIONS))
    pos[:, 4:] = -torch.inf
    pitch = torch.zeros((1, sc.PITCHES))
    pitch[:, 4:] = -torch.inf
    valid = torch.zeros_like(pos, dtype=torch.bool)
    valid[0, 1:4] = True
    nxt = torch.tensor(
        [[sc.BAR, 0] if event == "stop" else [sc.NOTE, 3 if event == "advance" else 2]]
    )
    result = condition(
        logits, pos, pitch, legal, valid, torch.tensor([2]), torch.tensor([2]), nxt, 1
    )
    z = 0.5 + 0.5 * (2 / 4 + 0.5 / 4)
    assert result["local"].item() == pytest.approx(0.5 / 3)
    assert result["joint"].item() == pytest.approx((0.5 * 0.5 / 4) / z)
    unnorm = {"stop": 0.5, "advance": 0.5 / 4, "stay": 0.5 * 0.5 / 4}[event]
    local = 0.5 if event == "stop" else 0.5 / 3
    assert result["delta_bits"].item() == pytest.approx(math.log2(local * z / unnorm))


def test_no_legal_notes_left():
    legal = torch.zeros((1, sc.MORE + 1), dtype=torch.bool)
    legal[0, sc.EOS] = True
    result = condition(
        torch.zeros_like(legal, dtype=torch.float),
        torch.zeros((1, sc.POSITIONS)),
        torch.zeros((1, sc.PITCHES)),
        legal,
        torch.zeros((1, sc.POSITIONS), dtype=torch.bool),
        torch.tensor([16]),
        torch.tensor([sc.PITCHES]),
        torch.tensor([[sc.EOS, 0]]),
        0.95,
    )
    np.testing.assert_array_equal(result["delta_bits"], 0)
    np.testing.assert_array_equal(result["joint"], 0)
