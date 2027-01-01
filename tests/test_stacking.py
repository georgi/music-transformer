import numpy as np
import pytest
import torch

from experiments.stack_source import rebuild, span, trial, widths
from experiments.stack_trace import decision, masks, probabilities
from experiments.stacking import Onsets, summarize
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


def test_stacks_keep_programs_and_bar_lines_separate():
    vocab = {
        "Bar_None": 1,
        "TimeSig_3/4": 2,
        "MASK_None": 3,
        "Position_11": 4,
        "Program_70": 5,
        "Program_-1": 6,
        "Pitch_61": 7,
        "Pitch_63": 8,
        "PitchDrum_42": 9,
        "Program_10": 10,
        "Position_0": 11,
    }
    grid = Onsets(vocab)
    bar = [[1, 0, 0, 0], [2, 0, 0, 0]]
    raw = np.array(
        bar
        + [
            [3, 4, 5, 7],
            [3, 4, 10, 8],
            [3, 4, 6, 9],
            [3, 4, 5, 7],
            [3, 4, 5, 8],
        ]
        + bar
        + [[3, 11, 5, 8], [3, 4, 5, 7]],
        dtype=np.int16,
    )
    d = summarize(grid, [(7, raw), (8, np.array(bar))])
    assert d["pieces_at_least"]["2"] == 1
    assert d["songs"]["7"]["first_max"] == [1, 11, 70]
    assert d["all"]["notes"] == 5
    assert d["all"]["onsets"] == 4
    assert d["all"]["at_least"]["2"]["note_share"] == 2 / 5
    assert d["last_slot"]["onsets"] == 3
    assert d["programs"]["70"]["histogram"][1:3] == [2, 1]
    assert set(d["programs"]) == {"10", "70"}


def example():
    torch.manual_seed(164)
    codec = sc.ScoreCodec(tokenizer().vocab)
    s = ScoreState(codec)
    s.push(sc.PLAN, 3)
    s.push(sc.DECLARE, 72)
    for _ in range(3):
        s.push(sc.BAR, 1)
        s.push(sc.TRACK, 72, sc.NEW)
        for pitch in [30, 34, 51, 61]:
            s.push(sc.NOTE, codec.limits[1], pitch, 7, 2)
    s.push(sc.EOS)
    return (
        ScoreModel(len(codec.meters) - 1, 180, 64, 2).eval(),
        codec,
        np.array(s.rows, dtype=np.int16),
    )


def test_stopping_at_the_top_of_the_pitch_range():
    a, b = probabilities(torch.ones(2, 4), [[], [3, 4]], 1, 1)
    assert a.tolist()[0] == [0.25] * 4
    assert b.tolist() == [[0] * 4, [0, 0, 0.5, 0.5]]


@torch.inference_mode()
def test_remove_old_chord_and_compare_attention_paths():
    model, codec, raw = example()
    ids, counts, last, kinds, places = masks(codec, raw, Policy())
    assert last == [True] * 12
    assert counts == [1, 2, 3, 4] * 3
    with pytest.raises(ValueError):
        span(raw, ids[1])
    out, short = trial(model, codec, raw, Policy(), ids[4], ids[8])
    assert len(short) == len(raw) - 4
    assert max(out["replay_error"].values()) < 2e-5
    assert "control" in out["effects"]
    x = torch.tensor(raw, dtype=torch.long)
    h = model.hidden(x[None, :-1])[0, ids]
    d = decision(model, h, places, kinds, x[ids, sc.B], x[ids, sc.A], Policy())
    torch.testing.assert_close(d["p_note"], d["p_same"])
    np.testing.assert_allclose(
        out["effects"]["original"]["p_same"], d["p_same"][-4:], atol=1e-5
    )


@torch.inference_mode()
def test_onset_branches_match_separate_full_score_samplers():
    model, codec, raw = example()
    ids = np.flatnonzero(raw[:, sc.KIND] == sc.NOTE)
    prefix = raw[: ids[8] + 1]
    policy = Policy()
    seeds = list(range(20, 32))
    expected = []
    for seed in seeds:
        sampler = ScoreSampler(model, codec, seed, policy)
        sampler.state = rebuild(codec, prefix, policy)
        sampler.cache = model.prefill(prefix[:-1])
        width = 1
        while sampler.advance()[sc.KIND] == sc.NOTE:
            width += 1
        expected.append(width)
    assert max(expected) > 1
    assert widths(model, codec, prefix, policy, seeds, 5) == expected
