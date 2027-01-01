import numpy as np
import torch

from experiments.chord_memory import ParallelQueries, trial, vamp
from experiments.chord_reply import describe
from experiments.ensemble import predict
from experiments.note_path import MODES, trace
from experiments.stack_source import continue_part, rebuild
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


@torch.inference_mode()
def test_guitar_queries_match_one_at_a_time_replay_and_never_see_later_edits():
    torch.manual_seed(14)
    codec = sc.ScoreCodec(tokenizer().vocab)
    s = ScoreState(codec)
    s.push(sc.PLAN, 68)
    s.push(sc.DECLARE, 28)
    for bar in range(1, 69):
        s.push(sc.BAR, 1)
        if bar < 61:
            continue
        s.push(sc.TRACK, 28, sc.NEW)
        for key in (50, 55, 59, 62):
            s.push(sc.NOTE, 1, int(codec.pitch[codec.vocab[f"Pitch_{key}"]]), 7, 1)
    s.push(sc.EOS)
    raw = np.asarray(s.rows, dtype=np.int16)
    at, trio = vamp(raw, codec)
    assert len(at) == 8
    pair = torch.tensor(trio[:2], dtype=torch.long)
    model = ScoreModel(len(codec.meters) - 1, 256, 64, 2).eval()
    a = ParallelQueries(model, pair, at)
    paths, attention, _ = a.restore(0, 0)
    for j in (0, 1, 5, 7):
        h = model.hidden(pair[:, : at[j]])[:, -1]
        torch.testing.assert_close(h, a.full[:, j], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(predict(model, h, a.labels[j]), a.probs[:, j])
    assert attention["sources"][0] == 0
    torch.testing.assert_close(a.probs[0, 0], a.probs[1, 0])
    # Only one earlier B exists before the second target. Independent single-query
    # code must agree for the interventions as well as for the untouched pass.
    h, prob, _, _ = trace(model, pair[:, : at[1]], "1.1", int(at[0]))
    torch.testing.assert_close(prob[1], attention["sources"][1])
    for mode, patch in (("value", "values"), ("key", "keys"), ("head", "whole")):
        p = predict(model, h[1], pair[0, at[1]])[MODES.index(mode)]
        torch.testing.assert_close(p, paths[patch][1])
    result = trial(model, raw, codec)
    assert result["queries"] == at.tolist()
    assert result["max_error"] < 2e-4


@torch.inference_mode()
def test_guitar_replies_match_single_stream_and_exclude_the_supplied_chord():
    torch.manual_seed(47)
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 3)
    state.push(sc.DECLARE, 28)
    for i in range(2):
        state.push(sc.BAR, 1)
        state.push(sc.TRACK, 28, sc.NEW)
        for key in (50, 55, 59, 62):
            state.push(sc.NOTE, 1, int(codec.pitch[codec.vocab[f"Pitch_{key}"]]), 7, 1)
    prefix = np.asarray(state.rows, dtype=np.int16)
    model = ScoreModel(len(codec.meters) - 1, 256, 64, 2).eval()
    policy = Policy()
    seeds = [1, 25, 113, 117, 118, 119, 120]
    samples = continue_part(model, codec, prefix, policy, seeds, 3, full=True)
    for seed, notes in zip(seeds, samples, strict=True):
        sampler = ScoreSampler(model, codec, seed, policy)
        sampler.state = rebuild(codec, prefix, policy)
        sampler.cache = model.prefill(prefix[:-1])
        expected = []
        while (row := sampler.advance())[sc.KIND] == sc.NOTE:
            expected.append(row)
        assert notes == expected
    chord = prefix[-4:]
    stats, events = describe(chord, codec)
    assert len(events) == 4 and stats["attacks"] == stats["B"] == stats["Bb"] == 0
    altered = chord.copy()
    altered[:, sc.A] = 4
    altered[2, sc.B] -= 1
    stats, events = describe(np.concatenate((chord, altered)), codec)
    assert stats == {"attacks": 1, "B": 0, "Bb": 1, "notes": 4, "width": 4}
