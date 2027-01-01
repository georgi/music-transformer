import hashlib

import numpy as np
import pytest
import torch

from experiments.answer_audio import clips
from experiments.answer_demo import performance
from experiments.answer_entry import align, path
from experiments.answer_entry import summarize as summarize_entry
from experiments.answer_middle import analyze, recast
from experiments.answer_probe import candidates, measure, pitch_probs, summarize
from experiments.answer_trace import intervene, match
from experiments.augmentation_report import summarize as compare_arms
from experiments.ensemble import predict
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_augment import Augment
from src.score_model import ScoreModel


@pytest.fixture
def phrase():
    codec = sc.ScoreCodec(tokenizer().vocab)
    common = int(codec.meter[codec.vocab["TimeSig_4/4"]])
    ((base, material),) = codec.sections(performance(codec))
    other, _ = Augment(codec, ["answers"]).variant(base, material, 8192, 37)
    key = next(x for x in candidates(other, common) if x["role"] == "other")
    return codec, common, other, key


def test_no_peeking_at_the_next_pitch(phrase):
    _, common, raw, item = phrase
    assert (item["source_program"], item["program"], item["lag"]) == (25, 66, 8)
    altered = raw.copy()
    altered[item["query"], sc.B] += 1
    assert next(x for x in candidates(altered, common) if x["role"] == "other") == item
    # The source pitch is also absent from the matching key.
    altered[item["source"], sc.B] += 1
    assert next(x for x in candidates(altered, common) if x["role"] == "other") == item
    trial = raw[: item["query"] + 1].copy()
    assert next(x for x in candidates(trial, common) if x["role"] == "other") == item


@torch.inference_mode()
def test_sixth_probability_marginalizes_only_the_fifth_pitch(phrase):
    from experiments.answer_follow import candidates as branch
    from experiments.answer_follow import has_sixth, trace
    from experiments.answer_heads import distributions

    codec, _, raw, item = phrase
    torch.manual_seed(3224)
    m = ScoreModel(len(codec.meters) - 1, 1024, 64, 2).eval()
    s, t = item["source"], item["query"]
    assert has_sixth(raw, s)
    assert not has_sixth(raw, s + 1)
    chosen = (s, t, -1, "1.1", "2.1")
    result = trace(m, codec, raw, *chosen)
    changed = raw[: t + 1].copy()
    changed[t, sc.B : sc.DURATION + 1] = [1, 1, 1]
    assert trace(m, codec, changed, *chosen) == result
    changed[t, sc.B : sc.DURATION + 1] = raw[s, sc.B : sc.DURATION + 1]
    x, rows, layers, inputs, p, _, _ = distributions(m, changed, *chosen)
    states, tokens = branch(m, rows, layers, inputs, x[t])
    assert tokens[:, sc.B].tolist() == list(range(1, sc.PITCHES + 1))
    for i, label in enumerate(("intact", "edited")):
        # Compare with ordinary full-sequence inference for separate candidates.
        ids = [0, int(x[s, sc.B]) - 1, sc.PITCHES - 1]
        prefix = rows[i].expand(len(ids), -1, -1)
        expected = m.hidden(torch.cat([prefix, tokens[ids, None]], dim=1))[:, -1]
        torch.testing.assert_close(states[i, ids], expected, atol=3e-5, rtol=3e-5)
        assert result[label]["fifth"] == pytest.approx(float(p[i, ids[1]]))
        assert 0 < result[label]["both"] < result[label]["sixth"] < 1
    assert result["edited"]["given_original"] == result["restored"]["given_original"]


def test_assignment_matches_without_replacement_and_excludes_discovery():
    cases = [
        {"role": "other", "song": k, "lag": age, "single_use": k != 4}
        for k, age in enumerate([20, 12, 9, 15, 11])
    ]
    controls = [
        {"role": "same", "song": k, "lag": age, "single_use": True}
        for k, age in zip([0, 5, 6, 7], [20, 12, 14, 35], strict=True)
    ]
    pairs = match(cases + controls, {2, 3})
    assert [(a["song"], b["song"]) for a, b, d in pairs] == [(1, 5), (0, 6)]
    assert sum(d for a, b, d in pairs) == 0
    with pytest.raises(ValueError):
        match(cases + controls, {2, 3, 5, 6})


def test_audio_joins_instruments_and_ends_on_the_intervention(phrase):
    codec, _, raw, item = phrase
    pitch = int(raw[item["source"], sc.B])
    t = dict(item, answer=[pitch, pitch - 1, pitch], delta=-1)
    original, edited, patched = clips(raw, codec, t)
    attack = original[:, 0] == codec.note
    assert attack.sum() == 10
    assert codec.program[original[attack, 2]].tolist() == [27] * 5 + [68] * 5
    assert np.flatnonzero((original[attack] != edited[attack]).any(1)).tolist() == [
        4,
        9,
    ]
    assert np.flatnonzero((original[attack] != patched[attack]).any(1)).tolist() == [4]
    assert np.flatnonzero((edited[attack] != patched[attack]).any(1)).tolist() == [9]


def test_composed_head_selection_and_both_cached_values(phrase, tmp_path):
    from experiments.answer_heads import measure as swap
    from experiments.answer_sounds import choose, save

    codec, _, raw, item = phrase
    torch.manual_seed(882)
    m = ScoreModel(len(codec.meters) - 1, 1024, 64, 2).eval()
    result = choose(m, raw, "1.1", item)
    a = swap(m, raw, item["source"], item["query"], -1, "1.1")
    b = swap(m, raw, item["source"], item["query"], -1, "1.1", "2.1")
    assert a["head"] == b["head"]
    np.testing.assert_allclose(
        [a["edited"], *a["head"].values(), b["edited"] + b["pair"], a["intact"]],
        [result["p_old"][i] for i in (0, 1, 2, 3, 15)],
        atol=2e-5,
    )
    assert b["first"] + b["added"] == pytest.approx(b["pair"])
    assert b["second"] + b["first_added"] == pytest.approx(b["pair"])
    with pytest.raises(ValueError, match="distinct"):
        swap(m, raw, item["source"], item["query"], -1, "1.1", "1.1")
    files, notes = save(raw, codec, tokenizer(), item, result, tmp_path)
    assert files[0].name == "reference.mid"
    assert all(f.stat().st_size > 50 for f in files)
    assert len(notes) == 16 and len(set(notes)) == len(files) - 1


def test_handoff_trace_reproduces_untouched_forecast(phrase):
    codec, _, raw, item = phrase
    torch.manual_seed(164)
    model = ScoreModel(
        meters=len(codec.meters) - 1, layers=1, width=64, context=1024
    ).eval()
    trial = raw[: item["query"] + 1].copy()
    item = dict(item, id="example", digest=hashlib.sha256(trial.tobytes()).hexdigest())
    report = intervene(model, trial, item, "1.1", 1)
    assert report["insert"]["unchanged"]["original"] == pytest.approx(
        measure(model, trial, item)["forecast"], abs=2e-5
    )
    assert report["max_error"] < 2e-4
    trial[item["source"], sc.B] += 1
    with pytest.raises(ValueError, match="changed"):
        intervene(model, trial, item, "1.1", 1)


def test_handoff_path_gives_each_query_only_the_previous_pitches(phrase):
    codec, _, raw, item = phrase
    torch.manual_seed(337)
    model = ScoreModel(
        meters=len(codec.meters) - 1, layers=1, width=64, context=1024
    ).eval()
    trial = raw[: item["query"] + 1].copy()
    item = dict(item, id="example", digest=hashlib.sha256(trial.tobytes()).hexdigest())
    pairs = align(trial, item)
    assert len(pairs) == 5 and pairs[-1] == (item["source"], item["query"])
    result = path(model, trial, item, pairs, "1.1", 1)
    assert summarize_entry({"song": {"path": result}})["count"] == 1
    other = recast(trial, pairs, -1)
    changes = np.argwhere(trial != other).tolist()
    assert changes == [[pairs[1][1], sc.B], [pairs[2][1], sc.B]]
    series = {"digest": item["digest"], "path": result, "delta": 1}
    effect = analyze(model, trial, item, series, "1.1")
    assert effect["original"] == result[4]
    assert effect["down"] == path(model, other, item, pairs, "1.1", 1)[4]
    for (s, t), reply in zip(pairs, result, strict=True):
        prefix = trial[: t + 1]
        cue = dict(item, source=s, query=t, onset=int(prefix[t, sc.A]) - 1)
        assert reply["original"] == pytest.approx(
            measure(model, prefix, cue)["forecast"], abs=2e-5
        )
        assert reply["max_error"] < 2e-4
    trial[-1, sc.B] += 1
    with pytest.raises(ValueError, match="Invalid handoff"):
        align(trial, item)
    item["digest"] = hashlib.sha256(trial.tobytes()).hexdigest()
    assert align(trial, item) == pairs
    changed = path(model, trial, item, pairs, "1.1", 1)
    assert result[:4] == changed[:4]
    assert result[4]["original"] == changed[4]["original"]


@pytest.mark.parametrize("onsets", [False, True])
def test_probe_supplies_only_tick_and_program(phrase, onsets):
    codec, _, raw, item = phrase
    torch.manual_seed(2)
    model = ScoreModel(
        meters=len(codec.meters) - 1, layers=1, width=32, context=1024, onsets=onsets
    ).eval()
    x = raw[: item["query"] + 1].copy()
    t = measure(model, x, item)
    x[-1, sc.B] += 1
    alt = measure(model, x, item)
    assert t["forecast"] == alt["forecast"] and (t["recorded"], alt["recorded"]) == (
        1,
        0,
    )
    if not onsets:
        hidden = model.hidden(torch.tensor(x[None, :-1], dtype=torch.long))[0, -1]
        p = pitch_probs(model, hidden, item["program"] + 2, item["onset"] + 1)
        expected = predict(model, hidden[None], torch.tensor(x[-1], dtype=torch.long))[
            0
        ]
        np.testing.assert_allclose(
            p.detach().numpy(), expected.detach().numpy(), atol=1e-6
        )
    result = summarize({"1-other": alt}, {"1-other": t})
    assert result["other"]["change_forecast"]["change"] == 0


def test_augmentation_summary_clusters_songs_across_seeds():
    # The same two songs recur. Averaging the two seeds cancels the opposing
    # effects on each song and the paired interval collapses to zero.
    design = {"seeds": [1, 2]}
    jobs = {}
    data = {}
    for s in design["seeds"]:
        for arm in ["original", "answers"]:
            key = arm + str(s)
            job = jobs[key] = {"arm": arm, "seed": s}
            delta = 0 if arm == "original" else (-1) ** s
            bits = [10 + delta, 20 + delta]
            data[key] = {
                "job": job,
                "ids": [5, 7],
                "run": {},
                "per_song": {
                    "notes": [4, 6],
                    "bits": bits,
                    "roles": [[v / 2, v / 2] for v in bits],
                    "decisions": {
                        k: [[3, 2], [4, 2]] for k in ("distant_part", "pitch")
                    },
                },
            }
    config = {"jobs": jobs, "design": design, "song_ids": {"validation": [5, 7]}}
    report = compare_arms(config, data, samples=64)["comparisons"]["answers"]["total"]
    assert report["seed_delta"] == [-0.2, 0.2]
    assert report["low"] == report["high"] == report["change"] == 0
    data["answers2"]["ids"] = [7, 5]
    with pytest.raises(ValueError, match="matched"):
        compare_arms(config, data)
