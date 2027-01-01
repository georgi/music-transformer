from contextlib import nullcontext

import numpy as np
import pytest
import torch

from experiments.distant_note import candidates, compare, measure, summarize
from experiments.ensemble import predict
from experiments.note_path import MODES, trace
from experiments.recall_audio import eligible
from experiments.recall_audio import excerpt as pair_excerpt
from experiments.recall_audio import summarize as summarize_draws
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def passage(*, replay=0, chord=False, recent=False):
    s = ScoreState(sc.ScoreCodec(tokenizer().vocab))
    s.push(sc.PLAN, 42)
    s.push(sc.DECLARE, 2)
    for bar in range(1, 43):
        s.push(sc.BAR, 1)
        if bar == 24 and replay:
            s.push(sc.TRACK, 2, sc.NEW + bar - replay)
            continue
        if bar not in (2, 6, 42) and not (recent and bar == 30):
            continue
        s.push(sc.TRACK, 2, sc.NEW)
        for i, p in enumerate(
            [20, 23 if bar != 6 else 24, 28, 41 if bar == 42 else 31]
        ):
            s.push(sc.NOTE, i + 1, p, 2 if bar == 30 else 3, 1)
        if chord and bar == 2:
            s.push(sc.NOTE, 4, 33, 3, 1)
    s.push(sc.EOS)
    return np.array(s.rows, dtype=np.int16)


def test_query_is_selected_without_looking_at_its_pitch():
    raw = passage()
    (trial,) = candidates(raw)
    assert trial["source_lag"] == 40
    assert trial["control_lag"] == 36
    assert trial["source_pitch"] == 31
    assert trial["prefix"] == trial["control_prefix"] == 3
    raw[trial["query"], sc.B] = 60
    assert list(candidates(raw)) == [trial]
    assert list(candidates(raw, radius=3)) == []
    assert list(candidates(raw, distance=37)) == []


@pytest.mark.parametrize("layer,head", [(0, 1), (2, 0)])
@torch.inference_mode()
def test_one_key_and_value_match_an_independently_spliced_cache(layer, head):
    from transformers.cache_utils import DynamicCache

    torch.manual_seed(20261214)
    raw = passage()
    (trial,) = candidates(raw)
    t, s = trial["query"], trial["source"]
    model = ScoreModel(1, 256, 128, 3).eval()
    rows = torch.as_tensor(raw[:t], dtype=torch.long).repeat(2, 1, 1)
    rows[1, s, sc.B] += 1
    states, old, new, error = trace(model, rows, f"{layer + 1}.{head + 1}", s)
    assert error < 1e-4 and old.shape == new.shape == (2,)
    z = model.contextualize(rows)
    cache = model.decode_embeddings(z, rows, cache=True).past_key_values
    attention = model.backbone.layers[layer].self_attn

    def exchange_query_value(module, inputs, out):
        # "Other positions" includes the query. A step-wise decode regenerates
        # its value after the historical cache has already been spliced.
        values = out.clone().unflatten(-1, (-1, attention.head_dim))
        values[:, :, head] = values[:, :, head].flip(0)
        return values.flatten(-2)

    for mode in ("unchanged", "value", "key", "both", "other_positions", "other_heads"):
        past = DynamicCache()
        for i, c in enumerate(cache.layers):
            key, value = [v[:, :, :-1].clone() for v in (c.keys, c.values)]
            if i == layer:
                if mode in ("key", "both"):
                    key[:, head, s] = key[:, head, s].flip(0)
                if mode in ("value", "both"):
                    value[:, head, s] = value[:, head, s].flip(0)
                if mode == "other_positions":
                    value[:, head] = value[:, head].flip(0)
                    value[:, head, s] = c.values[:, head, s]
                if mode == "other_heads":
                    value[:, :, s] = value[:, :, s].flip(0)
                    value[:, head, s] = c.values[:, head, s]
            past.update(key, value, i)
        hook = (
            attention.v_proj.register_forward_hook(exchange_query_value)
            if mode == "other_positions"
            else nullcontext()
        )
        with hook:
            replay = model.backbone(
                inputs_embeds=z[:, -1:], past_key_values=past, use_cache=True
            )
        torch.testing.assert_close(
            states[:, MODES.index(mode)],
            replay.last_hidden_state[:, 0],
            rtol=3e-5,
            atol=3e-5,
        )


@torch.inference_mode()
def test_fifth_note_replays_all_sixteen_paths_using_independent_caches():
    from transformers.cache_utils import DynamicCache

    from experiments.answer_paths import shares
    from experiments.answer_paths import trace as replay

    torch.manual_seed(3661)
    raw = passage()
    (trial,) = candidates(raw)
    t, s = trial["query"], trial["source"]
    model = ScoreModel(1, 256, 128, 3).eval()
    rows = torch.as_tensor(raw[:t], dtype=torch.long).repeat(2, 1, 1)
    rows[1, s, sc.B] += 1
    actual, error = replay(model, rows, "2.1", s)
    assert error < 1e-4
    z = model.contextualize(rows)
    cache = model.decode_embeddings(z, rows, cache=True).past_key_values
    for mask in range(16):
        edited = int(not mask & 8)
        history = DynamicCache()
        for i, kv in enumerate(cache.layers):
            key = kv.keys[edited : edited + 1, :, :-1].clone()
            val = kv.values[edited : edited + 1, :, :-1].clone()
            key[0, :, s] = kv.keys[int(not mask & 4), :, s]
            val[0, :, s] = kv.values[int(not mask & 2), :, s]
            if i == 1:
                val[0, 0, s] = kv.values[int(not mask & 1), 0, s]
            history.update(key, val, i)
        expected = model.backbone(
            inputs_embeds=z[edited : edited + 1, -1:],
            past_key_values=history,
            use_cache=True,
        )
        torch.testing.assert_close(
            actual[mask], expected.last_hidden_state[0, 0], rtol=3e-5, atol=3e-5
        )
    with pytest.raises(ValueError, match="attention head"):
        replay(model, rows, "2.3", s)
    credit = shares([float(i & 3 == 3) for i in range(16)])
    assert credit == {
        "head_value": 0.5,
        "other_values": 0.5,
        "source_keys": 0,
        "elsewhere": 0,
    }
    with pytest.raises(ValueError, match="subset"):
        shares([0.0] * 15)


def test_shortened_audio_keeps_only_the_source_and_target_bar():
    raw = passage()
    codec = sc.ScoreCodec(tokenizer().vocab)
    (t,) = eligible(raw)
    music = pair_excerpt(raw, codec, 2, t["bar"], t["instrument"])
    assert (music[:, 0] == codec.bar).sum() == 2
    pitches = music[music[:, 0] == codec.note, 3]
    np.testing.assert_array_equal(
        pitches, codec.pitches[[20, 23, 28, 31, 20, 23, 28, 41]]
    )
    with pytest.raises(ValueError):
        pair_excerpt(raw, codec, 5, 42, 2)
    with pytest.raises(ValueError):
        pair_excerpt(raw, codec, 42, 2, 2)


def test_recall_draw_summary_counts_new_changes():
    items = [{"sampled_pitch": x} for x in [[1, 2, 1, 1], [1, 1, 2, 1], [2, 1, 1, 2]]]
    got = summarize_draws(items)
    assert got["moved"] == 2
    assert got["head"] == {"restored": 1, "new_changes": 1}
    assert got["memory"] == {"restored": 2, "new_changes": 0}


@pytest.mark.parametrize(
    "kwargs", [{"chord": True}, {"replay": 2}, {"replay": 6}, {"recent": True}]
)
def test_edits_must_be_single_notes_without_intervening_occurrences(kwargs):
    assert not list(candidates(passage(**kwargs)))


@torch.inference_mode()
def test_query_replay_and_comparison():
    raw = passage()
    (trial,) = candidates(raw)
    model = ScoreModel(1, 512, 64, 2).eval()
    result = measure(model, raw, trial, 1)
    assert result["max_error"] < 2e-4
    rows = torch.as_tensor(raw, dtype=torch.long)
    q = trial["query"]
    for k in ("clean", "edited", "control"):
        x = rows[None, :q].clone()
        if k != "clean":
            x[0, trial["source" if k == "edited" else "control"], sc.B] += 1
        probs = predict(model, model.hidden(x)[:, -1], rows[q])
        assert result["scores"]["original"][k] == pytest.approx(
            float(probs[0, 30]), abs=2e-6
        )
    trials = {"a": result, "b": result}
    out = summarize(trials)
    assert out["held"] == 1 and out["matched"] == 0
    assert out["predictions"]["clean"]["tv"]["mean"] == 0
    report = {"version": 1, "songs": trials}
    assert compare(report, report)["changed"]["mean_change"] == 0
    other = {"version": 1, "songs": {**trials, "b": {**result, "delta": -1}}}
    with pytest.raises(ValueError, match="Unmatched"):
        compare(report, other)
