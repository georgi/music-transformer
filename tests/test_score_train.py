import json
from argparse import Namespace
from itertools import islice
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from experiments.colab import SCORE, plan
from experiments.score_panel import checkpoint
from src import outline as ol
from src import score_codec as sc
from src import score_train as st
from src.compound_codec import VERSION
from src.music_corpus import LAKH_SHA, tokenizer
from src.pretraining import read_checkpoint
from src.score_model import ScoreModel
from src.score_sampling import append_cache


def fixture(tmp_path):
    vocab = tokenizer().vocab
    bar = [[vocab[key], 0, 0, 0, 0, 0] for key in ["Bar_None", "TimeSig_4/4"]]
    note = [
        vocab[k]
        for k in [
            "MASK_None",
            "Position_1",
            "Program_0",
            "Pitch_66",
            "Velocity_63",
            "Duration_0.2.4",
        ]
    ]
    drum = [*note[:2], vocab["Program_-1"], vocab["PitchDrum_36"], *note[4:]]
    song = np.asarray((bar + [note, drum]) * 5, dtype=np.int16)
    cache = tmp_path / "toy.npz"
    np.savez(
        cache,
        vocab=json.dumps(vocab),
        version=VERSION,
        source=LAKH_SHA,
        source_sha256="fixture",
        train=np.tile(song, (6, 1)),
        train_lengths=[len(song)] * 6,
        validation=song,
        validation_lengths=[len(song)],
    )
    return cache, sc.ScoreCodec(vocab)


@pytest.mark.parametrize("outline", [False, True])
def test_batches_and_transposition(tmp_path, outline):
    path, codec = fixture(tmp_path)
    if outline:
        codec = ol.OutlineCodec(codec.vocab)
    splits, _ = st.load(path, codec, 64, transpose=5)
    train = splits["train"]
    stream = list(islice(train.indices(56, 0, 2), 39))
    resumed = list(islice(train.indices(56, 7, 2), 32))
    assert resumed == stream[7:]
    assert sorted(i for i, _ in stream[:6]) == list(range(6))
    original = train[0].clone()
    shifted = train[0, -4]
    melodic = (original[:, sc.KIND] == sc.NOTE) & (original[:, sc.PROGRAM] != sc.DRUM)
    expected = original.clone()
    expected[melodic, sc.B] -= 4
    if outline:
        guide = original[:, 0] == ol.OUTLINE
        assert (original[guide, sc.B] == 8).all()
        expected[guide, sc.B] = 4
        shifted_notes = codec.decode(shifted.numpy())
        np.testing.assert_array_equal(
            codec.features(shifted_notes), shifted[guide].numpy()
        )
    torch.testing.assert_close(shifted, expected)
    torch.testing.assert_close(train[0], original)
    assert splits["validation"].bounds == [(0, 0)]
    assert train.copied == 48 and train.notes == 60


def test_onset_count_training_keeps_score_windows_and_checkpoint_version(tmp_path):
    cache, codec = fixture(tmp_path)
    root = tmp_path / "onsets"
    st.train(
        root,
        cache,
        device="cpu",
        width=32,
        layers=1,
        context=64,
        steps=2,
        full_every=2,
        effective=4,
        micro=2,
        onsets=True,
    )
    model, loaded, run, step = checkpoint(root / "best.pt")
    assert model.onsets is not None and run["onsets"] == 2
    assert model.onsets.prior.max() < 0
    assert codec.vocab == loaded.vocab and step == 2


def test_arrangement_order_and_checkpoint_type(tmp_path):
    from experiments.arranger_panel import load_arranger

    path, codec = fixture(tmp_path)
    train = st.load(path, codec, 64)[0]["train"]
    headers = st.load(path, codec, 64, arranger=True)[0]["train"]
    assert train.notes == headers.notes
    assert train.events > headers.events
    assert train.order_lengths == headers.order_lengths
    assert list(islice(train.indices(4, 3, 2), 12)) == list(
        islice(headers.indices(4, 3, 2), 12)
    )
    out = tmp_path / "structural"
    st.train(
        out,
        path,
        context=64,
        device="cpu",
        width=32,
        layers=1,
        steps=2,
        micro=2,
        effective=4,
        arranger=True,
    )
    model, _, run, step, _ = load_arranger(out / "best.pt")
    assert run["architecture"] == "arranger" and step in (1, 2)
    assert not model.parts
    with pytest.raises(ValueError, match="Incompatible"):
        checkpoint(out / "best.pt")
    with pytest.raises(ValueError, match="plain"):
        st.train(out, path, device="cpu", arranger=True, outline=True)


def test_training_order_independent_of_physical_microbatch(tmp_path, monkeypatch):
    cache, _ = fixture(tmp_path)
    original = st.Windows.indices
    streams = []

    def observe(data, seed, offset, micro):
        order = list(islice(original(data, seed, offset, micro), 8))
        streams.append((micro, order))
        yield from order

    monkeypatch.setattr(st.Windows, "indices", observe)
    kwargs = {
        "context": 64,
        "device": "cpu",
        "width": 32,
        "layers": 1,
        "steps": 2,
        "effective": 4,
        "transpose": 2,
        "full_every": 2,
        "save_every": 2,
    }
    a, b = tmp_path / "small", tmp_path / "large"
    st.train(a, cache, micro=4, **kwargs)
    st.train(b, cache, micro=2, order_batch=4, **kwargs)
    assert streams[0] == streams[1]
    assert streams[0][0] == 4
    saved = read_checkpoint(b / "last.pt")["run"]
    assert (saved["micro"], saved["order_batch"]) == (2, 4)
    with pytest.raises(ValueError, match="group size"):
        st.train(a, cache, micro=2, order_batch=0, **kwargs)


@pytest.mark.parametrize(
    "outline,binding,profile",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
@pytest.mark.parametrize("rotary", ["token", "clock", "pitch"])
@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("pointer", [False, True])
def test_reproducible_toy_pretraining(
    tmp_path, outline, rotary, vertical, pointer, binding, profile
):
    cache, codec = fixture(tmp_path)
    kwargs = {
        "context": 64,
        "device": "cpu",
        "width": 32,
        "layers": 1,
        "steps": 6,
        "effective": 4,
        "micro": 2,
        "transpose": 3,
        "full_every": 3,
        "save_every": 2,
        "outline": outline,
        "rotary": rotary,
        "vertical": vertical,
        "pointer": pointer,
        "binding": binding,
        "echo": binding and profile,
        "profile": profile,
    }
    root = tmp_path / "interrupted"
    full = tmp_path / "reference"
    st.train(root, cache, stop_at=3, **kwargs)
    st.train(root, cache, **kwargs)
    st.train(full, cache, **kwargs)
    a, b = [read_checkpoint(p / "last.pt") for p in (root, full)]
    assert a["history"] == b["history"]
    for k, value in a["model"].items():
        torch.testing.assert_close(value, b["model"][k], atol=0, rtol=0)
    state = read_checkpoint(root / "best.pt")
    model = ScoreModel(**state["spec"])
    model.load_state_dict(state["model"])
    restored, codec, run, step = checkpoint(root / "best.pt")
    assert bool(restored.vertical) == vertical
    assert bool(restored.pointer) == pointer
    assert bool(restored.binding) == binding
    assert bool(restored.profile) == profile == codec.profile
    assert run.get("outline") == (ol.VERSION if outline else None)
    assert isinstance(codec, ol.OutlineCodec) == outline
    assert bool(restored.outline) == outline and step == state["step"]
    val = st.load(cache, codec, 64, splits=("validation",))[0]["validation"]
    score, fields, count = st.evaluate(model, val, 1, "cpu")
    assert count == 10 and len(fields) == 5 and score == state["full_loss"]
    assert "test_loss" not in (root / "metrics.jsonl").read_text()


def test_sources(tmp_path):
    with ZipFile(tmp_path / "sources.zip", "w") as archive:
        for name in SCORE:
            archive.write(name)
    assert len(set(SCORE)) == len(SCORE)
    assert "src/score_codec.py" in SCORE and "src/score_train.py" in SCORE
    assert "src/score_expansion.py" in SCORE
    assert "src/score_forecast.py" in SCORE


def test_qwen3_score_decoder_and_cache(tmp_path):
    cache, codec = fixture(tmp_path)
    window = st.load(cache, codec, 64)[0]["train"][0].long()
    opts = {"meters": len(codec.meters) - 1, "width": 128, "layers": 2, "context": 64}
    model = ScoreModel(**opts, backbone="qwen3")
    control = ScoreModel(**opts)
    assert control.backbone.config.model_type == "llama"
    cfg = model.backbone.config
    assert cfg.model_type == "qwen3" and cfg.rope_theta == 1_000_000
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (
        2,
        1,
        64,
    )
    assert cfg.vocab_size == control.backbone.config.vocab_size
    assert not cfg.use_sliding_window
    cost, count = model(window[None])
    (cost / count).backward()
    attn = model.backbone.layers[0].self_attn
    for norm in (attn.q_norm, attn.k_norm):
        assert 0 < norm.weight.grad.norm() < float("inf")
    model.eval()
    with torch.inference_mode():
        expected = model.hidden(window[None])[0]
        past = model.prefill(window[:4], past=append_cache(model))
        assert past[0].layers[0].keys.shape == (1, 1, 4, 64)
        for i in range(4, len(window)):
            actual, past = model.step(window[i].tolist(), past)
            torch.testing.assert_close(actual, expected[i], rtol=2e-5, atol=2e-5)
    with pytest.raises(ValueError, match="token rotary"):
        ScoreModel(**opts, backbone="qwen3", rotary="pitch")
    with pytest.raises(ValueError, match="Unknown score backbone"):
        ScoreModel(**opts, backbone="typo")


def test_qwen3_resume_and_colab_plan(tmp_path):
    cache, _ = fixture(tmp_path)
    opts = {"width": 128, "layers": 1, "steps": 2, "effective": 4, "micro": 2}
    args = Namespace(
        view="score",
        classical="path",
        seed=37,
        lr=3e-4,
        transpose=4,
        parts=True,
        references=True,
        form=True,
        **opts,
    )
    assert "--backbone" not in plan(args)[1]
    args.backbone = "qwen3"
    _, command = plan(args)
    assert command[command.index("--backbone") + 1] == "qwen3"
    opts.update(context=64, device="cpu", full_every=1, save_every=1)
    a, b = tmp_path / "resumed", tmp_path / "original"
    st.train(a, cache, backbone="qwen3", stop_at=1, **opts)
    with pytest.raises(ValueError, match="Incompatible"):
        st.train(a, cache, **opts)
    for folder in (a, b):
        st.train(folder, cache, backbone="qwen3", **opts)
    model, _, run, _ = checkpoint(a / "best.pt")
    assert run["backbone"] == model.backbone.config.model_type == "qwen3"
    left, right = (read_checkpoint(folder / "last.pt") for folder in (a, b))
    assert left["history"] == right["history"]
    for key, w in left["model"].items():
        assert torch.equal(w, right["model"][key])
    bad = read_checkpoint(a / "best.pt")
    del bad["run"]["backbone"]
    torch.save(bad, tmp_path / "mismatch.pt")
    with pytest.raises(ValueError, match="Inconsistent score backbone"):
        checkpoint(tmp_path / "mismatch.pt")


def test_training_only_forecasts_report_primary_rate_and_resume(tmp_path):
    from src import score_forecast as sf

    cache, _ = fixture(tmp_path)
    cfg = {
        "context": 64,
        "width": 32,
        "layers": 1,
        "steps": 3,
        "effective": 4,
        "micro": 2,
        "full_every": 1,
        "device": "cpu",
        "forecast": True,
    }
    a, b = tmp_path / "a", tmp_path / "b"
    for opts in ({"references": False}, {"profile": True}, {"transpose": 2}):
        with pytest.raises(ValueError, match="Forecasts"):
            st.train(a, cache, **cfg, **opts)
    st.train(a, cache, **cfg)
    st.train(b, cache, **cfg, stop_at=1)
    st.train(b, cache, **cfg)
    ref, resumed = (read_checkpoint(p / "last.pt") for p in (a, b))
    for k, w in ref["model"].items():
        assert torch.equal(w, resumed["model"][k])
    model, codec, run, _ = checkpoint(a / "best.pt")
    assert model.forecast is not None and run["forecast"] == sf.config()
    history = [
        json.loads(line) for line in (a / "metrics.jsonl").read_text().splitlines()
    ]
    for row in history:
        if "train_loss" in row:
            assert row["forecast_loss"] > 0
            assert row["objective"] == pytest.approx(
                row["train_loss"] + row["forecast_loss"]
            )
    data, _ = st.load(cache, codec, 64)
    x = data["validation"][0].long()[None]
    loss, notes = model(x)
    expected = loss.item() / notes.item() / np.log(2)
    assert expected == pytest.approx(read_checkpoint(a / "best.pt")["full_loss"])
    # Discarding the entire auxiliary network cannot change score likelihood.
    model.forecast = None
    assert torch.equal(model(x)[0], loss)


def test_rewritten_history_training_schedule_and_resume(tmp_path):
    from experiments.expansion_audit import audit

    cache, codec = fixture(tmp_path)
    with np.load(cache, allow_pickle=False) as data:
        contents = dict(data)
    length = int(contents["train_lengths"][0])
    contents["train"] = np.tile(contents["train"], (4, 1))
    contents["train_lengths"] = [length * 4] * 6
    np.savez(cache, **contents)
    original = st.load(cache, codec, 128)[0]
    edited = st.load(cache, codec, 128, expand_history=True)[0]
    assert torch.equal(edited["validation"][0], original["validation"][0])
    clean, train = original["train"], edited["train"]
    keys = list(islice(train.indices(37, 0, 2), 24))
    assert [key[:2] for key in keys] == list(islice(clean.indices(37, 0, 2), 24))
    assert keys[7:] == list(islice(train.indices(37, 7, 2), 17))
    assert sum(len(k) == 3 for k in keys) == 12
    assert clean.notes == train.notes
    assert torch.equal(train[0][:, :-1], clean[0])
    assert train[0].size(1) == sc.COLUMNS + 1
    checks = audit(cache, context=128)
    assert train.variants_sha == checks["variants_sha256"]
    assert checks["variants"] == len(train)
    assert checks["verified_targets"] == clean.events
    assert checks["verified_notes"] == clean.notes
    for opts in (
        {"transpose": 2},
        {"augment": ("dynamics",)},
        {"references": False},
    ):
        with pytest.raises(ValueError):
            st.load(cache, codec, 128, expand_history=True, **opts)
    cfg = {
        "context": 128,
        "device": "cpu",
        "width": 32,
        "layers": 1,
        "steps": 3,
        "effective": 4,
        "micro": 2,
        "save_every": 1,
        "full_every": 3,
        "expand_history": True,
    }
    a, b = tmp_path / "resume", tmp_path / "normal"
    st.train(a, cache, stop_at=1, **cfg)
    st.train(a, cache, **cfg)
    st.train(b, cache, **cfg)
    full, resumed = (read_checkpoint(path / "last.pt") for path in (b, a))
    assert full["history"] == resumed["history"]
    assert full["run"]["expansion"]["variants_sha256"] == train.variants_sha
    assert full["run"]["expansion"]["expanded_windows"] == 6
    assert full["run"]["expansion"]["extra_targets"] == 0
    for name in full["model"]:
        assert torch.equal(full["model"][name], resumed["model"][name])
    checkpoint(a / "best.pt")
