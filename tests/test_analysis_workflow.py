import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.colab import sha, verify_source
from experiments.colab_eval import (
    SOURCES,
    evaluation_command,
    freeze,
    monitor,
    stage_models,
    verify,
)
from experiments.heldout import field_nll, measure, reference_rows, score_rows
from experiments.metrics import event_metrics
from experiments.overlap import compare, fingerprints, query
from src.compound_model import CompoundModel
from src.music_corpus import tokenizer
from src.score_codec import ScoreCodec
from src.score_model import ScoreModel


@pytest.fixture
def prepared():
    v = tokenizer().vocab
    bar = [[v[k]] + [0] * 5 for k in ("Bar_None", "TimeSig_4/4")]
    for i in range(4):
        bar.append(
            [
                v[name]
                for name in (
                    "MASK_None",
                    f"Position_{i}",
                    "Program_0",
                    f"Pitch_{64 + i}",
                    "Velocity_63",
                    "Duration_0.1.4",
                )
            ]
        )
    return np.array(bar * 8, dtype=np.int16), v


def test_ending_inspection_excludes_stops_and_tracks_the_last_played_bar(prepared):
    from experiments.closure import endings
    from experiments.texture import Grid

    song, vocab = prepared
    grid = Grid(vocab)
    sample = np.tile(song, (3, 1))
    result = endings(sample, grid)
    assert result["tail_loop"] is True and result["middle_loop"] is True
    assert result["last_attack_hold"] == 0.25
    assert result["last_attack_space"] == 3.25
    assert result["last_density_ratio"] == result["last_velocity_ratio"] == 1
    assert all(v is None for v in endings(sample, grid, complete=False).values())
    assert all(v is None for v in endings(sample[:2], grid).values())
    sample[-1, 3] = vocab["Pitch_80"]
    sample[-1, 5] = vocab["Duration_1.0.4"]
    result = endings(np.vstack([sample, sample[:2]]), grid)
    assert not result["tail_loop"] and result["middle_loop"]
    assert result["last_attack_hold"] == 1.0
    assert endings(song[:6], grid)["tail_loop"] is None


def test_ending_loops_require_three_cycles():
    from experiments.closure import repeating_tail

    assert not repeating_tail([{p} for p in range(4)] * 2)
    assert repeating_tail([{p} for p in range(4)] * 3)
    assert not repeating_tail([set() for _ in range(12)])
    assert not repeating_tail([{p} for p in range(5)] * 3)


@pytest.mark.parametrize("rotary", ["token", "clock", "pitch"])
def test_countdown_cache_matches_a_direct_intervention(prepared, rotary):
    from experiments.countdown import measure as countdown
    from experiments.countdown import pair, ticks, variants
    from src import score_codec as sc
    from src.outline import OutlineCodec

    song, vocab = prepared
    codec = OutlineCodec(vocab)
    sample = np.tile(song, (3, 1))
    repeated = next(codec.windows(sample, references=True))
    assert pair(repeated) is None
    raw = next(codec.windows(sample, references=False))
    points = pair(raw)
    start, q = points["final"]
    model = ScoreModel(
        len(codec.meters) - 1, 512, 128, 2, outline=True, rotary=rotary
    ).eval()
    result = countdown(model, raw, start, q, ticks(codec))
    assert result["bar"] == 24 and result["max_error"] < 1e-4
    assert result["observed"] == 0.25
    x = torch.tensor(raw[:q], dtype=torch.long).repeat(2, 1, 1)
    x[1, start:, sc.LEFT] = 17
    a = model.backbone.layers[0].self_attn

    def restore(m, args):
        y = args[0].clone()
        y[1, -1, : a.head_dim] = y[0, -1, : a.head_dim]
        return (y,)

    with torch.inference_mode():
        replay, labels, _ = variants(model, x)
        handle = a.o_proj.register_forward_pre_hook(restore)
        try:
            direct = model.hidden(x)[1, -1]
        finally:
            handle.remove()
        torch.testing.assert_close(direct, replay[labels.index("1.1")])

        def patch_mlp(module, args, output):
            y = output.clone()
            y[1, -1] = y[0, -1]
            return y

        handle = model.backbone.layers[0].mlp.register_forward_hook(patch_mlp)
        try:
            direct = model.hidden(x)[1, -1]
        finally:
            handle.remove()
        torch.testing.assert_close(direct, replay[labels.index("1:mlp")])
        x[1, -1, sc.LEFT] = 1
        torch.testing.assert_close(
            model.hidden(x)[1, -1], replay[labels.index("query")]
        )


def test_bar_exchange_matches_playing_instrument_pairs():
    from experiments.coordination import bar_exchange, coordination

    meter = np.array([4, 4])
    x = np.array([[[1, 0], [1, 0], [1, 0]], [[0, 1], [0, 1], [0, 0]]])
    # The third instrument rests in bar two, so it cannot affect this test.
    assert bar_exchange(x, meter) == (1, 0, 1)
    x[:, 1] = x[::-1, 1]
    assert bar_exchange(x, meter) == (0, 1, 1)
    assert bar_exchange(x, np.array([3, 4])) == (None, None, 0)
    assert bar_exchange(x[[0, 0]], meter) == (1 / 3, 1 / 3, 3)
    y = np.array([0, 0, 1, 1])
    info = coordination(meter, y, np.array([2, -1, 2, -1]), y, y)
    assert info["chroma_gain"] is None and info["onset_gain"] == 1


def test_training_overlap_is_boundary_aware(prepared):
    song, v = prepared
    keys, counts = fingerprints(song, v)
    assert counts.tolist() == [4] * 8
    changed = song.copy()
    changed[changed[:, 0] == v["MASK_None"], 4] = v["Velocity_95"]
    assert fingerprints(changed, v)[0] == keys
    changed[2, 3] = v["Pitch_80"]
    raw = query(enumerate([song, changed]), v, 8)
    report = compare(keys, [8], {"group": raw}, 8)["group"]
    assert report["matching_songs"] == 1 and report["eligible_windows"] == 2
    assert report["records"][0]["matches"] == [[1, 0, 1]]
    assert compare(keys, [4, 4], {"g": raw}, 8)["g"]["matches"] == 0
    assert event_metrics(song, v)["pitched_loop"] > 0.5


@pytest.mark.parametrize("score", [True, False])
def test_heldout_aggregation_is_true_nll(prepared, score):
    song, v = prepared
    songs = [song, song[:36]]
    if score:
        model = ScoreModel(len(ScoreCodec(v).meters) - 1, 32, 32, 1).eval()
        blocks = score_rows(songs, v, 32, True)
    else:
        model = CompoundModel(v, 32, 32, 1, True).eval()
        blocks = reference_rows(songs, v, 32, "ordered")
    result = measure(model, blocks, 2, score=score, excluded=[1])
    assert result["all"]["notes"] == 56 and result["no_exact_overlap"]["notes"] == 32
    assert result["excluded"]["notes"] == 24
    if score:
        for key in ("all", "no_exact_overlap", "excluded"):
            cohort = result[key]
            assert sum(cohort["by_event"].values()) == pytest.approx(
                cohort["bpn"], rel=1e-5
            )
            assert cohort["by_event"]["outline"] == 0
        outlined = ScoreModel(
            len(ScoreCodec(v).meters) - 1, 32, 32, 1, outline=True
        ).eval()
        outlined_result = measure(
            outlined,
            score_rows(songs, v, 32, True, outline=True),
            2,
            score=True,
            excluded=[],
        )
        assert outlined_result["all"]["by_event"]["outline"] > 0
    total = 0
    with torch.inference_mode():
        for _, raw in blocks:
            x = raw[None].long()
            bits, n = field_nll(model, x, score)
            expected, count = model(x)
            assert int(n) == int(count)
            assert float(bits.sum()) == pytest.approx(
                float(expected) / np.log(2), rel=1e-5
            )
            total += float(bits.sum())
    assert result["all"]["bpn"] == pytest.approx(total / 56, rel=1e-5)


def test_cli_digest_and_handoff(tmp_path):
    for src in SOURCES:
        assert Path(src).is_file()
    assert len(SOURCES) == len(set(SOURCES))
    sources = {k: sha(Path(k)) for k in (*SOURCES, "requirements-colab.txt")}
    saved = freeze(tmp_path, {"source": sources})
    assert (
        verify_source(saved, {"sources": sources})
        == Path("requirements-colab.txt").read_text()
    )
    with pytest.raises(FileExistsError):
        freeze(tmp_path, {"source": sources})
    cmd = evaluation_command(["model"], "validation", True, 2)
    assert "model0.pt" in cmd and "--clean-baseline" in cmd
    weights = tmp_path / "test.pt"
    weights.write_bytes(bytes(1024))
    calls = []

    def stage(command, *args, **kw):
        calls.append(command)
        if command == "exec":
            compile(kw["input"], "upload-check", "exec")

    with pytest.raises(ValueError, match="before upload"):
        stage_models(stage, [weights], expected=["different checkpoint"])
    assert not calls
    stage_models(stage, [weights], expected=[sha(weights)])
    assert calls == ["upload", "exec"]
    selection = {
        "corpus": "music",
        "weights": {"foo": "checksum"},
        "split": "validation",
    }
    results = {
        "corpus": "music",
        "models": {"foo": {"weights_sha256": "checksum", "all": {"notes": 321}}},
        "split": "validation",
    }

    def download(command, src, dest, **kwargs):
        Path(dest).write_text(
            json.dumps(results)
            if src.endswith("json")
            else "Evaluation complete validation 1\nExit=0\n"
        )

    monitor(download, tmp_path, selection, interval=0)
    assert json.loads((tmp_path / "results.json").read_text()) == results
    results["models"]["foo"]["weights_sha256"] = "wrong"
    with pytest.raises(ValueError):
        verify(selection, results)


def test_structural_return_requires_active_contrast():
    from experiments.form import sustained

    a = [{(1, 0, q)} for q in (60, 62, 64, 65)]
    b = [{(1, 0, q)} for q in (61, 63, 66, 67)]
    assert sustained(a + b + a) == (0, 4, 8)
    assert sustained(a + [set()] * 4 + a) is None
    assert sustained(a + a[1:] + a[:1] + a) is None
    assert sustained(a * 9) is None
    assert sustained(a + b) is None
    # An unbroken transposition by an octave has the same pitch classes.
    assert sustained(a + [{(1, 0, q + 12)} for q in (60, 62, 64, 65)] + a) is None


def test_sounding_texture_includes_held_pitches(prepared):
    from experiments.texture import Grid

    song, vocab = prepared
    seq = song[:5].copy()
    seq[2:, 3] = [vocab[f"Pitch_{p}"] for p in (60, 64, 67)]
    seq[2:, 5] = vocab["Duration_1.0.4"]
    grid = Grid(vocab)
    stats = grid.summarize(seq)
    assert stats["pitched_duty"] == 6 / 16
    assert stats["polyphonic_duty"] == 4 / 16
    assert stats["semitone_pairs"] == 0
    assert stats["triad_fit"] == 1
    seq[3, 3] = vocab["Pitch_61"]
    assert grid.summarize(seq)["semitone_pairs"] > 0
    assert grid.summarize(seq, complete=False)["analyzed_bars"] == 0
    rests = grid.summarize(np.tile(song[:2], (5, 1)))
    assert rests["longest_rest"] == 5 and rests["pitched_duty"] == 0


def test_comparison_resamples_the_displayed_statistic():
    from experiments.compare import difference, merge
    from experiments.metrics import analyze_panel

    left = {i: {"programs": n, "eos": True} for i, n in enumerate([1, 2, 100])}
    right = {i: {"programs": n, "eos": False} for i, n in enumerate([4, 6, 9])}
    assert difference(left, right, "programs")["median_change"] == 4
    assert difference(left, right, "eos")["mean_change"] == -1
    with pytest.raises(ValueError, match="seeds"):
        difference(left, {0: right[0]}, "programs")
    with pytest.raises(ValueError, match="Different definitions"):
        merge([analyze_panel(left.items()), analyze_panel(right.items())])


def test_stage_verifies_and_uses_recorded_source(tmp_path):
    import zipfile

    from colab_compound import stage
    from experiments.colab import sha, verify_source

    snapshot = tmp_path / "source.zip"
    code = tmp_path / "model.py"
    code.write_text("version = 1")
    deps = tmp_path / "requirements-colab.txt"
    deps.write_text("numpy==2.0.0\n")
    corpus = tmp_path / "input.npz"
    corpus.write_bytes(b"fixture")
    manifest = {"sources": {p.name: sha(p) for p in (code, deps)}}
    with zipfile.ZipFile(snapshot, "w") as archive:
        for path in (code, deps):
            archive.write(path, path.name)
    code.write_text("version = 2")
    assert verify_source(snapshot, manifest) == deps.read_text()
    uploaded = []

    def call(command, *args, **kwargs):
        if command == "upload" and args[1] == "content/code.zip":
            with zipfile.ZipFile(args[0]) as z:
                uploaded.append(z.read("model.py"))

    stage(call, corpus, sources=(code.name,), snapshot=snapshot)
    assert uploaded == [b"version = 1"]
    manifest["sources"][code.name] = sha(code)
    with pytest.raises(ValueError, match="differs"):
        verify_source(snapshot, manifest)
