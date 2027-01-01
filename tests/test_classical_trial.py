"""Small checks for paired raw generations and held-out comparisons."""

import json

import numpy as np
import pytest
import torch

from experiments.classical_build import codec, pack
from experiments.classical_compare import (
    curves,
    field_effects,
    paired_memory,
    paired_probability,
    replication,
    verify_backbones,
    verify_gpu,
)
from experiments.classical_continue import prompt
from experiments.classical_intervention import Intervention
from experiments.classical_listen import locations, selections
from experiments.classical_recall import Recall
from experiments.classical_similarity import chroma, paired_gain, similarity
from experiments.classical_timing import diagnostics, paired_bits, timing
from experiments.classical_trial import (
    PANELS,
    REPLICATION,
    describe,
    loops,
    paired,
    piano_dynamics,
    replays,
    summary,
)
from experiments.openscore import sha
from src import classical as cl
from src import score_codec as sc
from src.score_model import ScoreModel


def test_loops_need_three_complete_units_with_music():
    assert loops([None] * 8) == 0
    assert loops([b"a", b"b"] * 2) == 0
    assert loops([b"c"] + [b"a", b"b"] * 3) == 6
    assert loops([b"x"] * 7) == 7
    assert loops([b"a", None, b"b"] * 3) == 9


def test_replays_need_distance_and_match_the_entire_bar():
    assert replays([b"a"] * 8)[0] == 0
    assert replays([b"a", b"b", None] + [None] * 5 + [b"a", b"c"])[0] == 1
    longest, mask = replays([b"a", b"b", None, b"c"] * 3)
    assert longest == 2 and np.flatnonzero(mask).tolist() == [8, 9]
    assert replays([b"a"] * 20)[0] == 10


def test_piano_jumps_group_chords_and_skip_silence_and_other_parts():
    events = np.array(
        [
            [72, 0, 54, 24, 24],
            [72, 0, 62, 24, 48],
            [80, 6, 69, 2, 112],
            [96, 0, 70, 24, 84],
            [108, 0, 71, 24, 48],
            [192, 0, 73, 4, 112],
        ]
    )
    offsets = np.array([72, 72, 80, 0, 12, 0])
    parts = np.zeros((1, sc.COLUMNS), dtype=int)
    parts[0, [sc.PROGRAM, sc.MEASURE, sc.B]] = [2, 2, sc.NEW + 1]
    d = piano_dynamics(events, offsets, np.array([0, 0, 0, 1, 1, 2]), parts)
    assert d == {
        "pairs": 2,
        "rises": 1,
        "falls": 1,
        "downbeats": 1,
        "downbeat_rises": 1,
        "reused": 2,
        "reuse_rises": 1,
    }


def opening(transpose=0, broken=False):
    notes = []
    for bar in range(10):
        pitch = [60, 64, 62, 69, 67, 65, 66, 68] if bar in (0, 8) else [47 + bar]
        for j, k in enumerate(pitch):
            moved = (
                k + (transpose if bar == 8 else 0) + int(bar == 8 and broken and j == 2)
            )
            notes.append((96 * bar + j * 12, 1, moved, 3, 6, bar, j * 12))
    section = pack([(4, 4)] * 10, np.array(notes))
    return section, next(codec().windows(section))


def test_return_starts_and_paired_counts():
    c = codec()
    a, raw = opening()
    b, changed = opening(5)
    x = describe(a, c, raw)
    y = describe(b, c, changed)
    assert x["return_parts"] == [cl.SLOTS[1][1]] == y["return_parts"]
    assert x["any_non_piano"] == int(cl.SLOTS[1][0] != 0)
    assert x["return_at"] == [9] and x["shifted_at"] == [] and y["shifted_at"] == [9]
    assert x["notes"] == y["notes"] and x["distant"] > y["distant"]
    z, broken = opening(0, True)
    baseline = [{"id": 42, "end": "complete", **describe(z, c, broken)}]
    other = [{"id": 42, "end": "complete", **y}]
    assert summary(other)["rates"]["piece_return"] == 1
    assert paired(baseline, other)["difference"]["piece_return"] == [1, 1, 1]
    qwen = paired(baseline, other, candidate="qwen3")
    assert qwen["qwen3_only"] == 1 and "motif_only" not in qwen
    with pytest.raises(ValueError, match="seeds"):
        paired(baseline, [{**other[0], "id": 13}])


def test_continuation_prompt_only_declares_the_opening():
    c = codec()
    music = pack(
        [(4, 4), (3, 4), (2, 4)],
        np.array([[0, 0, 65, 3, 6, 0, 0], [168, 1, 72, 3, 6, 2, 0]]),
    )
    starts = np.flatnonzero(music[:, 0] == c.bar)
    given = music[: starts[2]]
    prefix = prompt(given, c, given=2, length=5)
    assert prefix[1, sc.A] == 5
    assert np.count_nonzero(prefix[:, sc.KIND] == sc.DECLARE) == 1
    assert prefix[-1, sc.KIND] == sc.BAR and prefix[-1, sc.MEASURE] == 3
    bars = prefix[prefix[:, sc.KIND] == sc.BAR, sc.A]
    assert bars[0] != bars[1] == bars[2]
    np.testing.assert_array_equal(c.decode(prefix, partial=True)[:-2], c.prepare(given))
    with pytest.raises(ValueError, match="opening"):
        prompt(music, c, given=2, length=5)


@torch.inference_mode()
def test_head_diagnostics_use_true_bar_markers_and_skip_non_opportunities():
    c = codec()
    model = ScoreModel(
        len(cl.METERS),
        context=256,
        layers=1,
        width=32,
        motif=True,
        positions=cl.POSITIONS,
    ).eval()
    a, raw = opening(5)
    logits = timing(
        model, c, a, raw, model.hidden(torch.from_numpy(raw[:-1]).long()[None])
    )
    result = diagnostics({1: [logits]}, {1: "work"})
    assert result["onset"]["eligible"] == 2
    assert result["onset"]["returns"] == result["shifted"]["returns"] == 1
    assert result["onset"]["movement_auc"][0] == 0.5
    assert result["onset"]["actual"] == 0.5
    assert result["onset"]["expected"] == pytest.approx(0.1)
    empty = diagnostics({2: [np.array([[-1.0, 0.0, 0.0, 0.0]])]}, {2: "no returns"})
    assert empty["onset"]["movement_auc"] is None and empty["onset"]["returns"] == 0


@pytest.mark.parametrize("backbone", ["llama", "qwen3"])
@torch.inference_mode()
def test_reference_diagnostic_reproduces_dense_loss_and_observes_cue(backbone):
    c = codec()
    model = ScoreModel(
        len(cl.METERS),
        context=256,
        layers=1,
        width=128,
        positions=cl.POSITIONS,
        backbone=backbone,
    ).eval()
    section, raw = opening()
    x = torch.from_numpy(raw).long()
    states = model.hidden(x[None, :-1])
    fields = list(model.logits(states, x[None, 1:]))
    ce = torch.nn.functional.cross_entropy(
        fields[sc.B][0], x[1:, sc.B] - 1, reduction="none", ignore_index=-1
    ) / np.log(2)
    bits = float(ce.sum())
    notes = int(x[:, sc.COUNT].sum())
    tracker = Recall(model)
    tracker.collect(c, 9, section, raw, states)
    report = tracker.report({"notes": notes, "fields": {"lag_or_pitch": bits / notes}})
    note = x[1:, sc.KIND] == sc.NOTE
    assert report["pitch_bits_per_note"] == pytest.approx(float(ce[note].sum()) / notes)
    assert report["lag_bits_per_note"] == pytest.approx(float(ce[~note].sum()) / notes)
    assert report["groups"]["no_cue"]["observed"] == 1
    assert report["groups"]["cue"]["observed"] == 0


def test_note_weighted_difference_resamples_entire_work():
    def report(b):
        return {
            "corpus": "a",
            "movements": {
                "a": {"bits": b, "notes": 10, "group": "m"},
                "b": {"bits": 50.0, "notes": 90, "group": "m"},
            },
        }

    out = paired_bits(report(15.0), report(10.0))
    assert out["groups"] == 1 and out["groups_improved"] == 1
    assert out["interval"] == [-0.05, -0.05] and out["difference"] == -0.05
    with pytest.raises(ValueError, match="mismatch"):
        paired_bits(report(10.0), {**report(5.0), "corpus": "different"})


def test_listening_marks_and_seed_selection_are_arm_symmetric():
    a, _ = opening(5)
    starts, hits = locations(a, codec())
    assert len(starts) == 11 and starts[-1] == pytest.approx(24)
    assert len(hits) == 1
    assert (hits[0]["source"], hits[0]["target"], hits[0]["shift"]) == (1, 9, 5)
    assert hits[0]["at"] == pytest.approx([0, 19.2])
    v = chroma(a, codec())
    assert v.shape == (10, 2, 12) and np.allclose(v[8], np.roll(v[0], 5, axis=1))
    empty = [{"id": i, "any_shift": 0, "any_fresh": 0} for i in range(101, 105)]
    other = [{**r, "any_shift": r["id"] < 103, "any_fresh": 1} for r in empty]
    for left, right in ((empty, other), (other, empty)):
        choose = selections({"pieces": {"baseline": left, "motif": right}})
        assert list(choose) == [101, 116, 102, 103]


def test_similarity_rewards_coherent_transpositions_and_controls_for_texture():
    a = np.zeros((12, 2, 12))
    for i, p in enumerate([0, 1, 4, 6]):
        a[i, 0, p] = a[i + 8, 0, p + 3] = 1
    assert similarity(a[:11]) is None
    assert similarity(a)["ordered"] == pytest.approx(1)
    assert similarity(a)["gain"] > 0.2
    mat = np.array(similarity(a, matrix=True))
    assert mat[8, 0] == 1 and (mat >= 0).sum() == 1
    a[11] = np.roll(a[11], 2, axis=1)
    assert similarity(a)["ordered"] < 1
    flat = np.ones_like(a)
    assert similarity(flat)["gain"] == pytest.approx(0)
    assert similarity(np.zeros_like(a)) is None
    g = paired_gain({1: None, 2: {"gain": 0.2}}, {1: {"gain": 9}, 2: {"gain": 0.5}})
    assert g["pairs"] == 1 and g["difference"] == pytest.approx(0.3)


@torch.inference_mode()
def test_local_intervention_changes_only_the_requested_direction():
    c = codec()
    model = ScoreModel(
        len(cl.METERS),
        context=256,
        layers=1,
        width=32,
        motif=True,
        positions=cl.POSITIONS,
    ).eval()
    with pytest.raises(ValueError, match="Untrained"):
        Intervention(model)
    model.motif.head.weight[0, 0] = 0.3
    probe = Intervention(model, controls=4)
    effects = probe.delta @ model.motif.head.weight[0]
    assert effects.tolist() == pytest.approx([0.5, 0, 0, 0, 0])
    assert probe.delta.norm(dim=1).tolist() == pytest.approx([0.5 / 0.3] * 5)
    packed, raw = opening()
    h = model.hidden(torch.from_numpy(raw[:-1]).long()[None])
    original = h.clone()
    a = timing(model, c, packed, raw, h, probe=probe, group="x")
    b = timing(model, c, packed, raw, h)
    assert torch.equal(h, original) and np.array_equal(a, b)
    report = probe.report()
    assert report["actual_onset"]["bars"] == 1
    assert report["actual_onset"]["actual_copy"] == 1
    assert 0 < report["all"]["expected_copy"] < 1
    assert len(report["all"]["control_differences"]) == 4
    assert report["all"]["difference"][0] == pytest.approx(
        report["all"]["up"] - report["all"]["down"]
    )
    # This two-row average is exactly between adjacent float32 values.
    records = np.zeros((2, 12), dtype=np.float32)
    records[:, 5:7] = 0.5
    records[0, 5] = np.nextafter(np.float32(0.5), np.float32(1))
    probe.groups, probe.records = ["x", "x"], [records]
    summary = probe.report()["all"]
    assert summary["up"] - summary["down"] == summary["difference"][0] == 2**-25


def test_exact_paired_test_uses_only_discordant_seeds():
    assert paired_probability(0, 0) == 1
    assert paired_probability(1, 1) == 1
    assert paired_probability(6, 0) == paired_probability(0, 6) == 2 / 64


def test_hidden_history_counts_decisions_and_sounding_notes_separately():
    def example(n, delta):
        counts = dict.fromkeys(
            (
                "old_pitch",
                "recent_pitch",
                "unseen_pitch",
                "lag",
                "remote",
                "local",
                "new",
                "program",
            ),
            0,
        )
        counts.update(bpn=10, pitch=n)
        return {
            "counts": counts,
            "group": "quartet",
            "rows_sha256": str(n),
            "modes": {"full": {"pitch": 2.0}, "attention_16": {"pitch": 2.0 + delta}},
        }

    a = {"a": example(3, 0), "b": example(1, 0.5), "c": example(0, 0)}
    b = {"a": example(3, 1), "b": example(1, 0.5), "c": example(0, 99)}
    result = field_effects(a, b)
    assert set(result) == {"pitch"}
    pitch = result["pitch"]
    assert (pitch["works"], pitch["decisions"]) == (1, 4)
    assert pitch["bits_per_decision"]["difference"] == [0.75] * 3
    assert pitch["contribution_per_note"]["qwen3"] == pytest.approx(3.5 / 30)
    b["c"]["counts"]["bpn"] = 20
    with pytest.raises(ValueError, match="Different passages"):
        field_effects(a, b)


def test_memory_compares_change_from_each_models_own_full_context():
    def sample(full, cropped):
        modes = {
            k: {"bpn": cropped}
            for k in ("attention_32", "attention_16", "no_direct", "no_relay", "all_16")
        }
        modes["full"] = {"bpn": full}
        return {"group": "g", "counts": {}, "rows_sha256": "a", "modes": modes}

    a = {"A": sample(4, 5), "B": sample(2, 3)}
    b = {"A": sample(3, 5), "B": sample(1, 3)}
    result = paired_memory(a, b)
    assert result["works"] == 1 and result["passages"] == 2
    assert result["full"]["difference"] == [-1] * 3
    assert result["attention_16"]["difference"] == [1] * 3
    b["A"]["rows_sha256"] = "b"
    with pytest.raises(ValueError, match="Unpaired"):
        paired_memory(a, b)


def test_backbone_curves_and_selection_reject_unmatched_settings(tmp_path):
    weights = {}
    for arm in ("baseline", "qwen3"):
        folder = tmp_path / ("score-v1" if arm == "baseline" else "qwen3-v1")
        folder.mkdir()
        command = ["python", "-m", "src.score_train", "--seed", "71"]
        variant = {}
        if arm == "qwen3":
            command.extend(["--backbone", "qwen3"])
            variant["backbone"] = arm
        (folder / "run.json").write_text(json.dumps({"command": command}))
        rows = [
            {"step": 1, "lr": 0.0001, "notes": 10, "train_loss": 2.0},
            {"step": 1, "full": True, "validation_loss": 1.5, "validation_notes": 27},
        ]
        log = folder / "metrics.jsonl"
        log.write_text("\n".join(map(json.dumps, rows)))
        path = folder / "best.pt"
        state = {
            "step": 1,
            "full_loss": 1.5,
            "run": {"seed": 71, "digest": "data", "steps": 1, **variant},
            "spec": {"width": 512, **variant},
        }
        torch.save(state, path)
        weights[arm] = sha(path)
        (folder / "completed.json").write_text(
            json.dumps({"best_sha256": weights[arm]})
        )
    result = curves(tmp_path, candidate="qwen3")
    assert result["curve"] == [{"step": 1, "baseline": 1.5, "qwen3": 1.5}]
    result.update(corpus="data", weights=weights)
    verify_backbones(tmp_path, result, 71)
    with pytest.raises(ValueError, match="seed"):
        verify_backbones(tmp_path, result, 37)
    state["spec"]["width"] = 256
    torch.save(state, path)
    weights["qwen3"] = sha(path)
    (folder / "completed.json").write_text(
        json.dumps({"best_sha256": weights["qwen3"]})
    )
    with pytest.raises(ValueError, match="other settings"):
        verify_backbones(tmp_path, result, 71)
    rows[0]["notes"] += 1
    log.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="note counts"):
        curves(tmp_path, candidate="qwen3")


def test_comparison_checks_sampling_sequence_and_hosted_test(tmp_path):
    for arm in ("score-v1", "motif-v1"):
        folder = tmp_path / arm
        folder.mkdir()
        command = ["python", "-m", "src.score_train", "--seed", "37"]
        if arm == "motif-v1":
            command.extend(["--motif-weight", "0.25", "--classical-test"])
        (folder / "run.json").write_text(json.dumps({"command": command}))
        rows = [
            {"step": 1, "lr": 0.0001, "notes": 17, "train_loss": 1.0},
            {
                "step": 1,
                "full": True,
                "validation_loss": 1.1,
                "validation_notes": 27,
                "validation_motif_loss": 0.4,
                "validation_motif_rate": 0.08,
            },
        ]
        log = folder / "metrics.jsonl"
        log.write_text("\n".join(map(json.dumps, rows)))
    assert curves(tmp_path)["weight"] == 0.25
    rows[0]["notes"] += 1
    log.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="note counts"):
        curves(tmp_path)
    (folder / "evaluation").mkdir()
    gpu = {
        "weights": "same",
        "step": 1,
        "notes": 63,
        "corpus": "digest",
        "windows": 2,
        "bits_per_note": 1.1,
        "motif_bars": 10,
        "motif_returns": 1,
    }
    timing_stats = {"eligible": 10, "returns": 1}
    (folder / "progress.log").write_text(
        "Training\n" + json.dumps({"classical_test": gpu})
    )
    assert verify_gpu(folder, {**gpu, "bits_per_note": 1.101}, timing_stats) == gpu
    with pytest.raises(ValueError, match="weights"):
        verify_gpu(folder, {**gpu, "weights": "different"}, timing_stats)
    with pytest.raises(ValueError, match="motif count"):
        verify_gpu(folder, gpu, {**timing_stats, "returns": 2})


def test_replication_checks_selection_without_accessing_test_scores(tmp_path):
    first, count, batch = REPLICATION[48]
    original, m, size = PANELS[48]
    assert first >= original + m and (count, batch) == (m, size)
    for arm in ("score-v1", "motif-v1"):
        folder = tmp_path / arm
        folder.mkdir()
        command = ["python", "-m", "src.score_train", "--seed", "71"]
        if arm == "motif-v1":
            command.extend(["--motif-weight", "0.25"])
        (folder / "run.json").write_text(json.dumps({"command": command}))
        rows = [
            {"step": 1, "lr": 0.0001, "notes": 10, "train_loss": 2.0},
            {
                "step": 1,
                "full": True,
                "validation_loss": 1.5,
                "validation_notes": 27,
                "validation_motif_loss": 0.4,
                "validation_motif_rate": 0.08,
            },
            {
                "step": 2,
                "full": True,
                "validation_loss": 1.6,
                "validation_notes": 27,
                "validation_motif_loss": 0.3,
                "validation_motif_rate": 0.09,
            },
        ]
        (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        path = folder / "best.pt"
        torch.save(
            {"step": 1, "full_loss": 1.5, "run": {"digest": "same"}, "name": arm}, path
        )
        (folder / "completed.json").write_text(json.dumps({"best_sha256": sha(path)}))
    result = replication(tmp_path)
    assert result["validation"]["motif"]["step"] == 1
    assert "test" not in result
    (folder / "completed.json").write_text(json.dumps({"best_sha256": "wrong"}))
    with pytest.raises(ValueError, match="selection"):
        replication(tmp_path)
