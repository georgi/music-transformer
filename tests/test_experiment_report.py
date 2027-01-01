import hashlib
import json

import numpy as np
import pytest

from experiments.activation_report import handoff_data, handoff_follow, notation_data
from experiments.metrics import entrances
from experiments.repeat_path import name, summarize
from experiments.report import likelihood, paired_bits, series


def test_handoff_report_checks_the_replayed_cue_and_selected_head(tmp_path):
    p = tmp_path / "score"
    p.mkdir()
    common = {"weights": "toy", "step": 300, "version": 1}
    old = p / "distant-note.json"
    old.write_text(json.dumps({**common, "summary": {"selected": "1.1"}}))
    values = {
        "original": 0.5,
        "edited": 0.3,
        "drop": 0.2,
        "key_gain": 0.02,
        "gain": 0.13,
        "attention": 0.19,
        "lag": 8,
    }
    s = {"means": [values] * 5, "count": 1}
    t = {"delta": 1, "digest": "before", "path": [values] * 5}
    entry = p / "answer-entry.json"
    report = {
        **common,
        "summary": s,
        "trials": {"34-other": t},
        "head": "1.1",
        "max_error": 1e-6,
        "prior": hashlib.sha256(old.read_bytes()).hexdigest(),
    }
    entry.write_text(json.dumps(report))
    [a] = handoff_data(tmp_path)
    assert (
        a["examples"] == [["34-other", 8, 0.2, 0.2, 0.2, 0.2, 0.2]]
        and a["middle"] is None
    )
    change = {
        **common,
        "head": "1.1",
        "max_error": 1e-6,
        "prior": hashlib.sha256(entry.read_bytes()).hexdigest(),
        "trials": {"34-other": {"original": values, "up": values, "down": values}},
        "summary": {k: {"intact": x, "altered": x} for k, x in values.items()},
    }
    middle = p / "answer-middle.json"
    middle.write_text(json.dumps(change))
    assert handoff_data(tmp_path)[0]["middle"] == change["summary"]
    path = p / "answer-paths.json"
    channels = ["head_value", "other_values", "source_keys", "elsewhere"]
    effects = [0.13, 0.02, 0.01, 0.04]
    prob = [
        0.3 + sum(x for j, x in enumerate(effects) if i & (1 << j)) for i in range(16)
    ]
    paths = {
        **change,
        "channels": channels,
        "trials": {"34-other": {"probs": prob}},
        "summary": {
            k: {"n": 1, "mean_change": effects[i]} for i, k in enumerate(channels)
        },
    }
    path.write_text(json.dumps(paths))
    np.testing.assert_allclose(handoff_data(tmp_path)[0]["paths"]["shares"], effects)
    prob[7] = 0.8
    path.write_text(json.dumps(paths))
    with pytest.raises(ValueError, match="contribution"):
        handoff_data(tmp_path)
    prob[1] = 0.8
    path.write_text(json.dumps(paths))
    with pytest.raises(ValueError, match="single-value"):
        handoff_data(tmp_path)
    path.unlink()
    change["summary"]["gain"]["altered"] = 0.42
    middle.write_text(json.dumps(change))
    with pytest.raises(ValueError, match="middle notes"):
        handoff_data(tmp_path)
    entry.write_text(json.dumps(dict(report, head="1.2")))
    with pytest.raises(ValueError, match="head"):
        handoff_data(tmp_path)


def test_sixth_attack_checks_original_pair_and_joint_event(tmp_path):
    entry = tmp_path / "answer-entry.json"
    report = {"head": "1.1", "weights": "toy", "trials": {"a": {}, "b": {}}}
    entry.write_text(json.dumps(report))
    path = tmp_path / "answer-heads.json"
    identity = {"weights": "toy", "first": "1.1", "second": "1.2"}
    heads = {
        **identity,
        "prior": hashlib.sha256(entry.read_bytes()).hexdigest(),
        "trials": {"a": {"intact": 0.6, "edited": 0.3, "pair": 0.2}, "b": {}},
    }
    path.write_text(json.dumps(heads))
    sample = {
        k: {"fifth": p, "both": p / 2, "sixth": 0.4, "given_original": 0.5}
        for k, p in (("intact", 0.6), ("edited", 0.3), ("restored", 0.5))
    }
    branch = tmp_path / "answer-follow.json"
    result = {
        **identity,
        "version": 1,
        "n": 1,
        "total": 2,
        "prior": hashlib.sha256(path.read_bytes()).hexdigest(),
        "trials": {"a": sample, "b": None},
        "summary": {
            **sample,
            "restored_minus_edited": {
                k: {"n": 1, "mean_change": delta}
                for k, delta in (("fifth", 0.2), ("both", 0.1), ("sixth", 0.0))
            },
        },
    }
    branch.write_text(json.dumps(result))
    assert handoff_follow(entry, report)["n"] == 1
    result["trials"]["a"]["restored"]["both"] = 0.41
    branch.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="joint probability"):
        handoff_follow(entry, report)
    result["first"] = "3.1"
    branch.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="sixth-attack"):
        handoff_follow(entry, report)


def test_notation_report_rejects_mixed_endpoints_and_bad_means(tmp_path):
    folder = tmp_path / "score"
    folder.mkdir()
    state = {
        "step": 87,
        "weights": "toy",
        "trials": {str(i): {"digest": str(i), "first": i} for i in range(64)},
    }
    src = folder / "expansion.json"
    src.write_text(json.dumps(state))
    data = {
        name(i): {"reuse": i / 10, "distant": i / 20, "bits": 2, "brier": 0.1}
        for i in range(8)
    }
    trials = {key: data for key in state["trials"]}
    payload = {
        "weights": "toy",
        "probe": hashlib.sha256(src.read_bytes()).hexdigest(),
        "max_error": 0,
        "trials": trials,
        "summary": summarize(trials),
    }
    report = folder / "repeat-path.json"
    report.write_text(json.dumps(payload))
    [item] = notation_data(tmp_path)
    assert item["details"][5][2][6] == 0.6
    assert item["statistics"]["distant"]["means"][3] == pytest.approx(0.15)
    payload["trials"]["11"][name(0)]["reuse"] = 0.25
    report.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="probabilities"):
        notation_data(tmp_path)
    src.write_text(json.dumps({**state, "step": 88}))
    with pytest.raises(ValueError, match="incomplete"):
        notation_data(tmp_path)


def test_report_uses_full_checks_only(tmp_path):
    p = tmp_path / "compound.jsonl"
    rows = [
        {"step": 25, "train_loss": 1.0, "epoch": 0.1},
        {"step": 25, "validation_loss": 0.5, "full": False},
        {"step": 50, "train_loss": 1.0, "epoch": 0.2},
        {"step": 50, "validation_loss": 1.1, "full": True},
        {"step": 75, "train_loss": 0.99, "epoch": 0.3},
        {"step": 75, "validation_loss": 1.2, "full": True},
    ]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = series(p, 100)
    assert result["steps"] == 75
    assert result["best"] == [50, 0.2, 1.1]
    assert len(result["curve"]) == 2


def test_drum_stretches_require_complete_consecutive_bars():
    bars = np.arange(16)
    drum = np.zeros(16, bool)
    assert entrances(bars, drum, 16, True)["drum_only_16"]
    assert not entrances(bars, drum, 16, False)["drum_only_16"]
    assert entrances(bars, drum, 16, True)["no_pitch_16"]
    # A rest or a simultaneous pitched onset interrupts the run.
    gap = np.where(bars < 8, bars, bars + 1)
    assert entrances(gap, drum, 17, True)["longest_drum_only"] == 8
    result = entrances(np.r_[bars, 5], np.r_[drum, True], 16, True)
    assert result["longest_drum_only"] == 10
    assert result["first_pitched_bar"] == 6 and not result["no_pitch_16"]
    assert entrances(bars[:0], drum[:0], 0, False)["first_pitched_bar"] is None


def test_paired_bits_reweights_each_replicate():
    notes = np.array([4, 12])
    bits = notes * 2.0
    effect = paired_bits(bits, bits + [4, -12], notes)
    assert effect == {"change": -0.5, "low": -1.0, "high": 1.0}
    assert paired_bits(bits, bits, notes)["high"] == 0


def test_likelihood_joins_only_same_cleaned_songs(tmp_path):
    def generate(name, counts, loss):
        fields = {"songs": 3, "notes": sum(counts), "bpn": loss, "fields": [loss]}
        model = {
            "all": fields,
            "no_exact_overlap": {**fields, "songs": 2, "notes": sum(counts[1:])},
            "fields": ["event"],
            "view": "unique",
            "step": 3,
            "per_song": {"bits": [n * loss for n in counts], "notes": counts},
            "weights_sha256": name,
        }
        p = tmp_path / (name + ".json")
        payload = {
            "models": {name: model},
            "split": "validation",
            "corpus": "a",
            "precision": "fp32",
            "excluded_song_ids": [0],
        }
        p.write_text(json.dumps(payload))
        return p

    control = generate("cleanv2", [1, 2, 3], 2.0)
    arm = generate("ordered", [1, 2, 3], 1.5)
    results = likelihood([control, arm])
    assert results[0]["paired"] is None
    assert results[1]["paired"]["high"] == -0.5
    with pytest.raises(ValueError, match="populations"):
        likelihood([control, generate("swapped", [1, 3, 2], 1.5)])
