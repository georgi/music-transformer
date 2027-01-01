import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from experiments import colab_checks as ck
from experiments.checked_panels import plan_for, validate
from experiments.colab import sha
from experiments.collect_checks import check_control, collect


def selection(plan="score"):
    return {
        "version": ck.VERSION,
        "candidate": "larger",
        "weights": {"base": "a", "larger": "b"},
        "corpus": "digest",
        "checks": plan,
    }


def results(config):
    models = {
        arm: {"weights_sha256": digest, "all": {"notes": 50}, "step": 100}
        for arm, digest in config["weights"].items()
    }
    data = {
        "validation.json": {
            "split": "validation",
            "precision": "fp32",
            "corpus": config["corpus"],
            "sample": None,
            "models": models,
        }
    }
    for k, args in list(ck.tasks(config))[1:]:
        field = "sha256" if args[0] == "score_history" else "weights"
        data[k] = {
            "step": 100,
            "songs": {"0": {}},
            field: config["weights"][k.split("/")[0]],
        }
    return data


@pytest.mark.parametrize("plan", ck.KINDS)
def test_frozen_plan_does_not_open_test_or_retrain(plan, tmp_path):
    config = selection(plan)
    tasks = list(ck.tasks(config))
    for name, args in tasks:
        assert name == args[args.index("--out") + 1]
        assert "test" not in args and "train" not in args[0]
        assert "--device" in args
        if args[0] == "heldout":
            assert args[args.index("--split") + 1] == "validation" and "--fp32" in args
        elif plan == "score" and name.startswith("larger/") and args[0] != "note_path":
            assert args[args.index("--against") + 1] == name.replace("larger/", "base/")
        elif plan == "arranger":
            assert ("--arranger" in args) == name.startswith("larger/")
    p = tmp_path / "overlap"
    p.write_text("{}")
    root = tmp_path / "checks"
    archive = ck.prepare(root, config, p)
    with zipfile.ZipFile(archive) as z:
        assert "experiments/colab_checks.py" in z.namelist()
        assert all("experiments/" + a[0] + ".py" in z.namelist() for _, a in tasks)
    assert ck.prepare(root, config, p) == archive
    with pytest.raises(ValueError):
        ck.prepare(root, dict(config, corpus="changed"), p)
    compile(ck.script(sha(archive), (4, "a")), "launch", "exec")


def test_verify_rejects_mixed_weights_and_unexpected_rows(tmp_path):
    config = selection()
    docs = results(config)
    ck.verify(config, docs)
    docs["larger/distant-context.json"]["sha256"] = "a"
    with pytest.raises(ValueError):
        ck.verify(config, docs)
    docs = results(config)
    docs["larger/entry.json"]["weights"] = "a"
    with pytest.raises(ValueError):
        ck.verify(config, docs)
    docs = results(config)
    docs["validation.json"]["split"] = "test"
    with pytest.raises(ValueError):
        ck.verify(config, docs)
    with pytest.raises(ValueError):
        list(ck.tasks(dict(config, candidate="../bad", weights={"../bad": "a"})))


def test_collect_checked_model_without_overwriting_controls(tmp_path):
    root = tmp_path / "larger"
    folder = root / "checks"
    folder.mkdir(parents=True)
    weights = root / "best.pt"
    weights.write_bytes(b"weights")
    config = selection("validation")
    config["weights"]["larger"] = sha(weights)
    data = results(config)["validation.json"]
    data.update(excluded_song_ids=[], song_ids=[0, 1])
    for arm, bits in (("base", [20, 90]), ("larger", [20, 80])):
        data["models"][arm]["per_song"] = {"notes": [10, 40], "bits": bits}
        for key in ("all", "no_exact_overlap"):
            data["models"][arm][key] = {"notes": 50, "songs": 2, "bpn": sum(bits) / 50}
    old = tmp_path / "base" / "validation.json"
    old.parent.mkdir()
    old.write_text(json.dumps(data))
    with zipfile.ZipFile(folder / "assess.zip", "w") as z:
        z.writestr("selection.json", json.dumps(config))
    with zipfile.ZipFile(folder / "results.zip", "w") as z:
        z.writestr("validation.json", json.dumps(data))
    ck.publish(folder, config, sha(folder / "results.zip"))
    assert collect(root) == config
    assert collect(root) == config
    assert json.loads(old.read_text()) == data
    assert list(json.loads((root / "validation.json").read_text())["models"]) == [
        "larger"
    ]
    assert json.loads((folder / "parity.json").read_text())["change"] == 0
    data["models"]["base"]["per_song"]["bits"] = [19, 91]
    with pytest.raises(ValueError, match="numerical agreement"):
        check_control(json.loads(old.read_text()), data, "base")
    (folder / "validation.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differ"):
        collect(root)
    docs = results(config)
    with zipfile.ZipFile(tmp_path / "results.zip", "w") as z:
        for name, value in docs.items():
            z.writestr(name, json.dumps(value))
        z.writestr("../outside", b"never extract")
    with pytest.raises(ValueError, match="members"):
        ck.publish(tmp_path, config, sha(tmp_path / "results.zip"))


@pytest.mark.parametrize("published,expected", [(False, [2, 5]), (True, [])])
def test_retry_launch_only_before_the_first_log(tmp_path, published, expected):
    attempts, retries = [], []

    def call(command, remote, local, **kwargs):
        assert command == "download" and remote.endswith("progress.log")
        attempts.append(remote)
        if published and len(attempts) == 1:
            Path(local).write_text("")
        else:
            raise subprocess.CalledProcessError(1, ["colab", "download"])

    with pytest.raises(subprocess.CalledProcessError):
        ck.watch(
            call,
            tmp_path,
            "checks-abc",
            selection("validation"),
            interval=0,
            retry_launch=lambda: retries.append(len(attempts)),
        )
    assert len(attempts) == 8 + int(published)
    assert retries == expected


def test_monitor_downloads_only_verified_bundle(tmp_path):
    config = selection("outline")
    documents = results(config)
    (tmp_path / "assess.zip").write_bytes(b"test")
    source = tmp_path / "data.zip"
    with zipfile.ZipFile(source, "w") as z:
        for path, contents in documents.items():
            z.writestr(path, json.dumps(contents))

    def call(command, remote, local, **kwargs):
        assert command == "download" and remote.startswith("content/checks-abc/")
        if remote.endswith("results.zip"):
            Path(local).write_bytes(source.read_bytes())
        else:
            Path(local).write_text(f"Checks complete {sha(source)}\nExit=0\n")

    ck.watch(call, tmp_path, "checks-abc", config, interval=0)
    assert json.loads((tmp_path / "completed.json").read_text())["sha256"] == sha(
        source
    )
    assert (tmp_path / "larger" / "guide.json").is_file()
    (tmp_path / "larger" / "guide.json").write_text("different")
    with pytest.raises(ValueError, match="overwrite"):
        ck.publish(tmp_path, config, sha(source))


def test_generation_archive_verifies_lock_seeds_and_midi(tmp_path):
    config = selection()
    config["study"] = {
        "batch": 8,
        "panel": "development",
        "arms": [
            {"name": arm, "folder": "development", "policy": {}}
            for arm in config["weights"]
        ],
    }
    models = results(config)["validation.json"]["models"]
    plan = plan_for(config, models)
    spec = {
        "panel": "development",
        "threads": 1,
        "backbone_device": "cuda",
        "batch": 8,
        "torch": "2",
        "seeds": list(range(71001, 71033)),
        "arms": [],
    }
    path = tmp_path / "panels.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("study.json", json.dumps(plan))
        for arm in plan["arms"]:
            folder = arm["folder"]
            rec = dict(
                arm,
                weights_sha256=config["weights"][folder.split("/")[0]],
                max_steps=8192,
            )
            spec["arms"].append(rec)
            cfg = {**rec, **{k: v for k, v in spec.items() if k != "arms"}}
            archive.writestr(folder + "/panel.json", json.dumps(cfg))
            for seed in spec["seeds"]:
                f = folder + f"/sample-{seed}"
                raw = str(seed).encode()
                archive.writestr(f + ".npz", b"rows")
                archive.writestr(f + ".mid", raw)
                archive.writestr(f + ".score.npz", raw)
                digest = hashlib.sha256(raw).hexdigest()
                archive.writestr(
                    f + ".json",
                    json.dumps(
                        {
                            "seed": seed,
                            "score_sha256": digest,
                            "midi_sha256": digest,
                            "midi_notes": 1,
                        }
                    ),
                )
        archive.writestr("study.lock", json.dumps({"spec": spec}))
        archive.writestr(
            "comparison.json", json.dumps({"registration": {"spec": spec}})
        )
    with zipfile.ZipFile(path) as z:
        validate(z, config, plan)
        config["weights"]["base"] = "new"
        with pytest.raises(ValueError, match="model"):
            validate(z, config, plan)
    config["study"]["panel"] = "confirmation"
    with pytest.raises(ValueError):
        plan_for(config, models)


def test_reattachment_uses_original_digest_and_no_uploads(tmp_path, monkeypatch):
    root = tmp_path / "larger"
    folder = root / "checks"
    folder.mkdir(parents=True)
    assert ck.reattach(None, root, 12) is None
    (folder / "progress.log").write_text("Running checks")
    (root / "best.pt").write_bytes(b"selected")
    (root / "sync-step").write_text("12")
    (root / "metrics.jsonl").write_text('{"step": 12}\n')
    config = selection("validation")
    config["weights"]["larger"] = sha(root / "best.pt")
    archive = folder / "assess.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("selection.json", json.dumps(config))
    calls = []
    monkeypatch.setattr(ck, "watch", lambda *args: calls.append(args))
    assert ck.reattach(None, root, 12) == "validation"
    assert calls == [(None, folder, "checks-" + sha(archive)[:16], config)]
    with pytest.raises(ValueError, match="disagree"):
        ck.reattach(None, root, 13)
    with pytest.raises(ValueError, match="disagree"):
        ck.reattach(None, root, 12, "outline")
    (root / "best.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="disagree"):
        ck.reattach(None, root, 12)
    assert len(calls) == 1
