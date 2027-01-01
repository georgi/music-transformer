"""Generate development panels and verify portable, registered generation studies."""

import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

from experiments import panel_transfer
from experiments.colab import sha, stamp


def plan_for(config, models):
    p = config["study"]
    if (
        set(p) != {"panel", "batch", "arms"}
        or p["panel"] != "development"
        or type(p["batch"]) is not int
        or not 1 <= p["batch"] <= 16
        or len(p["arms"]) < 2
    ):
        raise ValueError("Expected a batched development panel")
    arms = []
    seen = set()
    for arm in p["arms"]:
        name, sub = arm["name"], arm["folder"]
        if (
            set(arm) != {"name", "folder", "policy"}
            or name not in config["weights"]
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", sub)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            or (name, sub) in seen
            or not isinstance(arm["policy"], dict)
        ):
            raise ValueError("Invalid run name, output folder or sampling options")
        seen.add((name, sub))
        arms.append(
            {
                "folder": name + "/" + sub,
                "weights": name + "/best.pt",
                "step": models[name]["step"],
                "policy": arm["policy"],
            }
        )
    return {"panel": "development", "out": "comparison.json", "arms": arms}


def execute(config, models, device="cuda"):
    """Run the same study CLI used locally. Keep dependencies inside its root."""
    plan = plan_for(config, models)
    root = Path("panels")
    root.mkdir(exist_ok=True)
    for f in ("compound.npz", "train-fingerprints.npz"):
        os.link(Path("../compound") / f, root / f)
    for name in config["weights"]:
        (root / name).mkdir(exist_ok=True)
        path = (
            Path("../compound/best.pt")
            if name == config["candidate"]
            else Path("comparison.pt")
        )
        os.link(path, root / name / "best.pt")
    selected = root / "study.json"
    selected.write_text(json.dumps(plan, indent=2))
    print(stamp(), "Starting paired generations", flush=True)
    panel_transfer.run(
        [
            sys.executable,
            "-u",
            "-m",
            "experiments.study",
            str(selected),
            "--root",
            str(root),
            "--threads",
            "1",
            "--workers",
            "1",
            "--batch",
            str(config["study"]["batch"]),
            "--backbone-device",
            device,
        ],
        root,
    )
    panel_transfer.finish(root, plan)


def validate(z, config, plan):
    if json.loads(z.read("study.json")) != plan:
        raise ValueError("Wrong generation plan")
    lock = json.loads(z.read("study.lock"))
    report = json.loads(z.read("comparison.json"))
    spec = lock["spec"]
    confirmation = "frozen" in config
    expected_panel = "confirmation" if confirmation else "development"
    seeds = list(range(92001, 92065)) if confirmation else list(range(71001, 71033))
    if confirmation and any(spec.get(k) != v for k, v in config["frozen"].items()):
        raise ValueError("Returned study differs from the frozen confirmation")
    if (
        lock != report["registration"]
        or spec["panel"] != expected_panel
        or plan["panel"] != expected_panel
        or spec["threads"] != 1
        or spec["batch"] != config["study"]["batch"]
        or spec["backbone_device"] != "cuda"
        or spec["seeds"] != seeds
        or len(spec["arms"]) != len(plan["arms"])
    ):
        raise ValueError("Different execution settings or seeds in returned panel")
    for expected, record in zip(plan["arms"], spec["arms"], strict=True):
        folder = expected["folder"]
        cfg = json.loads(z.read(folder + "/panel.json"))
        name = folder.split("/")[0]
        if (
            record["weights_sha256"] != config["weights"][name]
            or any(expected[k] != record[k] for k in ("folder", "step", "weights"))
            or any(record["policy"].get(k) != v for k, v in expected["policy"].items())
            or any(
                cfg[k] != record[k]
                for k in ("weights_sha256", "policy", "step", "max_steps")
            )
            or any(
                cfg[k] != spec[k]
                for k in ("seeds", "batch", "backbone_device", "threads", "torch")
            )
        ):
            raise ValueError("Changed model or policy in the generation panel")
        for seed in spec["seeds"]:
            path = folder + "/sample-" + str(seed)
            meta = json.loads(z.read(path + ".json"))
            if (
                meta["seed"] != seed
                or hashlib.sha256(z.read(path + ".score.npz")).hexdigest()
                != meta["score_sha256"]
                or path + ".npz" not in z.namelist()
                or (
                    "midi_notes" in meta
                    and hashlib.sha256(z.read(path + ".mid")).hexdigest()
                    != meta["midi_sha256"]
                )
            ):
                raise ValueError("Unverified generated song")


def publish(folder, config, digest):
    """Download only artifacts, never the duplicate dataset or model weights."""
    archive = folder / "panels.zip"
    if sha(archive) != digest:
        raise ValueError("Panel archive digest mismatch")
    if "frozen" in config:
        plan = config["plan"]
    else:
        plan = plan_for(
            config, json.loads((folder / "validation.json").read_text())["models"]
        )
    root = folder / "panels"
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        allowed = {a["folder"] for a in plan["arms"]}
        if len(set(names)) != len(names):
            raise ValueError("Duplicate panel archive member")
        for name in names:
            path = Path(name)
            if name in (
                "study.json",
                "study.lock",
                "study.sources.zip",
                "comparison.json",
            ):
                continue
            if (
                path.as_posix() != name
                or path.parent.as_posix() not in allowed
                or path.suffix not in (".json", ".log", ".npz", ".mid")
            ):
                raise ValueError("Unexpected panel file")
        validate(z, config, plan)
        for name in names:
            dest = root / name
            data = z.read(name)
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError("Refusing to overwrite an existing panel")
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
    (root / "received.json").write_text(
        json.dumps({"sha256": digest, "end": stamp()}, indent=2)
    )
    print(stamp(), "Verified songs and study in", root, flush=True)
