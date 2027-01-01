"""Freeze a shortlist, then play the unused confirmation panel on Colab.

The local freeze requires the training environment but no GPU. Launch from
the same directory using a dedicated CLI runtime. Add --gpu to request a
new one. Resume a lost terminal with --monitor and the same session.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from colab_train import allocate
from experiments import colab_replay, study
from experiments.colab import HERE, remote_script, sha, stamp, start_attached
from experiments.compare import read, write

BACKUP = "experiments/panel_transfer.py"
REQUIREMENTS = "requirements-colab.txt"
DATA = ("compound.npz", "train-fingerprints.npz")


def files(root, out, config):
    return {
        "sources.zip": out / "sources.zip",
        "backup.py": out / "backup.py",
        **{"panels/" + name: study.local(root, name) for name in DATA},
        **{
            "panels/" + name + "/best.pt": study.local(root, name + "/best.pt")
            for name in config["weights"]
        },
    }


def freeze(root, out, plan, batch):
    if (
        plan.get("panel") != "confirmation"
        or plan.get("out") != "comparison.json"
        or type(batch) is not int
        or not 1 <= batch <= 16
    ):
        raise ValueError(
            "Use the confirmation panel, comparison.json and batch 1 to 16"
        )
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new folder for the local selection")
    spec = study.specification(plan, root, 1, batch=batch, code=HERE)
    weights = {}
    settings = set()
    for arm, declared in zip(spec["arms"], plan["arms"], strict=True):
        match = re.fullmatch(r"([a-zA-Z0-9_-]+)/([a-zA-Z0-9_-]+)", arm["folder"])
        if (
            not match
            or arm["weights"] != match[1] + "/best.pt"
            or "policy" not in declared
        ):
            raise ValueError("Specify a policy, model/name folder and model/best.pt")
        name = match[1]
        weights[name] = arm["weights_sha256"]
        settings.add((weights[name], json.dumps(arm["policy"], sort_keys=True)))
    if len(settings) != len(spec["arms"]):
        raise ValueError("Duplicate checkpoint and policy")
    for label in ("python", "torch", "packages"):
        del spec[label]  # The CUDA runtime records its own software versions.
    spec["backbone_device"] = "cuda"
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "study": {"batch": batch},
        "weights": weights,
        "plan": plan,
        "frozen": spec,
    }
    sources = out / "sources.zip"
    with zipfile.ZipFile(sources, "x", zipfile.ZIP_DEFLATED) as z:
        for name in (*spec["sources"], REQUIREMENTS):
            z.write(HERE / name, name)
    check_sources(sources, spec)
    shutil.copyfile(HERE / BACKUP, out / "backup.py")
    digests = {k: sha(p) for k, p in files(root, out, config).items()}
    if digests["panels/compound.npz"] != spec["corpus"] or any(
        digests["panels/" + n + "/best.pt"] != d for n, d in weights.items()
    ):
        raise ValueError("Model or data changed at registration")
    lock = {"registered": stamp(), "config": config, "files": digests}
    with (out / "selection.json").open("x") as f:
        json.dump(lock, f, indent=2, allow_nan=False)
    return lock


def check_sources(path, spec):
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate source")
        for name, digest in spec["sources"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("Different confirmation sources")


def verify_inputs(root, out, lock):
    paths = files(root, out, lock["config"])
    if {k: sha(p) for k, p in paths.items()} != lock["files"]:
        raise ValueError("Different frozen inputs")
    return paths


def verify_received(out, lock):
    folder = out / "panels"
    registration = read(folder / "study.lock")
    report = read(folder / "comparison.json")
    spec = registration["spec"]
    if (
        report["registration"] != registration
        or read(folder / "study.json") != lock["config"]["plan"]
        or any(spec.get(k) != v for k, v in lock["config"]["frozen"].items())
        or read(folder / "received.json")["sha256"] != sha(out / "panels.zip")
    ):
        raise ValueError("The study differs from the original selection")
    check_sources(folder / "study.sources.zip", spec)
    for arm in spec["arms"]:
        study.verify_arm(folder, spec, arm)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int)
    parser.add_argument(
        "--plan", type=Path, help="Freeze a local plan without starting a GPU"
    )
    parser.add_argument("--session", help="Dedicated disposable Colab CLI runtime")
    parser.add_argument(
        "--gpu",
        choices=("L4", "A100", "H100", "G4"),
        help="Allocate this GPU, retrying up to six times",
    )
    parser.add_argument("--peer", action="append", default=[])
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root, out = args.root, args.out
    if args.gpu and (args.verify or args.monitor or args.plan):
        parser.error("Request a GPU only for the initial launch")
    if args.peer and not args.gpu:
        parser.error("Peer names apply only to allocation")
    if args.plan:
        if args.session or args.monitor or args.verify:
            parser.error("Freeze the plan separately, before generation")
        lock = freeze(
            root, out, read(args.plan), args.batch if args.batch is not None else 8
        )
        print("Frozen", lock["registered"], out / "selection.json", flush=True)
        return
    if args.batch is not None:
        parser.error("The batch size was fixed with the plan")
    lock = read(out / "selection.json")
    if args.verify:
        if args.monitor or args.session:
            parser.error("Verification is local")
        verify_received(out, lock)
        print("Verified", out / "panels" / "comparison.json")
        return
    name = args.session
    if (
        not name
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
        or (out / "completed.json").exists()
    ):
        parser.error("Use a dedicated session and an unfinished study")
    config = lock["config"]
    run = out / ("run-" + name)
    launch = {"session": name, "selection": sha(out / "selection.json")}
    if args.monitor:
        if read(run / "launch.json") != launch:
            parser.error("The session or registration changed")
    else:
        if (out / "panels").exists():
            parser.error("Existing results. Verify or reattach to the original runtime")
        paths = verify_inputs(root, out, lock)
        run.mkdir(exist_ok=False)
        write(run / "launch.json", launch)

    def call(command, *argv, **kwargs):
        return subprocess.run(
            ["colab", command, "-s", name, *argv], text=True, check=True, **kwargs
        )

    if not args.monitor:
        if args.gpu:
            allocate(call, args.gpu, 60, 6, peers=args.peer)
        with zipfile.ZipFile(paths["sources.zip"]) as z:
            requirements = z.read(REQUIREMENTS).decode()
        colab_replay.stage(
            call, paths, lock["files"], config["plan"], config["study"]["batch"]
        )
        start_attached(
            call, remote_script(["python", "-u", "recover.py"], requirements)
        )
        time.sleep(12)
    digest = colab_replay.monitor(call, out, run, config, config["plan"])
    verify_received(out, lock)
    call("stop")
    write(out / "completed.json", {**launch, "end": stamp(), "panels": digest})
    print("Verified confirmation and released", name, flush=True)


if __name__ == "__main__":
    main()
