"""One reproducible, paired experiment on frozen score checkpoints.

A JSON plan specifies the seed panel, output file and ordered list of arms.
The first arm is the control. Freeze digests before generation. A second
invocation with the same plan verifies completed seeds and resumes the rest.
Each process owns one folder. No service, scheduled task or GPU is started.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from experiments.colab import sha, stamp
from experiments.compare import read, write
from experiments.panel import SEEDS
from experiments.score_panel import SAMPLER, verify_sample
from src.pretraining import read_checkpoint
from src.score_sampling import Policy

MODULES = (
    "compare",
    "arrangement",
    "metrics",
    "coordination",
    "closure",
    "articulation",
    "variation",
    "echo",
    "pulse",
    "phrase_plan",
    "feedback",
    "texture",
    "overlap",
    "form",
    "intervals",
    "cues",
)


def local(root, name):
    """Treat experiment names as paths inside the research directory."""
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Expected a relative research path, got {name!r}")
    path = root / name
    if (
        not path.resolve().is_relative_to(root.resolve())
        or path.resolve() == root.resolve()
    ):
        raise ValueError(f"Invalid research path {name!r}")
    return path


def specification(
    plan, root, threads, *, batch=1, backbone_device="cpu", code=Path(".")
):
    if set(plan) != {"panel", "out", "arms"} or plan["panel"] not in SEEDS:
        raise ValueError("Supply panel, out and arms")
    if len(plan["arms"]) < 2 or threads < 1:
        raise ValueError("Need a control, a treatment and positive thread count")
    if batch < 1 or backbone_device not in {"cpu", "cuda"}:
        raise ValueError("Use a positive batch size and a supported backbone device")
    dest = local(root, plan["out"])
    if dest.suffix != ".json":
        raise ValueError("Expected a JSON report")
    sources = [
        *SAMPLER,
        "src/event_data.py",
        "src/pretraining.py",
        "song_structure.py",
        "colab_train.py",
        "colab_compound.py",
        "training_stats.py",
        "experiments/__init__.py",
        "experiments/colab.py",
        "experiments/capture.py",
        "experiments/study.py",
        *(f"experiments/{m}.py" for m in MODULES),
    ]
    spec = {
        "panel": plan["panel"],
        "seeds": SEEDS[plan["panel"]],
        "out": plan["out"],
        "sources": {s: sha(code / s) for s in sources},
        "corpus": sha(root / "compound.npz"),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "packages": {
            k: version(k) for k in ("numpy", "transformers", "miditok", "symusic")
        },
        "threads": threads,
        "batch": batch,
        "backbone_device": backbone_device,
        "arms": [],
    }
    if backbone_device == "cuda":
        spec.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    with np.load(root / "compound.npz", allow_pickle=False) as data:
        expected = str(data["source_sha256"])
    folders, checkpoints = set(), {}
    for arm in plan["arms"]:
        if set(arm) - {"folder", "weights", "step", "policy"}:
            raise ValueError("Unknown arm option")
        folder, weights = (local(root, arm[k]) for k in ("folder", "weights"))
        if folder.resolve() in folders or dest.is_relative_to(folder):
            raise ValueError("Choose distinct output directories")
        folders.add(folder.resolve())
        if weights not in checkpoints:
            digest = sha(weights)
            state = read_checkpoint(weights)
            if sha(weights) != digest:
                raise ValueError(
                    "Use checkpoints that are stable throughout the experiment"
                )
            run = state["run"]
            if run.get("architecture") != "score":
                raise ValueError("Use score checkpoints")
            checkpoints[weights] = (
                state["step"],
                digest,
                bool(run.get("outline")),
                bool(run.get("passage")),
                run["references"],
                run["digest"],
                state["spec"]["context"],
            )
            del state
        step, digest, outline, passage, refs, corpus, limit = checkpoints[weights]
        if corpus != expected:
            raise ValueError(f"{weights} used a different corpus")
        if step != arm["step"]:
            raise ValueError(f"Expected step {arm['step']}, found {step}")
        policy = Policy(**{"references": refs, **arm.get("policy", {})})
        if (
            (policy.alignment_bias and not (outline or passage))
            or (policy.passage_bias and not (passage and policy.references))
            or (policy.references and not refs)
        ):
            raise ValueError("Policy and checkpoint are incompatible")
        spec["arms"].append(
            {
                **arm,
                "outline": outline,
                **({"passage": True} if passage else {}),
                "max_steps": limit,
                "weights_sha256": digest,
                "policy": asdict(policy),
            }
        )
    return spec


def snapshot(plan_path, spec, work):
    """Run each subprocess from the registered sources, even during edits.

    Only stage the exact paths and bytes that match the current registration.
    Keep the zip next to the lock for later reproduction from a clean directory.
    """
    archive = plan_path.with_suffix(".sources.zip")
    sources = spec["sources"]
    if not archive.exists():
        with ZipFile(archive, "x", ZIP_DEFLATED) as z:
            for name in sources:
                z.write(name, name)
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(sources):
            raise ValueError(f"Unexpected study source files in {archive}")
        for name, digest in sources.items():
            buf = z.read(name)
            if hashlib.sha256(buf).hexdigest() != digest:
                raise ValueError(f"Study source changed in {archive}: {name}")
            dest = local(work, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(buf)


def lock(plan_path, spec, root):
    key = plan_path.with_suffix(".lock")
    if key.exists():
        saved = read(key)
        if saved["spec"] != spec:
            raise ValueError(f"The experiment changed after registration in {key}")
        return saved
    # Never label previously sampled music a fresh preregistered comparison.
    occupied = [local(root, a["folder"]) for a in spec["arms"]]
    if (
        any(p.exists() and (not p.is_dir() or any(p.iterdir())) for p in occupied)
        or local(root, spec["out"]).exists()
    ):
        raise ValueError("Use new folders and report path for a fresh study")
    saved = {"registered": stamp(), "spec": spec}
    with key.open("x") as f:
        json.dump(saved, f, indent=2, allow_nan=False)
    return saved


def command(root, spec, arm):
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "experiments.score_panel",
        "--weights",
        str(local(root, arm["weights"])),
        "--out",
        str(local(root, arm["folder"])),
        "--panel",
        spec["panel"],
        "--threads",
        str(spec["threads"]),
        "--batch",
        str(spec["batch"]),
        "--backbone-device",
        spec["backbone_device"],
    ]
    for key, value in arm["policy"].items():
        if key == "references":
            if not value:
                cmd.append("--no-copy")
        elif value is not None:
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
    return cmd


def verify_arm(root, spec, arm):
    path = local(root, arm["folder"])
    cfg = read(path / "panel.json")
    # Historical single-stream CPU panels don't include execution metadata.
    cfg.setdefault("batch", 1)
    cfg.setdefault("backbone_device", "cpu")
    expected = {
        "architecture": "score",
        "trace": True,
        "capture": 0,
        **{k: arm[k] for k in ("weights_sha256", "policy", "step", "max_steps")},
        **{
            k: spec[k]
            for k in (
                "torch",
                "threads",
                "seeds",
                "batch",
                "backbone_device",
                "gpu",
                "cuda",
            )
            if k in spec
        },
        "sampler": {p: spec["sources"][p] for p in SAMPLER},
    }
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Panel differs from locked plan at {path}")
    for seed in spec["seeds"]:
        verify_sample(path / f"sample-{seed}", seed)


def report(root, saved, work):
    spec = saved["spec"]
    for arm in spec["arms"]:
        verify_arm(root, spec, arm)
    groups = [local(root, a["folder"]) for a in spec["arms"]]
    cache = root / "compound.npz"

    def run(module, *flags, folders=groups):
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "experiments." + module,
                "--cache",
                cache,
                *folders,
                *flags,
            ],
            cwd=work,
            check=True,
        )

    for module in ("feedback", "intervals", "articulation", "variation", "pulse"):
        run(module)
    guided = [g for g, a in zip(groups, spec["arms"], strict=True) if a["outline"]]
    if guided:
        run("phrase_plan", folders=guided)
        run("echo", folders=guided)
    run("overlap", "--index", root / "train-fingerprints.npz")
    output = local(root, spec["out"])
    tmp = output.with_suffix(".pending")
    run("compare", "--out", tmp, "--names", *[a["folder"] for a in spec["arms"]])
    results = read(tmp)
    for arm in spec["arms"]:
        verify_arm(root, spec, arm)
        if sha(local(root, arm["weights"])) != arm["weights_sha256"]:
            raise ValueError("Checkpoint changed during analysis")
    results["registration"] = saved
    write(output, results)
    tmp.unlink()
    print("Verified", output, flush=True)


def replay(args):
    """Re-enter the registered code so data and all settings get checked again."""
    plan = args.plan.resolve()
    if not plan.with_suffix(".sources.zip").is_file():
        raise ValueError("This study has no saved source archive")
    registered = read(plan.with_suffix(".lock"))["spec"]
    with TemporaryDirectory(prefix="replay-score-study-") as tmp:
        work = Path(tmp)
        snapshot(plan, registered, work)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "experiments.study",
            str(plan),
            "--root",
            str(args.root.resolve()),
            "--workers",
            str(args.workers),
            "--threads",
            str(registered["threads"]),
        ]
        if "batch" in registered:
            cmd.extend(["--batch", str(registered["batch"])])
            cmd.extend(["--backbone-device", registered["backbone_device"]])
        if args.report:
            cmd.append("--report")
        elif args.prepare:
            cmd.append("--prepare")
        subprocess.run(cmd, cwd=work, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--batch", type=int, default=1, help="Songs per transformer batch"
    )
    parser.add_argument("--backbone-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--from-snapshot",
        action="store_true",
        help="Use this study's saved code and thread count, checking every digest",
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--prepare", action="store_true", help="Register only")
    stage.add_argument(
        "--report", action="store_true", help="Require completed samples"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.root = args.root.resolve()
    if args.from_snapshot:
        return replay(args)
    plan = read(args.plan)
    spec = specification(
        plan,
        args.root,
        args.threads,
        batch=args.batch,
        backbone_device=args.backbone_device,
    )
    saved = lock(args.plan, spec, args.root)
    print("Locked", saved["registered"], args.plan.with_suffix(".lock"), flush=True)
    with TemporaryDirectory(prefix="score-study-") as tmp:
        work = Path(tmp)
        snapshot(args.plan, spec, work)
        if not args.prepare:
            run_study(args, spec, saved, work)


def run_study(args, spec, saved, work):
    if not args.report:

        def execute(arm):
            folder = local(args.root, arm["folder"])
            folder.mkdir(parents=True, exist_ok=True)
            print("Generating", folder, flush=True)
            with (folder / "generation.log").open("a") as out:
                subprocess.run(
                    command(args.root, spec, arm),
                    cwd=work,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print("Generated", folder, flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(execute, spec["arms"]))
    if (
        specification(
            read(args.plan),
            args.root,
            args.threads,
            batch=args.batch,
            backbone_device=args.backbone_device,
            code=work,
        )
        != spec
    ):
        raise ValueError("Study changed during sampling")
    report(args.root, saved, work)


if __name__ == "__main__":
    main()
