"""Reproduce the held-out comparison in a dedicated Colab CLI session.

Checkpoint selection and hashes are written locally before the evaluation VM
starts. Supports reconnecting to a launched evaluation without repeating it.
"""

import argparse
import json
import re
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

from colab_compound import HERE, stage, transfer
from colab_train import allocate
from experiments.colab import (
    SCORE,
    download,
    launch,
    remote_script,
    sha,
    stamp,
    verify_source,
)

SOURCES = (
    *SCORE,
    "experiments/__init__.py",
    "experiments/colab.py",
    "experiments/overlap.py",
    "experiments/heldout.py",
    "colab_compound.py",
    "colab_train.py",
    "training_stats.py",
)


def freeze(root, config):
    """Keep the exact evaluation code selected before waiting for a GPU."""
    snapshot = root / "evaluation.zip"
    with zipfile.ZipFile(snapshot, "x", zipfile.ZIP_DEFLATED) as z:
        for src in config["source"]:
            z.write(HERE / src, src)
    verify_source(snapshot, {"sources": config["source"]})
    return snapshot


def stage_models(call, weights, *, expected=None):
    with tempfile.TemporaryDirectory() as work:
        chunks = {}
        for i, path in enumerate(weights):
            name = f"model{i}.pt"
            if expected is not None and sha(path) != expected[i]:
                raise ValueError(f"Selected checkpoint changed before upload: {name}")
            chunks[name] = transfer(call, path, name, Path(work))
            if expected is not None and chunks[name][1] != expected[i]:
                raise ValueError(f"Selected checkpoint changed during upload: {name}")
        code = f"""
import hashlib
from pathlib import Path
assert not Path('/content/progress.log').exists()
for name,(n,digest) in {chunks!r}.items():
    dest=Path('/content')/name
    with dest.open('wb') as out:
        for i in range(n):
            part=Path(f'/content/{{name}}.{{i:03d}}')
            out.write(part.read_bytes())
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
    print(name,'verified')
"""
        call("exec", "--timeout", "120", input=code, timeout=155)


def evaluation_command(names, split, clean, micro):
    return [
        "python",
        "-u",
        "-m",
        "experiments.heldout",
        "--data",
        "lakh.npz",
        "--work",
        "compound",
        "--device",
        "cuda",
        "--micro",
        str(micro),
        "--split",
        split,
        "--out",
        "results.json",
        "--names",
        *names,
        "--weights",
        *[f"model{i}.pt" for i in range(len(names))],
        *(["--clean-baseline"] if clean else []),
    ]


def monitor(call, root, config, interval=20):
    shown = failures = 0
    start = time.monotonic()
    log = root / "progress.log"
    while True:
        try:
            download(call, "progress.log", log)
            data = log.read_text(errors="replace")
            if len(data) > shown:
                start = time.monotonic()
                print(data[shown:], end="", flush=True)
                shown = len(data)
            if re.search(r"^Exit=[1-9]", data, re.MULTILINE):
                raise RuntimeError("Held-out evaluation failed. Check progress.log.")
            success = f"Evaluation complete {config['split']} {len(config['weights'])}"
            if success in data and "Exit=0" in data:
                download(call, "results.json", root / "results.json")
                verify(config, json.loads((root / "results.json").read_text()))
                return
            failures = 0
        except subprocess.SubprocessError:
            failures += 1
            if failures >= 10:
                raise
            print(f"{stamp()} Waiting for Colab log ({failures})", flush=True)
        if time.monotonic() - start > 1200:
            raise RuntimeError("Evaluation log unchanged for 20 minutes")
        time.sleep(interval)


def verify(config, results):
    if (
        config["split"] != results["split"]
        or config["corpus"] != results["corpus"]
        or set(config["weights"]) != set(results["models"])
    ):
        raise ValueError("Evaluation result disagrees with selection")
    for name, digest in config["weights"].items():
        model = results["models"][name]
        if model["weights_sha256"] != digest or model["all"]["notes"] <= 0:
            raise ValueError(f"Unexpected checkpoint or empty result for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--session", help="Dedicated disposable Colab session")
    parser.add_argument("--gpu", choices=("A100", "H100", "G4", "L4"), default="L4")
    parser.add_argument("--peer", action="append", default=[])
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--clean-baseline", action="store_true")
    parser.add_argument("--micro", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "selection.json"
    if args.monitor:
        config = json.loads(manifest.read_text())
        if args.session and args.session != config["session"]:
            parser.error("Choose the session recorded in the selection manifest")
    else:
        if manifest.exists():
            parser.error("Existing evaluation. Use --monitor or a new directory.")
        if (
            not args.names
            or not args.weights
            or len(args.names) != len(args.weights)
            or len(set(args.names)) != len(args.names)
        ):
            parser.error("Provide a distinct name per checkpoint")
        config = {
            "session": args.session or "music-eval-" + uuid.uuid4().hex[:8],
            "weights": {k: sha(path) for k, path in zip(args.names, args.weights)},
            "corpus": sha(HERE / "data/lakh.npz"),
            "source": {k: sha(HERE / k) for k in (*SOURCES, "requirements-colab.txt")},
            "selected": stamp(),
            "split": args.split,
            "command": evaluation_command(
                args.names, args.split, args.clean_baseline, args.micro
            ),
        }
        snapshot = freeze(root, config)
        config["snapshot_sha256"] = sha(snapshot)
        manifest.write_text(json.dumps(config, indent=2))
    session = config["session"]
    print(stamp(), session, config["split"], list(config["weights"]), flush=True)

    def call(command, *args, **kwargs):
        return subprocess.run(
            ["colab", command, "-s", session, *args], text=True, check=True, **kwargs
        )

    if not args.monitor and not args.session:
        allocate(call, args.gpu, 60, 6, peers=args.peer)
    if not args.monitor:
        if sha(snapshot) != config["snapshot_sha256"]:
            raise ValueError("Evaluation snapshot changed")
        if sha(HERE / "data/lakh.npz") != config["corpus"]:
            raise ValueError("Evaluation corpus changed")
        requirements = verify_source(snapshot, {"sources": config["source"]})
        stage(call, HERE / "data/lakh.npz", sources=SOURCES, snapshot=snapshot)
        stage_models(call, args.weights, expected=list(config["weights"].values()))
        job = threading.Thread(
            target=launch,
            args=(call, remote_script(config["command"], requirements)),
            daemon=True,
        )
        job.start()
        time.sleep(12)
    monitor(call, root, config)
    call("stop")
    (root / "completed.json").write_text(
        json.dumps(
            {
                "session": session,
                "end": stamp(),
                "result_sha256": sha(root / "results.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
