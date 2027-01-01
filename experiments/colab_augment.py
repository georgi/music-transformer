"""Freeze, run and recover a paired augmentation screen on one Colab GPU.

Prepare the subset with the project environment before requesting a session.
Launch and monitoring on the host use the standard library and Colab CLI.
"""

import argparse
import json
import re
import subprocess
import threading
import time
import zipfile
from pathlib import Path

from colab_compound import HERE, stage
from colab_train import allocate
from experiments.augmentation_study import select, validate
from experiments.colab import download, launch, remote_script, sha, stamp, verify_source
from experiments.colab_eval import SOURCES as EVAL

SOURCES = (*EVAL, "experiments/augmentation_study.py")
COMMAND = ["python", "-u", "-m", "experiments.augmentation_study"]


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def prepare(root, cache, overlap):
    root.mkdir(exist_ok=True, parents=True)
    data = root / "subset.npz"
    config = select(cache, overlap, data)
    bundle = root / "sources.zip"
    members = [*SOURCES, "requirements-colab.txt"]
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as z:
        for name in members:
            z.write(HERE / name, name)
    manifest = {
        "selected": stamp(),
        "plan": config,
        "subset_sha256": sha(data),
        "bundle_sha256": sha(bundle),
        "sources": {name: sha(HERE / name) for name in members},
        "command": COMMAND,
    }
    verify_source(bundle, manifest)
    put(root / "selection.json", manifest)
    print("Selected", len(config["jobs"]), "runs", manifest["subset_sha256"])


def reports(text):
    pairs = re.findall(
        r"^Pilot result ([a-z0-9_-]+) ([a-f0-9]{64}) ", text, re.MULTILINE
    )
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate run in progress log")
    return dict(pairs)


def recover(call, root, config, found):
    """Make each finished arm durable before the next arm finishes."""
    done = {}
    for name, digest in found.items():
        if name not in config["jobs"]:
            raise ValueError("Unregistered pretraining job")
        folder = root / name
        folder.mkdir(exist_ok=True)
        receipt = folder / "received.json"
        archive = folder / "result.zip"
        if receipt.exists():
            if read(receipt)["sha256"] != digest or not archive.is_file():
                raise ValueError("Pilot receipt conflicts with the remote results")
        else:
            download(call, "pilots/" + name + ".zip", archive)
            result, metrics = validate(config, name, archive, digest)
            (folder / "metrics.jsonl").write_bytes(metrics)
            put(folder / "validation.json", result)
            put(receipt, {"sha256": digest, "end": stamp()})
            print(stamp(), "Verified pilot", name, result["all"]["bpn"], flush=True)
        done[name] = digest
    return done


def verify(root, config, digests):
    if list(digests) != list(config["jobs"]):
        raise ValueError("Missing or reordered results")
    notes = None
    for name, digest in digests.items():
        folder = root / name
        result, metrics = validate(config, name, folder / "result.zip", digest)
        if (
            result != read(folder / "validation.json")
            or metrics != (folder / "metrics.jsonl").read_bytes()
            or read(folder / "received.json")["sha256"] != digest
        ):
            raise ValueError("Pilot artifacts changed")
        if notes is not None and notes != result["per_song"]["notes"]:
            raise ValueError("Validation material changed between arms")
        notes = result["per_song"]["notes"]


def monitor(call, root, config, interval=20):
    shown = failures = 0
    start = time.monotonic()
    log = root / "progress.log"
    while True:
        try:
            download(call, "progress.log", log)
            text = log.read_text(errors="replace")
            if len(text) > shown:
                start = time.monotonic()
                shown = len(text)
            done = recover(call, root, config, reports(text))
            if re.search(r"^Exit=[1-9]", text, re.MULTILINE):
                raise RuntimeError("Pretraining failed, see progress.log")
            if f"Pilots complete {len(config['jobs'])}" in text and "Exit=0" in text:
                verify(root, config, done)
                return done
            failures = 0
        except (subprocess.SubprocessError, zipfile.BadZipFile):
            failures += 1
            if failures >= 12:
                raise
            print(stamp(), "Retrying pilot download", failures, flush=True)
        if time.monotonic() - start > 1200:
            raise RuntimeError("No experiment progress for 20 minutes")
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path("data/research")
    parser.add_argument("--out", type=Path, default=default / "augmentation")
    parser.add_argument("--cache", type=Path, default=default / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=default / "validation-overlap.json"
    )
    parser.add_argument("--gpu", choices=("L4", "A100", "H100", "G4"))
    parser.add_argument(
        "--session", help="Dedicated session. Specify --gpu to request one"
    )
    parser.add_argument("--peer", action="append", default=[])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--monitor", action="store_true")
    args = parser.parse_args()
    root = args.out
    if args.prepare:
        prepare(root, args.cache, args.overlap)
        return
    manifest = read(root / "selection.json")
    selection = sha(root / "selection.json")
    bundle = root / "sources.zip"
    subset = root / "subset.npz"
    if (
        sha(bundle) != manifest["bundle_sha256"]
        or sha(subset) != manifest["subset_sha256"]
        or manifest["command"] != COMMAND
    ):
        raise ValueError("Pilot design changed after selection")
    requirements = verify_source(bundle, manifest)
    config = manifest["plan"]
    complete = root / "completed.json"
    if args.verify:
        saved = read(complete)
        if saved["selection"] != selection:
            raise ValueError("Pilot specification changed")
        verify(root, config, saved["results"])
        print("Verified", len(config["jobs"]), "runs")
        return
    session = args.session
    if not session or not re.fullmatch(r"[a-z0-9-]+", session):
        parser.error("Use a named disposable session")
    started = root / "started.json"
    if complete.exists() or started.exists() != args.monitor:
        parser.error("Use a fresh run or --monitor an unfinished session")
    if args.monitor:
        previous = read(started)
        if previous["session"] != session or previous["selection"] != selection:
            parser.error("Monitor the launched study and session")
    print(stamp(), session, len(config["jobs"]), "pretraining runs", flush=True)

    def call(command, *args, **kwargs):
        return subprocess.run(
            ["colab", command, "-s", session, *args], text=True, check=True, **kwargs
        )

    if not args.monitor:
        if args.gpu:
            allocate(call, args.gpu, 55, 6, peers=args.peer)
        if (
            sha(bundle) != manifest["bundle_sha256"]
            or sha(subset) != manifest["subset_sha256"]
        ):
            raise ValueError("Pilot data changed during allocation")
        stage(call, subset, sources=SOURCES, snapshot=bundle)
        put(started, {"session": session, "selection": selection, "start": stamp()})
        handle = threading.Thread(
            target=launch,
            args=(call, remote_script(COMMAND, requirements)),
            daemon=True,
        )
        handle.start()
        time.sleep(10)
    digests = monitor(call, root, config)
    call("stop")
    put(
        complete,
        {
            "session": session,
            "selection": selection,
            "end": stamp(),
            "results": digests,
        },
    )
    print("Verified pilots and released", session, flush=True)


if __name__ == "__main__":
    main()
