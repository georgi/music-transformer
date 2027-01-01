"""Recover a lost generation study on a fresh CLI runtime, using its frozen sources.

This command cannot train a checkpoint or choose seeds, policies or weights.
It consumes an existing verified validation archive and completes its original
development comparison. Supply the name of a dedicated, already allocated VM.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from colab_compound import HERE, transfer
from experiments import checked_panels, panel_transfer
from experiments.colab import download, remote_script, sha, stamp, start_attached


def read(path):
    return json.loads(path.read_text())


def prior_selection(root):
    folder = root / "checks"
    recorded = read(folder / "completed.json")
    config = recorded["selection"]
    data = read(folder / "validation.json")
    if (
        config["candidate"] != root.name
        or recorded["sha256"] != sha(folder / "results.zip")
        or recorded["bundle"] != sha(folder / "assess.zip")
        or "study" not in config
    ):
        raise ValueError("Missing or changed validation archive")
    with zipfile.ZipFile(folder / "assess.zip") as z:
        if config != json.loads(z.read("selection.json")):
            raise ValueError("Wrong validation selection")
    with zipfile.ZipFile(folder / "results.zip") as z:
        if data != json.loads(z.read("validation.json")):
            raise ValueError("Different validation data")
    plan = checked_panels.plan_for(config, data["models"])
    files = {
        "sources.zip": folder / "assess.zip",
        "backup.py": HERE / "experiments/panel_transfer.py",
        "panels/compound.npz": root.parent / "compound.npz",
        "panels/train-fingerprints.npz": root.parent / "train-fingerprints.npz",
    }
    for arm, expected in config["weights"].items():
        weights = root.parent / arm / "best.pt"
        if (
            sha(weights) != expected
            or data["models"][arm]["weights_sha256"] != expected
        ):
            raise ValueError(f"Different weights in {arm}")
        files[f"panels/{arm}/best.pt"] = weights
    training = read(root / "run.json")
    req = "requirements-colab.txt"
    with zipfile.ZipFile(root / f"code-{training['session']}.zip") as z:
        requirements = z.read(req).decode()
    if hashlib.sha256(requirements.encode()).hexdigest() != training["sources"][req]:
        raise ValueError("Training requirements changed")
    return config, plan, files, requirements


def assembly(chunks, plan, batch):
    """Assemble explicitly named shards on an unused runtime. No training code."""
    operation = f"""
from pathlib import Path
import json, sys
from backup import finish, run
root = Path('panels')
plan = json.loads((root / 'study.json').read_text())
run([sys.executable,'-u','-m','experiments.study',str(root/'study.json'),
     '--root',str(root),'--threads','1','--workers','1','--batch','{batch}',
     '--backbone-device','cuda'],root)
finish(root, plan)
"""
    return f"""
from pathlib import Path
import hashlib,zipfile,json,os
root=Path('/content')
os.chdir(root)
assert not (root/'progress.log').exists()
for name,(prefix,count,expected) in {chunks!r}.items():
    dest=root/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    dig=hashlib.sha256()
    with dest.open('wb') as out:
        for i in range(count):
            buf=(root/(prefix+'.'+format(i,'03d'))).read_bytes()
            dig.update(buf)
            out.write(buf)
    assert dig.hexdigest()==expected
    print(name,'verified')
with zipfile.ZipFile('sources.zip') as archive:
    archive.extractall(root)
(root/'panels'/'study.json').write_text(json.dumps({plan!r},indent=2))
(root/'recover.py').write_text({operation!r})
"""


def stage(call, files, checksums, plan, batch):
    chunks = {}
    with tempfile.TemporaryDirectory() as work:
        for i, (name, path) in enumerate(files.items()):
            prefix = f"replay-{i:03d}"
            count, digest = transfer(call, path, prefix, Path(work))
            if digest != checksums[name]:
                raise ValueError(f"Source changed while transferring {path}")
            chunks[name] = (prefix, count, digest)
    code = assembly(chunks, plan, batch)
    for attempt in range(5):
        try:
            call("exec", "--timeout", "120", input=code, timeout=155)
            return
        except subprocess.SubprocessError:
            if attempt == 4:
                raise
            time.sleep(5)


def monitor(call, folder, work, config, plan, interval=20):
    shown = failures = 0
    last = time.monotonic()
    backed = {}
    log = work / "progress.log"
    while True:
        try:
            download(call, "progress.log", log)
            text = log.read_text(errors="replace")
            if len(text) > shown:
                last = time.monotonic()
                print(text[shown:], end="", flush=True)
                shown = len(text)
            if re.search(r"^Exit=[1-9]", text, re.MULTILINE):
                raise RuntimeError("Generation failed. Retaining backed-up songs.")
            if "Exit=0" in text:
                found = re.search(
                    r"^Panels complete ([0-9a-f]{64})$", text, re.MULTILINE
                )
                if not found:
                    raise ValueError("Missing generation archive")
                download(call, "panels.zip", folder / "panels.zip")
                checked_panels.publish(folder, config, found[1])
                panel_transfer.discard_verified_copies(folder, text)
                return found[1]
            panel_transfer.receive(
                call, download, folder, "", text, plan, config["weights"], backed
            )
            failures = 0
        except (subprocess.SubprocessError, zipfile.BadZipFile):
            failures += 1
            if failures >= 12:
                raise
            print(stamp(), "Checking replay connection", failures, flush=True)
        if time.monotonic() - last > 1800:
            raise RuntimeError("No generation progress for 30 minutes")
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    root = args.run
    folder = root / "checks"
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", args.session)
        or (folder / "panels" / "received.json").exists()
        or (args.monitor and args.staged)
        or (root / "completed.json").exists()
    ):
        parser.error(
            "Use a fresh dedicated session and an interrupted generation study"
        )
    config, plan, files, requirements = prior_selection(root)
    work = folder / ("replay-" + args.session)
    work.mkdir(exist_ok=True)
    lock = work / "selection.json"
    frozen = {
        "session": args.session,
        "config": config,
        "plan": plan,
        "files": {k: sha(p) for k, p in files.items()},
    }
    if lock.exists():
        if read(lock) != frozen:
            raise ValueError("Different replay selection")
    elif args.monitor or args.staged:
        parser.error("Missing prior staging record")
    else:
        with lock.open("x") as f:
            json.dump(frozen, f, indent=2)

    def call(command, *argv, **kwargs):
        return subprocess.run(
            ["colab", command, "-s", args.session, *argv],
            text=True,
            check=True,
            **kwargs,
        )

    if not args.monitor:
        if not args.staged:
            stage(call, files, frozen["files"], plan, config["study"]["batch"])
        start_attached(
            call, remote_script(["python", "-u", "recover.py"], requirements)
        )
        time.sleep(12)
    digest = monitor(call, folder, work, config, plan)
    call("stop")
    training = read(root / "run.json")
    record = {
        "session": training["session"],
        "generation_session": args.session,
        "end": stamp(),
        "best_sha256": config["weights"][root.name],
        "weights_only": (root / "weights-only-step").exists(),
        "checks": config["checks"],
        "panels": digest,
    }
    with (root / "completed.json").open("x") as f:
        json.dump(record, f, indent=2)
    print("Recovered study and released", args.session, flush=True)


if __name__ == "__main__":
    main()
