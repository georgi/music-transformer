"""Use the assigned GPU to check a finished checkpoint before releasing the VM.

Run in a separate directory, keeping the completed training code, weights and
metrics immutable. Only validation is available here. Test selection is a
separate, frozen operation in experiments.colab_eval.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from colab_compound import HERE, transfer
from experiments.colab import SCORE, download, sha, stamp

KINDS = ("validation", "score", "outline", "arranger")
VERSION = 1
SOURCES = (
    *SCORE,
    "training_stats.py",
    "colab_compound.py",
    "colab_train.py",
    *(
        p.relative_to(HERE).as_posix()
        for p in sorted((HERE / "experiments").glob("*.py"))
    ),
)


def tasks(config, device="cuda"):
    """Commands and exact outputs. No training or test-set option is accepted."""
    plan = config["checks"]
    names = list(config["weights"])
    candidate = config["candidate"]
    if (
        plan not in KINDS
        or len(names) not in (1, 2)
        or candidate != names[-1]
        or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names)
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("Invalid validation plan")
    weights = {
        name: ("../compound/best.pt" if name == candidate else "comparison.pt")
        for name in names
    }
    out = "validation.json"
    yield (
        out,
        [
            "heldout",
            "--data",
            "../lakh.npz",
            "--work",
            "../compound",
            "--device",
            device,
            "--fp32",
            "--micro",
            "2",
            "--threads",
            "2",
            "--split",
            "validation",
            "--out",
            out,
            "--names",
            *names,
            "--weights",
            *weights.values(),
        ],
    )
    for arm in names:
        common = ["--device", device, "--threads", "2", "--weights", weights[arm]]
        inputs = ["--cache", "../compound/compound.npz", "--overlap", "overlap.json"]
        if plan == "validation":
            continue
        if plan == "outline":
            out = f"{arm}/guide.json"
            yield (
                out,
                [
                    "guide_intervention",
                    *common,
                    *inputs,
                    "--count",
                    "128",
                    "--out",
                    out,
                ],
            )
            continue
        for task, f in (
            ("entry", "entry"),
            ("score_history", "distant-context"),
            ("distant_note", "distant-note"),
        ):
            if plan == "arranger" and task != "entry":
                continue
            out = f"{arm}/{f}.json"
            flags = []
            if plan == "arranger" and arm == candidate:
                flags.append("--arranger")
            if arm != names[0]:
                flags.extend(["--against", f"{names[0]}/{f}.json"])
            yield out, [task, *common, *inputs, *flags, "--count", "128", "--out", out]
        if plan == "score":
            out = f"{arm}/note-path.json"
            yield (
                out,
                [
                    "note_path",
                    *common,
                    "--cache",
                    "../compound/compound.npz",
                    "--probe",
                    f"{arm}/distant-note.json",
                    "--out",
                    out,
                ],
            )


def prepare(folder, config, overlap):
    """Keep the original launch bundle on a reattachment, even if source changed."""
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / "assess.zip"
    if not target.exists():
        tmp = folder / "assess.tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name in SOURCES:
                z.write(HERE / name, name)
            z.write(overlap, "overlap.json")
            z.writestr("selection.json", json.dumps(config, indent=2))
        tmp.replace(target)
    with zipfile.ZipFile(target) as z:
        if json.loads(z.read("selection.json")) != config or z.testzip() is not None:
            raise ValueError("Choose the original post-training validation plan")
    return target


def verify(config, records):
    """Compare every returned file to the selected weights and paired design."""
    if set(records) != {name for name, _ in tasks(config)}:
        raise ValueError("Incomplete post-training check")
    result = records["validation.json"]
    if (
        result["split"] != "validation"
        or result["precision"] != "fp32"
        or result["sample"] is not None
        or result["corpus"] != config["corpus"]
        or set(result["models"]) != set(config["weights"])
    ):
        raise ValueError("Unexpected validation result")
    for arm, digest in config["weights"].items():
        v = result["models"][arm]
        if v["weights_sha256"] != digest or v["all"]["notes"] <= 0:
            raise ValueError("Validation checkpoint mismatch")
        for name, doc in records.items():
            if not name.startswith(arm + "/"):
                continue
            # History records the checkpoint digest as sha256. Keep its saved
            # format compatible with the original CPU experiments.
            field = "sha256" if name.endswith("/distant-context.json") else "weights"
            if doc.get(field) != digest or doc["step"] != v["step"] or not doc["songs"]:
                raise ValueError("Unexpected diagnostic weights or empty output")
            if "paired" in doc and doc["baseline_sha256"] != next(
                iter(config["weights"].values())
            ):
                raise ValueError("Unexpected control checkpoint")


def execute(device="cuda"):
    """Runs on the VM. Subprocess boundaries free GPU caches between analyses."""
    config = json.loads(Path("selection.json").read_text())
    if (
        sha(Path("../lakh.npz")) != config["corpus"]
        or sha(Path("overlap.json")) != config["overlap"]
    ):
        raise ValueError("Validation corpus changed")
    for name, digest in config["weights"].items():
        weights = (
            "../compound/best.pt" if name == config["candidate"] else "comparison.pt"
        )
        if sha(Path(weights)) != digest:
            raise ValueError("Selected weights changed")
    records = {}
    for output, cmd in tasks(config, device):
        print(stamp(), "Evaluating", output, flush=True)
        p = Path(output)
        p.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments." + cmd[0], *cmd[1:]], check=True
        )
        records[output] = json.loads(p.read_text())
    verify(config, records)
    with zipfile.ZipFile("results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in records:
            z.write(name)
    print("Checks complete", sha(Path("results.zip")), flush=True)
    if "study" in config:
        from experiments.checked_panels import execute as panel_run

        panel_run(config, records["validation.json"]["models"], device)


def script(digest, comparison):
    """Exclusive launch guard on the remote. Attach until the actual job ends."""
    return f"""
import hashlib,os,pathlib,subprocess,sys,time,zipfile
P=pathlib.Path
root=P('/content/checks-{digest[:16]}')
bundle=P('/content/assess-{digest[:16]}.zip')
assert hashlib.sha256(bundle.read_bytes()).hexdigest()=={digest!r}
assert 'Exit=0' in P('/content/progress.log').read_text()
root.mkdir(exist_ok=True)
log=root/'progress.log'
if not log.exists():
    with zipfile.ZipFile(bundle) as z:
        z.extractall(root)
    chunks={comparison!r}
    if chunks:
        count,expected=chunks
        dest=root/'comparison.pt'
        with dest.open('wb') as out:
            for i in range(count):
                out.write(P('/content/reference-{digest[:16]}.pt.'+format(i,'03d')).read_bytes())
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==expected
    with log.open('x') as out:
        proc=subprocess.Popen(['bash','-c','USE_TF=0 python -u -m experiments.colab_checks --execute; echo Exit=$?'],cwd=root,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    print('Checking validation on the assigned GPU',proc.pid,flush=True)
    with log.open() as stream:
        while proc.poll() is None:
            print(stream.read(),end='',flush=True)
            time.sleep(5)
        print(stream.read(),end='',flush=True)
"""


def publish(folder, config, digest):
    source = folder / "results.zip"
    if sha(source) != digest:
        raise ValueError("Validation download digest mismatch")
    with zipfile.ZipFile(source) as z:
        names = [name for name, _ in tasks(config)]
        if sorted(z.namelist()) != sorted(names):
            raise ValueError("Unexpected validation archive members")
        verify(config, {k: json.loads(z.read(k)) for k in names})
        for k in names:
            p = folder / k
            p.parent.mkdir(exist_ok=True, parents=True)
            b = z.read(k)
            if p.exists() and p.read_bytes() != b:
                raise ValueError("Refusing to overwrite an unrelated evaluation")
            p.write_bytes(b)
    (folder / "completed.json").write_text(
        json.dumps(
            {
                "end": stamp(),
                "sha256": digest,
                "bundle": sha(folder / "assess.zip"),
                "selection": config,
            },
            indent=2,
        )
    )


def watch(call, folder, remote, config, interval=20, *, retry_launch=None):
    from experiments import panel_transfer
    from experiments.checked_panels import plan_for

    last = time.monotonic()
    offset = failures = 0
    validated = False
    backups = {}
    plan = None
    log = folder / "progress.log"
    while True:
        try:
            download(call, remote + "/progress.log", log)
            # Even an empty log proves the remote process claimed this run.
            retry_launch = None
            text = log.read_text(errors="replace")
            if len(text) > offset:
                last = time.monotonic()
                print(text[offset:], end="", flush=True)
                offset = len(text)
            m = re.search(r"^Checks complete ([0-9a-f]{64})$", text, re.MULTILINE)
            if m and not validated:
                download(call, remote + "/results.zip", folder / "results.zip")
                publish(folder, config, m[1])
                validated = True
                if "study" in config:
                    plan = plan_for(
                        config,
                        json.loads((folder / "validation.json").read_text())["models"],
                    )
                print(stamp(), "Checks verified locally", folder, flush=True)
            if re.search(r"^Exit=[1-9]", text, re.MULTILINE):
                raise RuntimeError(
                    "Validation checks failed. The trained checkpoint is safe."
                )
            if validated and "Exit=0" in text:
                if "study" in config:
                    from experiments.checked_panels import publish as panel_publish

                    found = re.search(
                        r"^Panels complete ([0-9a-f]{64})$", text, re.MULTILINE
                    )
                    if not found:
                        raise ValueError("Missing development panels")
                    download(call, remote + "/panels.zip", folder / "panels.zip")
                    panel_publish(folder, config, found[1])
                    panel_transfer.discard_verified_copies(folder, text)
                return
            if plan is not None:
                try:
                    panel_transfer.receive(
                        call,
                        download,
                        folder,
                        remote,
                        text,
                        plan,
                        config["weights"],
                        backups,
                    )
                except (subprocess.SubprocessError, OSError, zipfile.BadZipFile) as exc:
                    print(
                        stamp(), "Retrying batch backup", type(exc).__name__, flush=True
                    )
            failures = 0
        except (subprocess.SubprocessError, zipfile.BadZipFile):
            failures += 1
            if failures >= 8:
                raise
            print(stamp(), "Waiting for checks", failures, flush=True)
            if failures in (2, 5) and retry_launch and not log.exists():
                retry_launch()
        if time.monotonic() - last > 1800:
            raise RuntimeError("No validation progress in 30 minutes")
        time.sleep(interval)


def reattach(call, root, steps, kind=None):
    """Resume an existing check by digest, without transferring any weights."""
    folder = root / "checks"
    if not (folder / "progress.log").exists():
        return None
    bundle = folder / "assess.zip"
    digest = sha(bundle)
    with zipfile.ZipFile(bundle) as z:
        config = json.loads(z.read("selection.json"))
        if z.testzip() is not None:
            raise ValueError("Invalid saved validation bundle")
    list(tasks(config))
    if (
        config["candidate"] != root.name
        or (kind and kind != config["checks"])
        or config["weights"][root.name] != sha(root / "best.pt")
        or int((root / "sync-step").read_text()) != steps
        or not (root / "metrics.jsonl").is_file()
    ):
        raise ValueError("Check selection and training backup disagree")
    print(stamp(), "Reattaching to validation", config["checks"], flush=True)
    watch(call, folder, "checks-" + digest[:16], config)
    return config["checks"]


def assess(call, root, kind, baseline=None):
    """Called after the final verified training backup, before stopping Colab."""
    folder = root / "checks"
    overlap = HERE / "data/research/validation-overlap.json"
    weights = {}
    if baseline:
        if baseline.parent.name == root.name:
            raise ValueError("Choose two distinct model names")
        weights[baseline.parent.name] = sha(baseline)
    weights[root.name] = sha(root / "best.pt")
    config = {
        "version": VERSION,
        "weights": weights,
        "candidate": root.name,
        "checks": kind,
        "corpus": sha(HERE / "data/lakh.npz"),
        "overlap": sha(overlap),
    }
    list(tasks(config))
    study = root / "check-study.json"
    if study.exists():
        from experiments.checked_panels import plan_for

        config["study"] = json.loads(study.read_text())
        plan_for(config, {k: {"step": 0} for k in weights})
    bundle = prepare(folder, config, overlap)
    digest = sha(bundle)
    remote = "checks-" + digest[:16]
    call("upload", str(bundle), "content/assess-" + digest[:16] + ".zip", timeout=180)
    comparison = None
    if baseline:
        with tempfile.TemporaryDirectory() as work:
            comparison = transfer(
                call, baseline, "reference-" + digest[:16] + ".pt", Path(work)
            )
            if comparison[1] != weights[baseline.parent.name]:
                raise ValueError("Comparison checkpoint changed during transfer")
    command = script(digest, comparison)

    def run():
        try:
            call("exec", "--timeout", "0", input=command)
        except subprocess.SubprocessError:
            print("Check session disconnected. Verifying independent log.", flush=True)

    worker = None

    def launch():
        nonlocal worker
        # A dropped CLI connection can mean the kernel never received the
        # command. Send only the same digest-guarded validation script, never
        # the training script or a second transfer. A remote log is exclusive.
        if worker is not None:
            if worker.is_alive():
                return
            print(stamp(), "Retrying validation launch on the same VM", flush=True)
        worker = threading.Thread(target=run, daemon=True)
        worker.start()

    launch()
    worker.join(timeout=12)
    watch(call, folder, remote, config, retry_launch=launch)
    worker.join(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.parse_args()
    execute()
