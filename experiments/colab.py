"""One CLI-managed Colab experiment per session. Manifest, snapshots and loss curves stay local."""

import argparse
import hashlib
import json
import math
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from colab_compound import HERE, SOURCES, stage
from colab_train import allocate
from training_stats import export

CODE = (*SOURCES, "experiments/__init__.py", "experiments/pretrain.py")
SCORE = (
    *SOURCES,
    "src/classical.py",
    "src/score_codec.py",
    "src/score_answers.py",
    "src/score_augment.py",
    "src/score_arranger.py",
    "src/outline.py",
    "src/score_rotary.py",
    "src/score_pointer.py",
    "src/score_binding.py",
    "src/score_echo.py",
    "src/score_expansion.py",
    "src/score_forecast.py",
    "src/score_motif.py",
    "src/score_onsets.py",
    "src/score_profile.py",
    "src/score_reprise.py",
    "src/score_vertical.py",
    "src/score_model.py",
    "src/score_sampling.py",
    "src/score_supplement.py",
    "src/score_train.py",
)


def sha(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def supplement_info(path, base_digest):
    """Validate the local build receipt before reserving a GPU. No ML imports."""
    report = json.loads(path.with_name("summary.json").read_text())
    meta = report["supplement"]
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != [
            "supplement.npy",
            "train.npy",
            "train_lengths.npy",
            "vocab.npy",
        ]:
            raise ValueError("Only a training-only supplement can be staged")
    if (
        meta["base_sha256"] != base_digest
        or meta["version"] != 1
        or meta["songs"] <= 0
        or meta["songs"] != sum(meta["sources"].values())
        or meta["manifest_sha256"] != sha(path.with_name("manifest.jsonl"))
        or report["file_sha256"] != sha(path)
    ):
        raise ValueError("The additional MIDI and base must match their build receipt")
    return {**meta, "file_sha256": report["file_sha256"]}


def remote_script(command, requirements_text=None):
    if requirements_text is None:
        requirements_text = (HERE / "requirements-colab.txt").read_text()
    requirements = shlex.join(requirements_text.splitlines())
    script = f"""set -e
cd /content
export USE_TF=0
python -m pip install --quiet {requirements}
{shlex.join(command)}
"""
    # 'x' is an exclusive launch guard on the VM. If the CLI connection drops
    # after starting Python, retrying this script cannot launch a second job.
    return f"""
from pathlib import Path
import subprocess,sys,time
script={script!r}
log=Path('/content/progress.log')
with log.open('x') as out:
    previous=Path('/content/compound/compound.jsonl')
    if previous.exists():
        history=previous.read_text()
        (previous.parent/'metrics.jsonl').write_text(history)
        out.write(history)
        out.flush()
    proc=subprocess.Popen(['bash','-c','(\\n'+script+'\\n)\\necho Exit=$?'],stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('Launched process',proc.pid,flush=True)
with log.open() as stream:
    while proc.poll() is None:
        print(stream.read(),end='',flush=True)
        time.sleep(5)
    print(stream.read(),end='',flush=True)
"""


def download(call, remote, target):
    tmp = target.with_name(target.name + ".partial")
    try:
        call(
            "download",
            "content/" + remote,
            str(tmp),
            timeout=90 if remote.endswith("progress.log") else 720,
            capture_output=True,
        )
        if target.suffix in {".pt", ".zip"}:
            with zipfile.ZipFile(tmp) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt download of {remote}")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def sync_metrics(root, data):
    lines = []
    for line in data.splitlines():
        if line.startswith('{"step":') and line.endswith("}"):
            lines.append(line)
    if not lines:
        return
    tmp = root / "metrics.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "compound.jsonl")
    export(root)


def ready_without_log(call):
    """Distinguish a stuck CLI launch from a running job on a staged VM."""
    try:
        found = call("ls", "content/", capture_output=True, timeout=45)
    except subprocess.SubprocessError:
        return False
    names = {line.strip() for line in (found.stdout or "").splitlines()}
    return {"lakh.npz", "compound/", "code.zip"}.issubset(
        names
    ) and "progress.log" not in names


def start_attached(call, script):
    thread = threading.Thread(target=launch, args=(call, script), daemon=True)
    thread.start()
    return thread


def finish_optimizer_backup(root):
    """Release only the temporary recovery file produced by this run."""
    digest = root / ".temporary-last"
    resume = root / "last.pt"
    if not digest.exists():
        return
    if (
        resume.is_file()
        and not resume.is_symlink()
        and sha(resume) == digest.read_text()
    ):
        resume.unlink()
        digest.unlink()
    else:
        print("Temporary backup changed. Leaving it in place.", flush=True)


def monitor(
    call,
    root,
    *,
    steps,
    handle=None,
    interval=30,
    staged_script=None,
    temporary_optimizer=False,
    weights_only=False,
):
    log = root / "progress.log"
    marker = root / "sync-step"
    saved = int(marker.read_text()) if marker.exists() else 0
    shown = failures = 0
    contacted = False
    last_change = time.monotonic()
    while True:
        try:
            download(call, "progress.log", log)
            contacted = True
            data = log.read_text(errors="replace")
            if len(data) > shown:
                if handle is None or not handle.is_alive():
                    print(data[shown:], end="", flush=True)
                shown = len(data)
                last_change = time.monotonic()
                sync_metrics(root, data)
            if re.search(r"^Exit=[1-9]", data, re.MULTILINE):
                raise RuntimeError(
                    "Experiment exited with an error. Inspect progress.log."
                )
            completed = "Exit=0" in data and f"Experiment complete {steps} " in data
            matches = re.findall(r"^Saved step (\d+)$", data, re.MULTILINE)
            current = int(matches[-1]) if matches else 0
            # best.pt first appears at the first full validation. Short
            # diagnostics (steps 250/500/750) only create last.pt.
            if completed or (
                current >= (saved + 3000 if saved else 1000) and current < steps
            ):
                free = shutil.disk_usage(root).free
                if free < 1_000_000_000:
                    raise RuntimeError(
                        f"Local space low ({free} bytes free), pausing checkpoint transfers"
                    )
                if not weights_only and not (temporary_optimizer and completed):
                    download(call, "compound/last.pt", root / "last.pt")
                    if temporary_optimizer:
                        (root / ".temporary-last").write_text(sha(root / "last.pt"))
                download(call, "compound/best.pt", root / "best.pt")
                saved = steps if completed else current
                marker.write_text(str(saved))
                if weights_only:
                    (root / "weights-only-step").write_text(str(saved))
                else:
                    (root / "weights-only-step").unlink(missing_ok=True)
                print(f"{stamp()} Verified checkpoint after step {saved}", flush=True)
            if completed:
                download(call, "compound/metrics.jsonl", root / "metrics.jsonl")
                sync_metrics(root, (root / "metrics.jsonl").read_text())
                return
            if time.monotonic() - last_change > 1200:
                raise RuntimeError("No experiment progress for 20 minutes")
            failures = 0
        except (subprocess.SubprocessError, zipfile.BadZipFile, ValueError) as error:
            failures += 1
            # A CLI exec can hang on a disconnected kernel before it runs a
            # single line. Retry once on the same VM and only before seeing a
            # log. The exclusive open in remote_script guards the race between
            # both execs. A pure monitor reattachment never attempts a launch.
            if (
                staged_script is not None
                and not contacted
                and failures >= 3
                and ready_without_log(call)
            ):
                print(f"{stamp()} Retrying stalled kernel connection", flush=True)
                handle = start_attached(call, staged_script)
                staged_script = None
            if failures >= 12:
                raise
            print(
                f"{stamp()} Download retry {failures} ({type(error).__name__})",
                flush=True,
            )
        time.sleep(interval)


def launch(call, script):
    for attempt in range(4):
        try:
            call("exec", "--timeout", "0", input=script)
            return
        except subprocess.CalledProcessError:
            if attempt == 3:
                break
            print(f"{stamp()} Rechecking remote log before launch retry", flush=True)
            try:
                call("ls", "content/progress.log", timeout=40, capture_output=True)
                return
            except subprocess.SubprocessError:
                time.sleep(8)
    print(
        "Remote launch not confirmed. Waiting for the independent monitor.", flush=True
    )


def plan(args):
    if args.view == "score":
        opts = ["python", "-u", "-m", "src.score_train"]
        if getattr(args, "classical", None):
            opts.extend(("--data", "classical.npz"))
        if getattr(args, "classical_test", False):
            opts.append("--classical-test")
        if getattr(args, "full_every", 1000) != 1000:
            opts.extend(("--full-every", str(args.full_every)))
        for key in (
            "seed",
            "micro",
            "steps",
            "effective",
            "width",
            "layers",
            "lr",
            "transpose",
        ):
            opts.extend(("--" + key, str(getattr(args, key))))
        if getattr(args, "order_batch", None) is not None:
            opts.extend(("--order-batch", str(args.order_batch)))
        if getattr(args, "supplement", None) is not None:
            opts.extend(("--supplement", "compound/supplement.npz"))
        for key in ("parts", "references", "form"):
            if not getattr(args, key):
                opts.append("--no-" + key)
        if getattr(args, "outline", False):
            opts.append("--outline")
        if getattr(args, "vertical", False):
            opts.append("--vertical")
        if getattr(args, "pointer", False):
            opts.append("--pointer")
        if getattr(args, "binding", False):
            opts.append("--binding")
        if getattr(args, "echo", False):
            opts.append("--echo")
        if getattr(args, "profile", False):
            opts.append("--profile")
        if getattr(args, "onsets", False):
            opts.append("--onsets")
        if getattr(args, "reprise", False):
            opts.append("--reprise")
        if getattr(args, "forecast", False):
            opts.append("--forecast")
        if getattr(args, "motif_weight", 0):
            opts.extend(("--motif-weight", str(args.motif_weight)))
        if getattr(args, "passage", False):
            opts.append("--passage")
        if getattr(args, "expand_history", False):
            opts.append("--expand-history")
        if getattr(args, "augment", ()):
            opts.extend(("--augment", *args.augment))
        if getattr(args, "arranger", False):
            opts.append("--arranger")
        if getattr(args, "rotary", "token") != "token":
            opts.extend(("--rotary", args.rotary))
        if getattr(args, "backbone", "llama") != "llama":
            opts.extend(("--backbone", args.backbone))
        return SCORE, opts
    opts = [
        "--view",
        args.view,
        "--first",
        str(args.first),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--micro",
        str(args.micro),
    ]
    return CODE, ["python", "-u", "-m", "experiments.pretrain", *opts]


def verify_source(snapshot, manifest):
    with zipfile.ZipFile(snapshot) as z:
        for name, digest in manifest["sources"].items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(
                    f"Recorded source differs from the run manifest: {name}"
                )
        return z.read("requirements-colab.txt").decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--session", help="Dedicated existing Colab VM, released on success"
    )
    parser.add_argument("--gpu", choices=["A100", "H100", "G4", "L4"], default="A100")
    parser.add_argument(
        "--fallback-gpu",
        choices=["A100", "H100", "G4", "L4"],
        action="append",
        default=[],
        help="Try these alternatives in order on retryable allocation failures, then cycle",
    )
    parser.add_argument(
        "--checks",
        choices=("validation", "score", "outline", "arranger"),
        help="Run validation on this VM after the training backup, before release",
    )
    parser.add_argument(
        "--check-baseline",
        type=Path,
        help="Optional compatible comparison checkpoint for --checks",
    )
    parser.add_argument(
        "--temporary-optimizer",
        action="store_true",
        help="Keep resume backups during pretraining and only the best weights on success",
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Save disk by leaving optimizer states on the VM. Local weights alone cannot resume training.",
    )
    parser.add_argument(
        "--peer",
        action="append",
        default=[],
        help="Name of an already running sibling VM",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=0,
        help="Allocation retry bound, zero for no bound",
    )
    parser.add_argument(
        "--view", choices=["original", "unique", "ordered", "score"], required=True
    )
    parser.add_argument("--first", type=int, default=11000)
    parser.add_argument("--steps", type=int, default=22000)
    parser.add_argument("--micro", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--seed", type=int, default=37)
    score = parser.add_argument_group("Score model only")
    score.add_argument("--effective", type=int, default=8)
    score.add_argument(
        "--classical",
        type=Path,
        help="Use a standalone OpenScore corpus instead of Lakh",
    )
    score.add_argument("--full-every", type=int, default=1000)
    score.add_argument(
        "--classical-test",
        action="store_true",
        help="Evaluate the best classical checkpoint after pretraining",
    )
    score.add_argument(
        "--supplement", type=Path, help="Local train.npz from experiments.more_music"
    )
    score.add_argument("--order-batch", type=int, choices=[1, 2, 4])
    score.add_argument("--width", type=int, default=512)
    score.add_argument("--layers", type=int, default=8)
    score.add_argument("--lr", type=float, default=3e-4)
    score.add_argument("--transpose", type=int, default=0)
    score.add_argument(
        "--motif-weight",
        type=float,
        default=0.0,
        help="Return-onset BCE per eligible classical bar",
    )
    score.add_argument("--outline", action="store_true")
    score.add_argument("--vertical", action="store_true")
    score.add_argument("--pointer", action="store_true")
    score.add_argument("--binding", action="store_true")
    score.add_argument("--echo", action="store_true")
    score.add_argument("--profile", action="store_true")
    score.add_argument("--onsets", action="store_true")
    score.add_argument("--reprise", action="store_true")
    score.add_argument("--forecast", action="store_true")
    score.add_argument("--passage", action="store_true")
    score.add_argument("--expand-history", action="store_true")
    score.add_argument(
        "--augment",
        choices=("answers", "thin", "dynamics", "articulation"),
        nargs="+",
        default=(),
    )
    score.add_argument("--arranger", action="store_true")
    score.add_argument("--rotary", choices=("token", "clock", "pitch"), default="token")
    score.add_argument("--backbone", choices=("llama", "qwen3"), default="llama")
    score.add_argument("--parts", action=argparse.BooleanOptionalAction, default=True)
    score.add_argument(
        "--references", action=argparse.BooleanOptionalAction, default=True
    )
    score.add_argument("--form", action=argparse.BooleanOptionalAction, default=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--monitor", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    root = args.out
    if args.check_baseline and (
        not args.checks
        or not args.check_baseline.is_file()
        or args.check_baseline.parent.name == root.name
    ):
        parser.error("Use --checks with a distinct existing comparison checkpoint")
    if args.checks and not re.fullmatch(r"[a-zA-Z0-9_-]+", root.name):
        parser.error("Choose a simple run directory name for --checks")
    if args.attempts < 0:
        parser.error("Use a nonnegative allocation bound")
    if args.outline and args.view != "score":
        parser.error("--outline requires --view score")
    if args.supplement and args.view != "score":
        parser.error("--supplement requires --view score")
    if args.order_batch and args.view != "score":
        parser.error("--order-batch requires --view score")
    if args.vertical and args.view != "score":
        parser.error("--vertical requires --view score")
    if args.pointer and (args.view != "score" or not args.references):
        parser.error("--pointer requires --view score with references")
    if args.binding and not (args.view == "score" and args.references and args.outline):
        parser.error("--binding requires --view score --outline with references")
    if args.echo and not (args.view == "score" and args.outline):
        parser.error("--echo requires --view score --outline")
    if args.profile and not (args.view == "score" and args.references):
        parser.error("--profile requires --view score with references")
    if args.onsets and args.view != "score":
        parser.error("--onsets requires --view score")
    variants = sum((args.expand_history, args.reprise, args.forecast, args.passage))
    if variants and (
        args.view != "score"
        or not (args.references and args.parts and args.form)
        or variants > 1
        or args.augment
        or args.transpose
        or args.outline
        or args.vertical
        or args.pointer
        or args.profile
        or args.onsets
        or args.arranger
        or args.rotary != "token"
    ):
        parser.error(
            "Use --expand-history, --reprise, --passage or --forecast separately with plain Score"
        )
    if len(set(args.augment)) != len(args.augment):
        parser.error("Choose distinct augmentation modes")
    if args.augment and (args.view != "score" or not args.references or args.arranger):
        parser.error("--augment requires a score player with references")
    if args.arranger and (
        args.view != "score"
        or not args.references
        or args.transpose
        or args.outline
        or args.vertical
        or args.pointer
        or args.profile
        or args.onsets
        or args.rotary != "token"
    ):
        parser.error("--arranger requires plain --view score with references")
    if args.rotary != "token" and args.view != "score":
        parser.error("--rotary clock or pitch requires --view score")
    if args.backbone == "qwen3" and (args.view != "score" or args.rotary != "token"):
        parser.error("--backbone qwen3 requires --view score and --rotary token")
    if args.steps < 1 or (args.view != "score" and not 0 < args.first <= args.steps):
        parser.error("Use positive stage lengths")
    if args.view == "score" and (
        args.effective < 1
        or args.micro < 1
        or args.effective % args.micro
        or not 0 <= args.transpose <= 12
        or args.width < 2
        or args.width % 2
        or (args.width > 64 and args.width % 64)
        or args.layers < 1
        or args.lr <= 0
    ):
        parser.error("Invalid score architecture or training schedule")
    if (args.monitor or args.staged) and not args.session:
        parser.error(
            "Specify an existing session for monitoring or starting staged code"
        )
    if args.resume and (root / "weights-only-step").exists():
        parser.error(
            "The latest download contains weights only. Reattach to the live VM with --monitor."
        )
    if args.resume and not all(
        (root / f).is_file() for f in ("last.pt", "best.pt", "compound.jsonl")
    ):
        parser.error("The run has no complete local backup")
    if (
        not (args.resume or args.monitor or args.staged)
        and (root / "progress.log").exists()
    ):
        parser.error("Existing experiment. Choose a new directory or reconnect.")
    if args.full_every < 1:
        parser.error("--full-every must be positive")
    if args.classical and (args.view != "score" or args.supplement or args.checks):
        parser.error("--classical requires a standalone Score run without Lakh checks")
    if args.classical_test and not args.classical:
        parser.error("--classical-test requires --classical")
    if args.motif_weight and (
        not args.classical
        or not (args.parts and args.references and args.form)
        or variants
        or args.outline
        or args.vertical
        or args.pointer
        or args.profile
        or args.augment
        or args.onsets
        or args.arranger
        or args.rotary != "token"
        or not math.isfinite(args.motif_weight)
        or args.motif_weight < 0
    ):
        parser.error(
            "--motif-weight requires a positive finite weight and the classical Score player"
        )
    data = args.classical or HERE / "data/lakh.npz"
    sources, command = plan(args)
    session = (
        args.session
        or ("classical-" if args.classical else "lakh-") + uuid.uuid4().hex[:10]
    )
    root.mkdir(exist_ok=True, parents=True)
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", session):
        parser.error("Use a simple session name")
    snapshot = root / f"code-{session}.zip"
    prior = (
        json.loads((root / "run.json").read_text())
        if (root / "run.json").exists()
        else None
    )
    if args.monitor or args.staged:
        if not prior or prior["session"] != session:
            parser.error("The session must match this run's manifest")
        command = prior["command"]
        args.steps = int(command[command.index("--steps") + 1])
        if prior.get("checks"):
            if args.checks and args.checks != prior["checks"]:
                parser.error("Use the original validation settings when reattaching")
            args.checks = prior["checks"]
            if prior.get("check_baseline"):
                baseline = Path(prior["check_baseline"])
                if (
                    args.check_baseline
                    and baseline.resolve() != args.check_baseline.resolve()
                ):
                    parser.error("The original validation baseline differs")
                args.check_baseline = baseline
    if args.resume or args.staged or args.monitor:
        args.temporary_optimizer = bool(prior and prior.get("temporary_optimizer"))
        args.weights_only = bool(
            args.weights_only
            or (prior and prior.get("weights_only"))
            or (root / "weights-only-step").exists()
        )
    elif any(
        (root / name).exists() for name in ("last.pt", "best.pt", ".temporary-last")
    ):
        parser.error(
            "Checkpoint directory already in use. Choose a new directory or resume."
        )

    def call(command, *args, **kwargs):
        return subprocess.run(
            ["colab", command, "-s", session, *args], text=True, check=True, **kwargs
        )

    print(f"{stamp()} Session {session} | {root}", flush=True)
    if args.weights_only:
        print(
            "Downloading weights and metrics only. Optimizer state stays on Colab.",
            flush=True,
        )
    if not args.monitor and not args.staged:
        manifest = {
            "start": stamp(),
            "session": session,
            "command": command,
            "checks": args.checks,
            "check_baseline": str(args.check_baseline) if args.check_baseline else None,
            "temporary_optimizer": args.temporary_optimizer,
            "weights_only": args.weights_only,
            "sources": {
                name: sha(HERE / name) for name in (*sources, "requirements-colab.txt")
            },
            "corpus": sha(data),
            "gpu_candidates": [args.gpu, *args.fallback_gpu],
        }
        if args.supplement:
            manifest["supplement"] = supplement_info(
                args.supplement, manifest["corpus"]
            )
            print(
                "Additional training songs",
                manifest["supplement"]["sources"],
                flush=True,
            )
        if args.classical:
            report = json.loads(data.with_name("summary.json").read_text())
            if (
                report["source"] != "openscore-classical-v1"
                or report["sha256"] != manifest["corpus"]
                or report["manifest_sha256"] != sha(data.with_name("manifest.jsonl"))
            ):
                raise ValueError("Classical data and build receipt disagree")
            manifest["classical"] = report
            print("Standalone classical corpus", report["splits"], flush=True)
        if args.resume and prior:
            if (
                prior["corpus"] != manifest["corpus"]
                or prior["command"] != command
                or prior.get("supplement") != manifest.get("supplement")
            ):
                parser.error("The checkpoint and experiment configuration differ")
            original = root / f"code-{prior['session']}.zip"
            verify_source(original, prior)
            if original != snapshot:
                shutil.copyfile(original, snapshot)
            manifest["sources"] = prior["sources"]
            sources = tuple(
                n for n in prior["sources"] if n != "requirements-colab.txt"
            )
            manifest["previous_sessions"] = [
                *prior.get("previous_sessions", []),
                prior["session"],
            ]
        else:
            with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as z:
                for src in (*sources, "requirements-colab.txt", "experiments/colab.py"):
                    z.write(HERE / src, src)
        verify_source(snapshot, manifest)
        (root / "run.json").write_text(json.dumps(manifest, indent=2))
    else:
        manifest = prior
    if not args.session:
        allocate(
            call,
            args.gpu,
            60,
            args.attempts,
            peers=args.peer,
            alternatives=args.fallback_gpu,
        )
    try:
        handle = None
        script = None
        if not args.monitor:
            requirements_text = verify_source(snapshot, manifest)
            if not args.staged:
                if sha(data) != manifest["corpus"]:
                    raise ValueError("Corpus changed during allocation")
                stage(
                    call,
                    data,
                    root if args.resume else None,
                    sources=sources,
                    snapshot=snapshot,
                    supplement=args.supplement,
                    supplement_sha=manifest.get("supplement", {}).get("file_sha256"),
                    data_name="classical.npz"
                    if "classical" in manifest
                    else "lakh.npz",
                    data_sha=manifest["corpus"],
                )
            script = remote_script(command, requirements_text)
            handle = start_attached(call, script)
            time.sleep(12)
        attached = None
        if args.monitor:
            from experiments.colab_checks import reattach

            attached = reattach(call, root, args.steps, args.checks)
        if attached:
            args.checks = attached
        else:
            monitor(
                call,
                root,
                steps=args.steps,
                handle=handle,
                staged_script=script,
                temporary_optimizer=args.temporary_optimizer,
                weights_only=args.weights_only,
            )
        if args.checks and not attached:
            from experiments.colab_checks import assess

            print(
                stamp(),
                "Training backed up, starting validation",
                args.checks,
                flush=True,
            )
            assess(call, root, args.checks, args.check_baseline)
    except BaseException:
        print(
            f"Check {session} before reattaching or stopping. The job may still be running.",
            flush=True,
        )
        raise
    call("stop")
    (root / "completed.json").write_text(
        json.dumps(
            {
                "session": session,
                "end": stamp(),
                "best_sha256": sha(root / "best.pt"),
                "weights_only": args.weights_only,
                "checks": args.checks,
            },
            indent=2,
        )
    )
    if args.temporary_optimizer:
        finish_optimizer_backup(root)


if __name__ == "__main__":
    main()
