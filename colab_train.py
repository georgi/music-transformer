"""Start a dedicated Colab GPU, train with Drive checkpoints, then release it."""

import argparse
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent


def assignments():
    """Return exact active (name, endpoint) pairs or fail on ambiguous CLI output."""
    status = subprocess.run(
        ["colab", "sessions"], check=True, text=True, capture_output=True
    )
    lines = (status.stdout + "\n" + status.stderr).strip().splitlines()
    if len(lines) == 1 and "No active sessions found on server" in lines[0]:
        return set()
    result = set()
    for line in lines:
        if not line.strip():
            continue
        match = re.match(r"^\[([^]]+)\] (\S+) \| Hardware: ", line)
        if not match or match[1] == "?":
            raise RuntimeError(
                "Allocation uncertain. Check colab sessions before retrying."
            )
        result.add(match.groups())
    if not result:
        raise RuntimeError("Allocation uncertain. Empty session status.")
    return result


def allocate(call, gpu, retry_seconds, max_attempts, *, peers=(), alternatives=()):
    """Retry only VM allocation. Never relaunch a training command."""
    choices = (gpu, *alternatives)
    initial = assignments() if peers else set()
    if any(name not in peers for name, _ in initial):
        raise RuntimeError("Unexpected active session. Check colab sessions.")
    attempt = 0
    while True:
        gpu = choices[attempt % len(choices)]
        hardware = gpu or "CPU"
        attempt += 1
        print(
            f"[{time.strftime('%H:%M:%S')}] Requesting {hardware}, attempt {attempt}",
            flush=True,
        )
        try:
            result = call(
                "new", *(["--gpu", gpu] if gpu else []), stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as exc:
            message = exc.stderr or ""
            print(message, file=sys.stderr, flush=True)
            refused = "Allocation refused (precondition failed)" in message
            uncertain = re.search(
                r"Backend returned HTTP (502|503|504) while allocating|Allocation request for .* timed out",
                message,
            )
            if (
                not (refused or uncertain)
                or not retry_seconds
                or (max_attempts and attempt >= max_attempts)
            ):
                raise
            # A timed-out POST could already have created a billable VM.
            if uncertain and not assignments().issubset(initial):
                raise RuntimeError(
                    "Allocation uncertain. Check colab sessions before retrying."
                ) from exc
            next_hardware = choices[attempt % len(choices)] or "CPU"
            print(
                f"Waiting {retry_seconds}s before retrying {next_hardware}. Ctrl-C cancels.",
                flush=True,
            )
            time.sleep(retry_seconds)
        else:
            if result and result.stderr:
                print(result.stderr, file=sys.stderr, flush=True)
            return


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", choices=["L4", "T4", "A100", "H100", "G4"], default="L4"
    )
    parser.add_argument(
        "--run", default=None, help="Directory under MyDrive/music-transformer"
    )
    parser.add_argument("--dataset", choices=["lakh", "snes"], default="lakh")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Cache Lakh on Drive in a CPU session",
    )
    parser.add_argument(
        "--retry-seconds",
        type=int,
        default=60,
        help="Seconds between allocation retries (0 disables retries)",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=0,
        help="Maximum allocation attempts (0 waits until available)",
    )
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--full-every", type=int, default=2500)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument(
        "--effective",
        type=int,
        choices=[1, 2, 4, 8, 16, 32, 64],
        default=16,
        help="Number of sequences per optimizer update",
    )
    parser.add_argument("--micro", type=int, choices=[1, 2, 4, 8, 16])
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument(
        "--data", help="MIDI folder on the VM, e.g. /content/drive/MyDrive/midi"
    )
    parser.add_argument("--prompt", help="Path to a MIDI file on the VM")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--sample-seed", type=int, default=7)
    parser.add_argument("--new-tokens", type=int, default=512)
    opts = vars(parser.parse_args())
    retry_seconds = opts.pop("retry_seconds")
    max_attempts = opts.pop("max_attempts")
    if min(retry_seconds, max_attempts) < 0:
        parser.error("Retry limits cannot be negative")
    if opts["micro"] and opts["effective"] % opts["micro"]:
        parser.error("--micro must divide --effective")
    gpu = opts.pop("gpu")
    run = opts.pop("run") or ("custom-v1" if opts["data"] else opts["dataset"] + "-v1")
    if opts["prepare_only"]:
        if opts["sample_only"] or opts["data"] or opts["dataset"] != "lakh":
            parser.error("--prepare-only requires Lakh pretraining")
        gpu = None
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        parser.error("Use letters, numbers, dashes and underscores in run names.")
    if (
        min(opts[k] for k in ("steps", "save_every", "full_every", "new_tokens")) < 1
        or opts["context"] < 32
        or (opts["stop_at"] is not None and opts["stop_at"] < 1)
    ):
        parser.error("Use positive step counts and at least 32 context tokens.")
    session = "music-" + uuid.uuid4().hex[:10]
    root = f"/content/drive/MyDrive/music-transformer/{run}"
    script = "/content/colab_music.py"
    args = [script, "--out", root]
    for key, value in opts.items():
        if value is not None and value is not False:
            args.append("--" + key.replace("_", "-"))
            if value is not True:
                args.append(str(value))

    def call(command, *args, **kwargs):
        return subprocess.run(
            ["colab", command, "-s", session, *args], check=True, text=True, **kwargs
        )

    print(f"Session {session} | {gpu} | {root}", flush=True)
    allocate(call, gpu, retry_seconds, max_attempts)
    try:
        call("drivemount", timeout=600)
        call("install", "-r", str(HERE / "requirements-colab.txt"))
        for file in ("colab_music.py", "music_corpus.py", "pretraining.py"):
            call("upload", str(HERE / "src" / file), "content/" + file)
        # Stream child output through the kernel, including long tokenization jobs.
        code = f"""
import pathlib, subprocess, sys
from google.colab import drive
if not pathlib.Path('/content/drive/MyDrive').is_dir():
    raise RuntimeError('Drive is not mounted')
try:
    with subprocess.Popen([sys.executable, '-u'] + {args!r}, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as job:
        for line in job.stdout:
            print(line, end='', flush=True)
        if job.wait():
            raise RuntimeError('Music training failed')
finally:
    drive.flush_and_unmount()
"""
        call("exec", "--timeout", "0", input=code)
    finally:
        call("stop")


if __name__ == "__main__":
    launch()
