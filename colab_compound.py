"""Run compound pretraining on a dedicated Colab CLI VM, syncing checkpoints locally."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import tempfile
import time
import uuid
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from colab_train import allocate
from training_stats import export

HERE = Path(__file__).resolve().parent
SOURCES = (
    "src/music_corpus.py",
    "src/pretraining.py",
    "src/compound_codec.py",
    "src/compound_form.py",
    "src/compound_model.py",
    "src/compound_train.py",
    "src/event_data.py",
    "song_structure.py",
    "evaluate_compound.py",
)


CHUNK_BYTES = 6 * 1024**2


def transfer(call, source, name, work):
    """Keep at most three 6 MiB shards on local disk, including retries."""
    digest = hashlib.sha256()

    def upload(path):
        for attempt in range(4):
            try:
                call("upload", str(path), "content/" + path.name, timeout=180)
                path.unlink()
                return
            except subprocess.SubprocessError:
                if attempt == 3:
                    raise
                time.sleep(5)

    pending = deque()
    count = 0
    with source.open("rb") as f, ThreadPoolExecutor(max_workers=3) as pool:
        while chunk := f.read(CHUNK_BYTES):
            if len(pending) == 3:
                pending.popleft().result()
            digest.update(chunk)
            part = work / f"{name}.{count:03d}"
            with part.open("xb") as writer:
                writer.write(chunk)
            pending.append(pool.submit(upload, part))
            count += 1
        for task in pending:
            task.result()
    return count, digest.hexdigest()


def stage(
    call,
    data,
    resume=None,
    *,
    sources=SOURCES,
    snapshot=None,
    supplement=None,
    supplement_sha=None,
    data_name="lakh.npz",
    data_sha=None,
):
    if data_name not in ("lakh.npz", "classical.npz"):
        raise ValueError("Unknown corpus destination")
    with tempfile.TemporaryDirectory() as work:
        bundle = Path(work) / "code.zip"
        with zipfile.ZipFile(bundle, "w") as archive:
            if snapshot is None:
                for src in sources:
                    archive.write(HERE / src, src)
            else:
                # The working tree may have moved on during a long allocation.
                with zipfile.ZipFile(snapshot) as recorded:
                    for src in sources:
                        archive.writestr(src, recorded.read(src))
        for attempt in range(10):
            try:
                call("upload", str(bundle), "content/code.zip", timeout=120)
                break
            except subprocess.SubprocessError:
                if attempt == 9:
                    raise
                time.sleep(15)
        files = {data_name: transfer(call, data, data_name, Path(work))}
        if data_sha is not None and files[data_name][1] != data_sha:
            raise ValueError("Corpus changed during upload")
        if supplement is not None:
            packet = transfer(call, supplement, "supplement.npz", Path(work))
            if packet[1] != supplement_sha:
                raise ValueError("Supplement changed during upload")
            files["supplement.npz"] = packet
        if resume:
            for name in ("last.pt", "best.pt", "compound.jsonl"):
                files[name] = transfer(call, resume / name, name, Path(work))
        code = f"""
import zipfile, hashlib, subprocess
from pathlib import Path
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'],text=True))
assert not Path('/content/progress.log').exists()
with zipfile.ZipFile('/content/code.zip') as archive:
    archive.extractall('/content')
Path('/content/compound').mkdir(exist_ok=True)
for name,(count,digest) in {files!r}.items():
    dest=Path('/content')/name if name=={data_name!r} else Path('/content/compound')/name
    data=b''.join(Path(f'/content/{{name}}.{{i:03d}}').read_bytes() for i in range(count))
    assert hashlib.sha256(data).hexdigest()==digest
    dest.write_bytes(data)
    del data
    print(name,'verified')
"""
        for attempt in range(5):
            try:
                call("exec", "--timeout", "120", input=code, timeout=155)
                break
            except subprocess.SubprocessError:
                if attempt == 4:
                    raise
                time.sleep(5)


def start(call, steps, micro, extend=False):
    requirements = shlex.join(
        (HERE / "requirements-colab.txt").read_text().splitlines()
    )
    call(
        "exec",
        "--timeout",
        "0",
        input=f"""
from pathlib import Path
import subprocess,sys
script='''set -e
cd /content
python -m pip install --quiet {requirements}
python -u -m src.compound_train --data lakh.npz --out compound --steps {steps} --micro {micro} {"--extend" if extend else ""}
for folder in compound compound/nucleus; do
    python -u evaluate_compound.py --samples "$folder" --cache lakh.npz --out "$folder/report.json"
done
python -c "from pathlib import Path; import zipfile; z=zipfile.ZipFile('outputs.zip','w'); [z.write(p,p.relative_to('compound')) for p in Path('compound').rglob('*') if p.suffix in ('.json','.mid','.jsonl')];z.close()"
echo 'Reports ready'
'''
with open('/content/progress.log','x') as out:
    old=Path('/content/compound/compound.jsonl')
    if old.exists():
        history=old.read_text()
        Path('/content/compound/metrics.jsonl').write_text(history)
        out.write(history)
        out.flush()
    process=subprocess.Popen(['bash','-c','(\\n'+script+'\\n)\\necho Exit=$?'],stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('Launched process',process.pid,flush=True)
import time
with open('/content/progress.log') as log:
    while process.poll() is None:
        print(log.read(),end='',flush=True)
        time.sleep(5)
    print(log.read(),end='',flush=True)
""",
    )


def monitor(call, root):
    def download(remote, target):
        tmp = target.with_suffix(".partial")
        call(
            "download", "content/" + remote, str(tmp), timeout=600, capture_output=True
        )
        if target.suffix in (".pt", ".zip"):
            with zipfile.ZipFile(tmp) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt download of {target}")
        tmp.replace(target)

    log = root / "progress.log"
    shown = 0
    last_change = time.monotonic()
    failures = 0
    while True:
        try:
            download("progress.log", log)
            data = log.read_text(errors="replace")
            if len(data) > shown:
                print(data[shown:], end="", flush=True)
                shown = len(data)
                last_change = time.monotonic()
                metrics = [
                    line
                    for line in data.splitlines()
                    if line.startswith('{"step":') and line.endswith("}")
                ]
                if metrics:
                    (root / "compound.jsonl").write_text("\n".join(metrics) + "\n")
                    export(root)
            if "Exit=" in data and "Exit=0" not in data:
                raise RuntimeError("Training process exited with an error")
            if "Exit=0" in data and "Reports ready" in data:
                download("compound/best.pt", root / "best.pt")
                download("compound/last.pt", root / "last.pt")
                archive = root / "outputs.zip"
                download("outputs.zip", archive)
                with zipfile.ZipFile(archive) as z:
                    z.extractall(root)
                (root / "compound.jsonl").write_bytes(
                    (root / "metrics.jsonl").read_bytes()
                )
                export(root)
                for folder in (root, root / "nucleus"):
                    summary = json.loads((folder / "report.json").read_text())[
                        "generated"
                    ]
                    if not summary["valid"]:
                        raise RuntimeError("No valid samples")
                return
            saved = re.findall(r"^Saved step (\d+)$", data, re.MULTILINE)
            if saved:
                step = int(saved[-1])
                marker = root / "sync-step"
                last = int(marker.read_text()) if marker.exists() else 0
                if step >= last + 1000:
                    download("compound/last.pt", root / "last.pt")
                    download("compound/best.pt", root / "best.pt")
                    marker.write_text(str(step))
                    print(f"Checkpoint synced at {step}", flush=True)
            if time.monotonic() - last_change > 1200:
                raise RuntimeError("No progress for twenty minutes")
            failures = 0
        except (subprocess.SubprocessError, zipfile.BadZipFile, ValueError) as exc:
            failures += 1
            if failures >= 6:
                raise
            print(f"Retrying download after {exc}", flush=True)
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session",
        help="Use an already allocated dedicated session and stop it on success",
    )
    parser.add_argument("--out", type=Path, default=HERE / "data/lakh-eval/compound-v1")
    parser.add_argument("--steps", type=int, default=11000)
    parser.add_argument("--micro", type=int, default=4, choices=[1, 2, 4])
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Continue a finished run to a larger step count with --resume",
    )
    args = parser.parse_args()
    session = args.session or "music-" + uuid.uuid4().hex[:10]
    root = args.out
    data = HERE / "data/lakh.npz"
    if args.monitor and not args.session:
        parser.error("Monitoring requires --session")
    if args.extend and not args.resume:
        parser.error("--extend requires --resume")
    if args.resume and not all(
        (root / name).exists() for name in ("last.pt", "best.pt", "compound.jsonl")
    ):
        parser.error("Resume needs last.pt, best.pt and compound.jsonl")
    if not args.monitor and (
        not data.exists()
        or ((root / "progress.log").exists() and not args.resume)
        or args.steps < 1
    ):
        parser.error(
            "Provide data/lakh.npz, positive steps and a fresh output directory"
        )
    root.mkdir(exist_ok=True, parents=True)

    def call(command, *args, **kw):
        return subprocess.run(
            ["colab", command, "-s", session, *args], text=True, check=True, **kw
        )

    print(f"Colab session {session}", flush=True)
    if not args.session:
        allocate(call, "A100", 60, 0)
    try:
        if not args.monitor:
            stage(call, data, root if args.resume else None)
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(start, call, args.steps, args.micro, args.extend)
                monitor(call, root)
                job.result()
        else:
            monitor(call, root)
    except BaseException:
        print(
            f"Check session {session} before stopping or reattaching with --monitor.",
            flush=True,
        )
        raise
    call("stop")


if __name__ == "__main__":
    main()
