"""Portable, independently verifiable generation backups for a preemptible VM.

This module also runs alongside older frozen study code, so it only uses
the standard library. The sampler publishes each sample's JSON file last.
"""

import hashlib
import json
import re
import subprocess
import zipfile

MESSAGE = re.compile(
    r"^Song batch (songs-\d{3}-\d{4}\.zip) ([0-9a-f]{64})$", re.MULTILINE
)
GLOBAL = ("study.json", "study.lock", "study.sources.zip")


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024**2), b""):
            value.update(buf)
    return value.hexdigest()


def batches(root, spec, ready):
    """Output complete groups only. A partial batch is regenerated on restart."""
    width = spec["batch"]
    for i, arm in enumerate(spec["arms"]):
        folder = root / arm["folder"]
        for pos in range(0, len(spec["seeds"]), width):
            name = f"songs-{i:03d}-{pos:04d}.zip"
            if name in ready:
                continue
            group = spec["seeds"][pos : pos + width]
            samples = [folder / f"sample-{k}" for k in group]
            if not all(p.with_suffix(".json").exists() for p in samples):
                continue
            files = [root / n for n in GLOBAL] + [folder / "panel.json"]
            for p in samples:
                for extension in (".json", ".npz", ".score.npz", ".mid"):
                    path = p.with_suffix(extension)
                    if extension != ".mid" or path.exists():
                        files.append(path)
            yield name, files


def snapshot(root, ready):
    if not (root / "study.sources.zip").is_file():
        return
    spec = json.loads((root / "study.lock").read_text())["spec"]
    for name, files in batches(root, spec, ready):
        path = root.parent / name
        tmp = path.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for src in files:
                z.write(src, src.relative_to(root))
        tmp.replace(path)
        print("Song batch", name, digest(path), flush=True)
        ready.add(name)


def finish(root, plan):
    """Include scores and analyses, omitting all datasets and weights."""
    files = [root / p for p in (*GLOBAL, "comparison.json")]
    for arm in plan["arms"]:
        files.extend(p for p in (root / arm["folder"]).iterdir() if p.is_file())
    dest = root.parent / "panels.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(root))
    print("Panels complete", digest(dest), flush=True)


def run(command, root):
    """A backup failure stays separate from the actual generation process."""
    ready = set()
    with subprocess.Popen(command) as process:
        while True:
            try:
                status = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                status = None
            try:
                snapshot(root, ready)
            except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
                print("Deferred batch backup", type(exc).__name__, flush=True)
            if status is not None:
                if status:
                    raise subprocess.CalledProcessError(status, command)
                break


def validate(z, name, plan):
    """Verify one exact seed group. Do not accept code, weights or other paths."""
    match = re.fullmatch(r"songs-(\d{3})-(\d{4})\.zip", name)
    if not match or json.loads(z.read("study.json")) != plan:
        raise ValueError("Wrong song batch")
    i, start = map(int, match.groups())
    spec = json.loads(z.read("study.lock"))["spec"]
    if i >= len(plan["arms"]) or start >= len(spec["seeds"]) or start % spec["batch"]:
        raise ValueError("Unregistered song batch")
    folder = plan["arms"][i]["folder"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", folder):
        raise ValueError("Unexpected song folder")
    panel = folder + "/panel.json"
    cfg = json.loads(z.read(panel))
    if (
        cfg["seeds"] != spec["seeds"]
        or cfg["weights_sha256"] != spec["arms"][i]["weights_sha256"]
    ):
        raise ValueError("Song batch selection mismatch")
    expected = {*GLOBAL, panel}
    for seed in spec["seeds"][start : start + spec["batch"]]:
        base = f"{folder}/sample-{seed}"
        expected.update(base + ext for ext in (".json", ".npz", ".score.npz"))
        meta = json.loads(z.read(base + ".json"))
        if (
            meta["seed"] != seed
            or hashlib.sha256(z.read(base + ".score.npz")).hexdigest()
            != meta["score_sha256"]
        ):
            raise ValueError("Song batch score mismatch")
        if "midi_notes" in meta:
            if hashlib.sha256(z.read(base + ".mid")).hexdigest() != meta["midi_sha256"]:
                raise ValueError("Song batch MIDI mismatch")
            expected.add(base + ".mid")
    if (
        len(z.namelist()) != len(expected)
        or set(z.namelist()) != expected
        or z.testzip()
    ):
        raise ValueError("Unexpected batch archive members")
    return spec


def receive(call, download, folder, remote, log, plan, weights, saved):
    dest = folder / "batches"
    for name, checksum in MESSAGE.findall(log):
        if saved.get(name) == checksum:
            continue
        dest.mkdir(exist_ok=True)
        path = dest / name
        if not path.exists() or digest(path) != checksum:
            tmp = path.with_suffix(".pending")
            try:
                download(call, f"{remote}/{name}" if remote else name, tmp)
                if digest(tmp) != checksum:
                    raise ValueError("Song batch digest mismatch")
                with zipfile.ZipFile(tmp) as z:
                    spec = validate(z, name, plan)
                if any(
                    record["weights_sha256"] != weights[arm["weights"].split("/")[0]]
                    for arm, record in zip(plan["arms"], spec["arms"], strict=True)
                ):
                    raise ValueError("Different checkpoint in song batch")
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        saved[name] = checksum
        print("Backed up", name, flush=True)


def discard_verified_copies(folder, log):
    """Keep full verified results. Remove only identical intermediate payloads."""
    with zipfile.ZipFile(folder / "panels.zip") as full:
        for name, checksum in MESSAGE.findall(log):
            path = folder / "batches" / name
            if not path.is_file() or path.is_symlink() or digest(path) != checksum:
                continue
            with zipfile.ZipFile(path) as piece:
                if not all(
                    n in full.namelist() and piece.read(n) == full.read(n)
                    for n in piece.namelist()
                ):
                    raise ValueError("Returned songs differ from the earlier backup")
            path.unlink()
