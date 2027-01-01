"""Build and log directly heard 8-second score excerpts under a fixed budget."""

import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path("data/research/quality")
RATE = 16000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def intervals(duration):
    if duration < 9:
        raise ValueError("Check very short song")
    a = min(duration * 0.2, duration - 8)
    b = min(duration * 0.75, duration - 4)
    return [[round(t, 3), round(t + 4, 3)] for t in (a, b)]


def compose(root, tag, count):
    folder = root / "auditions"
    used = {q["uid"] for q in read(root / "full-50.jsonl")}
    for path in root.glob("batch-*.json"):
        used.update(r["uid"] for r in json.loads(path.read_text())["items"])
    paths = [p for p in sorted(folder.glob("Q*.json")) if p.stem not in used]
    if len(paths) < count:
        raise ValueError(f"{len(paths)} ready")
    items = []
    batch = np.zeros((count, 10 * RATE), np.float32)
    for i, rec in enumerate(paths[:count]):
        meta = json.loads(rec.read_text())
        audio = rec.with_suffix(".mp3")
        if sha(audio) != meta["audio_sha256"]:
            raise ValueError("Changed file")
        spans = intervals(meta["seconds"])
        for j in range(1 + i % 3):
            off = round((0.03 + 0.13 * j) * RATE)
            t = np.arange(int(0.078 * RATE)) / RATE
            batch[i, off : off + len(t)] = (
                0.18 * np.hanning(len(t)) * np.sin(2 * np.pi * 990 * t)
            )
        for k, (a, b) in enumerate(spans):
            buf = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str(a),
                    "-i",
                    str(audio),
                    "-t",
                    "4",
                    "-ar",
                    str(RATE),
                    "-ac",
                    "1",
                    "-f",
                    "f32le",
                    "pipe:1",
                ]
            )
            clip = np.frombuffer(buf, dtype="<f4").copy()
            if abs(len(clip) / RATE - 4) > 0.15:
                raise ValueError("Short excerpt")
            clip[:220] *= np.linspace(0, 1, 220)
            clip[-220:] *= np.linspace(1, 0, 220)
            off = round((0.5 if k == 0 else 5) * RATE)
            batch[i, off : off + len(clip)] = clip
        items.append(
            {
                **{x: meta[x] for x in ("seconds", "audio_sha256", "midi_sha256")},
                "uid": rec.stem,
                "spans": spans,
                "position": i + 1,
            }
        )
    dest = root / ("batch-" + tag + ".mp3")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-b:a",
            "48k",
            "-n",
            str(dest),
        ],
        input=batch.tobytes(),
        check=True,
    )
    with dest.with_suffix(".json").open("x") as f:
        json.dump({"sha256": sha(dest), "items": items}, f)
    print(tag, len(items), flush=True)


def append(root, tag, labels, heard):
    file = root / ("batch-" + tag + ".mp3")
    doc = json.loads(file.with_suffix(".json").read_text())
    if doc["sha256"] != heard or heard != sha(file):
        raise ValueError("Check batch audio")
    path = root / "labels.jsonl"
    used = {q["uid"] for q in read(path)}
    data = []
    for r, entry in zip(doc["items"], labels, strict=True):
        v, c, cause, note = entry
        if r["uid"] in used or len(note) < 30:
            raise ValueError(f"Check entry {r['position']}")
        data.append(
            {
                **r,
                "batch": tag,
                "batch_sha256": heard,
                "verdict": {"k": "keep", "u": "borderline", "b": "bad"}[v],
                "confidence": {"h": "high", "m": "medium", "l": "low"}[c],
                "cause": cause,
                "note": note,
                "at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            }
        )
    with path.open("a") as f:
        f.write("".join(json.dumps(q) + "\n" for q in data))
    print(len(used) + len(data), "of 150")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("count", type=int)
    args = p.parse_args()
    compose(ROOT, args.tag, args.count)
