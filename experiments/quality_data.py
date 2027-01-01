"""Reconcile blind listening receipts with the registered 150-song panel."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments import arrangement_quality as aq
from experiments import quality_sample as sample
from experiments.colab import sha


def receipt(folder, uid, label, entry):
    """Check primary files, audio duration, listening coverage and judgment."""
    midi = folder / (uid + ".mid")
    audio = folder / (uid + ".mp3")
    meta = json.loads(midi.with_suffix(".json").read_text())
    if (
        meta["audio_sha256"] != sha(audio)
        or meta["midi_sha256"] != sha(midi)
        or meta["midi_sha256"] != entry["midi_sha256"]
        or any(meta[k] != label[k] for k in ("midi_sha256", "audio_sha256", "seconds"))
        or meta["code"]
        not in {
            sha(Path("experiments/quality_audio.py")),
            sha(folder.parent / "original-audio.py"),
        }
        or abs(meta["seconds"] - meta["samples"] / 44100) > 0.20
    ):
        raise ValueError(f"{uid} listening files changed")
    if label.get("batch"):
        from experiments.quality_snips import intervals

        batch = folder.parent / ("batch-" + label["batch"] + ".mp3")
        doc = json.loads(batch.with_suffix(".json").read_text())
        item = doc["items"][label["position"] - 1]
        if (
            doc["sha256"] != label["batch_sha256"]
            or sha(batch) != doc["sha256"]
            or any(label[k] != v for k, v in item.items())
            or label["spans"] != intervals(meta["seconds"])
        ):
            raise ValueError(f"{uid} incomplete excerpt")
    else:
        covered = 0.0
        for a, b in sorted(label["spans"]):
            if not (0 <= a <= covered and a < b <= meta["seconds"]):
                raise ValueError(f"{uid} gap in audition")
            covered = max(covered, b)
        if covered != meta["seconds"] or covered <= 0:
            raise ValueError(f"{uid} incomplete audition")
    if (
        label["verdict"] not in ("bad", "borderline", "keep")
        or label["confidence"] not in ("low", "medium", "high")
        or not label["cause"]
        or len(label["note"]) < 30
    ):
        raise ValueError(f"{uid} missing judgment")
    return meta["font"]


def register(root):
    for line in (root / "registration.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name == "experiments/quality_audio.py":
            name = root / "original-audio.py"
        if expected != sha(Path(name)):
            raise ValueError(f"Changed protocol or song preparation code in {name}")
    entries = {}
    for source in aq.SOURCES:
        key = json.loads((root / (source + "-key.json")).read_text())
        data = root / (source + ".jsonl")
        if (
            key["measurements"] != sha(data)
            or key["seed"] != sample.SEED
            or key["code"] != sha(Path(sample.__file__))
        ):
            raise ValueError("Panel code or measurements changed")
        expected = {
            uid: (split, lane) for uid, split, lane in sample.assignments(source)
        }
        selected = {q["id"]: q for q in key["songs"]}
        if len(selected) != len(expected):
            raise ValueError("Duplicate or incomplete panel")
        with data.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] not in selected:
                    continue
                q = selected.pop(row["id"])
                uid = q["uid"]
                if (
                    q["source"] != source
                    or uid in entries
                    or expected.pop(uid, None) != (q["split"], q["lane"])
                    or any(q[k] != v for k, v in row.items())
                ):
                    raise ValueError(f"Assignment mismatch for {uid}")
                entries[uid] = q
        if selected or expected:
            raise ValueError("Missing selected MIDI")
    for field in ("group", "id", "midi_sha256"):
        if len({r[field] for r in entries.values()}) != 150:
            raise ValueError(f"Cross-song overlap in {field}")
    return entries


def write_jsonl(path, records):
    body = "".join(
        json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in records
    ).encode()
    if path.exists():
        if hashlib.sha256(body).hexdigest() != sha(path):
            raise ValueError(f"Existing release differs from {path}")
    else:
        with path.open("xb") as f:
            f.write(body)


def build(root, dest):
    for line in (root / "amendment.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if expected != sha(Path(name)):
            raise ValueError("Listening amendment changed")
    if (
        not (root / "labels.jsonl")
        .read_bytes()
        .startswith((root / "full-50.jsonl").read_bytes())
    ):
        raise ValueError("Full-song judgments changed")
    entries = register(root)
    notes = [
        json.loads(line) for line in (root / "labels.jsonl").read_text().splitlines()
    ]
    if len(notes) != 150 or {r["uid"] for r in notes} != set(entries):
        raise ValueError("Need one listening judgment per song")
    if len({r["audio_sha256"] for r in notes}) != 150:
        raise ValueError("Duplicate audio")
    fonts = set()
    rows = []
    for label in sorted(notes, key=lambda r: r["uid"]):
        uid = label["uid"]
        q = entries[uid]
        fonts.add(receipt(root / "auditions", uid, label, q))
        rows.append({**q, **label, "bad": int(label["verdict"] == "bad")})
    if len(fonts) != 1:
        raise ValueError("Different playback instruments")
    dest.mkdir(parents=True, exist_ok=True)
    for split in ("fit", "assessment"):
        path = dest / (split + ".jsonl")
        chosen = [r for r in rows if r["split"] == split]
        write_jsonl(path, chosen)
        print(split, len(chosen), sha(path))
    write_jsonl(
        dest / "listening.jsonl",
        [
            {
                k: r[k]
                for k in (
                    "uid",
                    "id",
                    "source",
                    "split",
                    "verdict",
                    "confidence",
                    "cause",
                    "note",
                    "seconds",
                    "spans",
                    "audio_sha256",
                )
            }
            for r in rows
        ],
    )
    print(
        "Seconds heard",
        round(sum(b - a for r in rows for a, b in r["spans"]), 2),
        "sources",
        Counter(r["source"] for r in rows),
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=aq.ROOT)
    p.add_argument("--dest", type=Path, default=Path("docs/quality"))
    a = p.parse_args()
    build(a.root, a.dest)
