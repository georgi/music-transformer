"""Publish a local blind listening panel after recording independent impressions."""

import argparse
import base64
import hashlib
import json
import subprocess
from array import array
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def waveform(mp3, spans=260):
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(mp3),
            "-ac",
            "1",
            "-ar",
            "2000",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    samples = array("h", pcm)
    if not 39.9 <= len(samples) / 2000 <= 40.1:
        raise ValueError(f"Expected 40 seconds in {mp3}")
    return [
        max(
            map(
                abs,
                samples[i * len(samples) // spans : (i + 1) * len(samples) // spans],
            )
        )
        for i in range(spans)
    ]


def publish(root, out, labels):
    key_path = root / "key.json"
    key = json.loads(key_path.read_text())
    notes = json.loads((root / "notes.json").read_text())["choices"]
    index = json.loads((root / "excerpts.json").read_text())
    if digest(key_path) != index["key_sha256"]:
        raise ValueError("Listening assignments changed")
    rounds = []
    for i, (note, order, study) in enumerate(
        zip(notes, key["orders"], index["tests"], strict=True), 1
    ):
        if (
            i != note["set"]
            or sorted(note["order"]) != list("ABC")
            or note["source"] not in list("ABC")
            or study["opening_seconds"] != 8
            or sorted(order) != sorted(labels)
        ):
            raise ValueError("Incomplete listening notes or mismatched conditions")
        versions = []
        for letter, role in zip("abc", order, strict=True):
            mp3 = root / f"{i:02d}-{letter}.mp3"
            if digest(mp3) != study["audio"][mp3.stem]:
                raise ValueError(f"Recording changed for {mp3}")
            versions.append(
                {
                    "role": role,
                    "note": note[letter],
                    "wave": waveform(mp3),
                    "mp3": base64.b64encode(mp3.read_bytes()).decode("ascii"),
                }
            )
        rounds.append(
            {"versions": versions, "order": note["order"], "guess": note["source"]}
        )
    text = Path(__file__).with_name("listen_page.html").read_text()
    payload = json.dumps(
        {"labels": labels, "sets": rounds}, separators=(",", ":")
    ).replace("<", "\\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text.replace("__PAYLOAD__", payload))
    print(out, len(rounds), out.stat().st_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--control", default="29M model")
    p.add_argument("--candidate", default="66M model")
    args = p.parse_args()
    publish(
        args.folder,
        args.out,
        {
            "original": "Recorded MIDI",
            "control": args.control,
            "candidate": args.candidate,
        },
    )


if __name__ == "__main__":
    main()
