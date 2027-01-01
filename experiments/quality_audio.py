# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["symusic==0.5.8", "numpy==1.26.4"]
# ///
"""Render each complete anonymous MIDI with one SoundFont at the training tempo."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from symusic import Score, Synthesizer

RATE = 44100


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(synth, path):
    score = Score(path)
    if (
        not score.note_num()
        or score.end() / score.tpq > 3200
        or any(abs(t.qpm - 120) > 0.1 for t in score.tempos)
    ):
        raise ValueError("Check the score length and tempo before rendering")
    stereo = synth.render(score)
    peak = float(np.abs(stereo).max())
    if not np.isfinite(peak) or peak < 1e-8:
        raise ValueError(f"Silent or invalid render for {path.name}")
    seconds = stereo.shape[-1] / RATE
    # Score.end() includes later signature and metadata events.
    release = max(n.time + n.duration for t in score.tracks for n in t.notes)
    if seconds + 0.1 < release / (2 * score.tpq):
        raise ValueError("Audio ended before the last MIDI note")
    part = path.with_suffix(".partial.mp3")
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-ar",
            "24000",
            "-ac",
            "2",
            "-b:a",
            "96k",
            "-threads",
            "1",
            "-y",
            str(part),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        with proc.stdin:
            for j in range(0, stereo.shape[1], RATE * 5):
                block = stereo[:, j : j + RATE * 5].T
                proc.stdin.write((block * (0.85 / peak)).astype("<f4").tobytes())
        if proc.wait():
            raise RuntimeError("Could not encode audio")
    encoded = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-of",
                "csv=p=0",
                "-show_entries",
                "format=duration",
                str(part),
            ]
        )
    )
    if abs(encoded - seconds) > 0.20:
        raise ValueError("Audio duration changed on export")
    out = path.with_suffix(".mp3")
    part.replace(out)
    return {
        "midi_sha256": sha(path),
        "audio_sha256": sha(out),
        "seconds": encoded,
        "samples": stereo.shape[-1],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/research/quality"))
    p.add_argument("--font", type=Path, default=Path("data/lakh-eval/muse.sf3"))
    a = p.parse_args()
    font = sha(a.font)
    synth = Synthesizer(str(a.font), sample_rate=RATE)
    items = {}
    for key in a.root.glob("*-key.json"):
        for row in json.loads(key.read_text())["songs"]:
            if row["uid"] in items:
                raise ValueError("Duplicate listening ID")
            items[row["uid"]] = row["midi_sha256"]
    if not items:
        raise ValueError("Prepare the panel first")
    for uid, expected in sorted(items.items()):
        path = a.root / "auditions" / (uid + ".mid")
        receipt = path.with_suffix(".json")
        if sha(path) != expected:
            raise ValueError("Changed music")
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if (
                old["font"] != font
                or old["midi_sha256"] != expected
                or old["audio_sha256"] != sha(path.with_suffix(".mp3"))
            ):
                raise ValueError("Audition changed")
            continue
        data = render(synth, path)
        with receipt.open("x") as f:
            json.dump({**data, "font": font, "code": sha(Path(__file__))}, f)
        print(uid, round(data["seconds"], 2), "seconds", flush=True)
    print(len(items), "verified", flush=True)


if __name__ == "__main__":
    main()
