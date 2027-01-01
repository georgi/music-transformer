"""Offline listening with a velocity-sensitive FluidSynth playback path."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from symusic import Score

RATE = 32000
LIB = Path("data/research/classical/sound/node_modules")
FONT = Path("data/lakh-eval/muse.sf3")


def render(score, seconds=75, font=FONT, lib=LIB):
    tracks = []
    end = 0
    pans = {40: 38, 41: 78, 42: 92, 43: 100, 68: 54, 71: 74, 73: 35}
    for t in score.to("second").tracks:
        if t.is_drum:
            raise ValueError("Classical player expects pitched parts")
        notes = []
        for n in t.notes:
            if n.time >= seconds:
                continue
            at = max(0, round(RATE * n.time))
            off = max(at + 1, round(RATE * (n.time + n.duration)))
            end = max(off, end)
            notes.append((at, off, n.pitch, n.velocity))
        pan = pans.get(t.program, 64)
        if t.name == "Violin 2":
            pan = 56
        tracks.append({"program": t.program, "notes": notes, "pan": pan})
    if not end:
        raise ValueError("Empty performance")
    frames = min(round(RATE * seconds), end + 2 * RATE)
    payload = json.dumps(
        {"tracks": tracks, "rate": RATE, "frames": frames, "font": str(font.resolve())}
    )
    out = subprocess.run(
        ["node", str(Path(__file__).with_name("classical_render.cjs"))],
        input=payload.encode(),
        check=False,
        capture_output=True,
        env={**os.environ, "NODE_PATH": str(lib.resolve())},
    )
    if out.returncode or len(out.stdout) != 8 * frames:
        raise RuntimeError(
            f"FluidSynth render failed: {out.stderr[-600:]} ({len(out.stdout)} bytes)"
        )
    samples = np.frombuffer(out.stdout, dtype="<f4").reshape(-1, 2).copy()
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-7:
        raise ValueError("Silent or non-finite rendering")
    return samples


def save(audio, path):
    audio *= 0.88 / np.max(np.abs(audio))
    n = min(len(audio) // 4, int(0.6 * RATE))
    audio[-n:] *= np.linspace(1, 0, n)[:, None]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "160k",
            str(path),
        ],
        input=audio.astype("<f4").tobytes(),
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("midi", type=Path, nargs="+")
    p.add_argument("--seconds", type=float, default=75)
    p.add_argument("--font", type=Path, default=FONT)
    p.add_argument("--lib", type=Path, default=LIB)
    args = p.parse_args()
    for path in args.midi:
        a = render(Score(path), args.seconds, args.font, args.lib)
        save(a, path.with_suffix(".mp3"))
        print(path, round(len(a) / RATE, 1))
