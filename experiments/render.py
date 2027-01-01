# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["symusic==0.5.8", "numpy==1.26.4"]
# ///
"""Render unmodified model MIDI with a single SoundFont, e.g. uv run experiments/render.py file.mid.

One or more excerpts can be joined for a blind comparison. Times are seconds
from the actual start, including rests. No tempo, note or program changes.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from symusic import Score, Synthesizer

RATE = 44100


def excerpt(synth, path, start=0, duration=None, *, normalize=True):
    score = Score(path)
    if not score.note_num() or start < 0:
        raise ValueError(f"No notes or invalid start in {path}")
    if duration is not None and duration <= 0:
        raise ValueError("Duration must be positive")
    if len(score.tempos) > 1 or any(abs(t.qpm - 120) > 0.1 for t in score.tempos):
        raise ValueError(
            "This renderer expects model MIDI at the tokenizer's default 120 bpm"
        )
    if duration is not None:
        score = score.clip(0, int((start + duration) * 2 * score.tpq) + 1)
    if score.end() / score.tpq > 1800:
        raise ValueError("Choose a shorter excerpt for long scores")
    y = synth.render(score)[:, round(start * RATE) :]
    if duration is not None:
        y = y[:, : round(duration * RATE)]
    if not y.size or not np.isfinite(y).all() or np.max(np.abs(y)) < 1e-8:
        raise ValueError(f"Silent or invalid audio for {path}")
    if normalize:
        y = y * (0.90 / np.abs(y).max())
    if duration is not None:
        n = min(y.shape[1] // 2, int(RATE * 0.2))
        if n:
            y[:, -n:] *= np.linspace(1.0, 0.0, n)
        if start > 0:
            n = min(y.shape[1] // 2, int(RATE * 0.025))
            y[:, :n] *= np.linspace(0.0, 1.0, n)
    return y


def encode(path, clips, pause=0.8):
    path.parent.mkdir(exist_ok=True, parents=True)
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
            "-b:a",
            "192k",
            "-y",
            str(path),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        with proc.stdin:
            for i, y in enumerate(clips):
                if i:
                    proc.stdin.write(bytes(round(RATE * pause) * 2 * 4))
                proc.stdin.write(y.T.astype("<f4", copy=False).tobytes())
        if proc.wait():
            raise RuntimeError(f"ffmpeg could not write {path}")
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="Combine excerpts and save as one MP3")
    parser.add_argument("--font", type=Path, default=Path("data/lakh-eval/muse.sf3"))
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--start", type=float, nargs="+", default=[0.0])
    parser.add_argument(
        "--shared-gain",
        action="store_true",
        help="Apply one common peak normalization to the matched excerpts",
    )
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error("Provide a local General MIDI SoundFont")
    if len(args.start) not in [1, len(args.midi)]:
        parser.error("Specify one start or one per file")
    starts = args.start * len(args.midi) if len(args.start) == 1 else args.start
    synth = Synthesizer(str(args.font), sample_rate=RATE)
    clips = (
        excerpt(synth, p, t, args.seconds, normalize=not args.shared_gain)
        for p, t in zip(args.midi, starts)
    )
    if args.shared_gain:
        excerpts = list(clips)
        gain = 0.90 / max(np.abs(y).max() for y in excerpts)
        clips = (y * gain for y in excerpts)
    if args.out:
        encode(args.out, clips)
    else:
        for path, clip in zip(args.midi, clips):
            encode(path.with_suffix(".mp3"), [clip])


if __name__ == "__main__":
    main()
