# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["symusic==0.5.8", "numpy==1.26.4"]
# ///
"""Playback sensitivity controls. Use the same environment as quality_audio.

No rating is assigned or changed here. The alternative player applies explicit
linear gain to isolated fixed-velocity samples. It is a diagnostic only.
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from symusic import Note, Score, Synthesizer, Track

from experiments.quality_audio import RATE, render, sha
from experiments.quality_snips import intervals

LEVELS = (15, 31, 47, 63, 79, 95, 111, 127)


def rms_db(x):
    return 10 * math.log10(max(1e-20, float(np.mean(x * x, dtype=np.float64))))


def sweep(synth, dest):
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["program", "pitch", *["velocity_" + str(v) for v in LEVELS], "range_db"]
        )
        for pg in (0, 25, 40, 62, 81, -1):
            s = Score(480)
            track = Track(program=max(0, pg), is_drum=pg < 0)
            pitch = 64 if pg >= 0 else 38
            for i, v in enumerate(LEVELS):
                track.notes.append(Note(3840 * i, 480, pitch, v))
            s.tracks.append(track)
            audio = synth.render(s)
            levels = [
                rms_db(audio[:, 4 * i * RATE : 4 * i * RATE + RATE // 3])
                for i in range(len(LEVELS))
            ]
            writer.writerow(
                [
                    pg,
                    pitch,
                    *[round(x, 6) for x in levels],
                    round(max(levels) - min(levels), 6),
                ]
            )


def probe(synth, score, start, quiet_first):
    """Two equal-velocity controls and the opposite endpoint, in one render."""
    tpq = score.tpq
    begin = round(2 * tpq * start)
    origin = begin - 4 * tpq
    stop = begin + 8 * tpq
    offsets = (0, 20 * tpq, 40 * tpq)
    velocities = (15, 15, 127) if quiet_first else (127, 127, 15)
    batch = Score(tpq)
    for t in score.tracks:
        part = Track(program=t.program, is_drum=t.is_drum)
        hits = [n for n in t.notes if n.time < stop and n.time + n.duration > origin]
        if not hits:
            continue
        for offset, velocity in zip(offsets, velocities, strict=True):
            for n in hits:
                a = max(origin, n.time)
                b = min(stop, n.time + n.duration)
                if b > a:
                    part.notes.append(
                        Note(a - origin + offset, b - a, n.pitch, velocity)
                    )
        if part.notes:
            batch.tracks.append(part)
    if not batch.note_num():
        return None
    samples = synth.render(batch)
    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite synth output")
    db = [
        rms_db(samples[:, RATE * (2 + i * 10) : RATE * (6 + i * 10)]) for i in range(3)
    ]
    if min(db) < -100:
        return None
    a, b, c = db
    return (c - b if quiet_first else b - c), b - a


def panel(synth, font, folder, docs):
    pending = docs / "playback.csv.part"
    with pending.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "uid",
                "from_sec",
                "quiet_first",
                "velocity_127_minus_15_db",
                "repeat_delta_db",
                "reverse_order_db",
                "reverse_repeat_db",
                "balanced_db",
            ]
        )
        for i, path in enumerate(sorted(folder.glob("Q*.mid")), 1):
            info = json.loads(path.with_suffix(".json").read_text())
            if (
                info["midi_sha256"] != sha(path)
                or info["font"] != font
                or info["audio_sha256"] != sha(path.with_suffix(".mp3"))
            ):
                raise ValueError(f"Different listening input for {path.stem}")
            score = Score(path)
            if any(abs(t.qpm - 120) > 0.1 for t in score.tempos):
                raise ValueError("The test expects fixed 120 BPM")
            for j, (start, _) in enumerate(intervals(info["seconds"])):
                quiet_first = (i + j) % 2 == 0
                result = probe(synth, score, start, quiet_first)
                reverse = probe(synth, score, start, not quiet_first)
                measurements = (
                    [*result, *reverse, (result[0] + reverse[0]) / 2]
                    if result and reverse
                    else None
                )
                w.writerow(
                    [
                        path.stem,
                        start,
                        int(quiet_first),
                        *(
                            [round(x, 6) for x in measurements]
                            if measurements
                            else [""] * 5
                        ),
                    ]
                )
            if i % 25 == 0:
                print(i, "study files checked", flush=True)

    pending.replace(docs / "playback.csv")


def saved_check(font, folder, docs):
    """Compare four fixed, previously rated recordings with a fresh render."""

    def decode(path):
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-t",
                "10",
                "-ar",
                str(RATE),
                "-ac",
                "2",
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        return np.frombuffer(raw, "<f4").astype(float)

    with (
        (docs / "playback_check.csv").open("w", newline="") as f,
        tempfile.TemporaryDirectory() as tmp,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ["uid", "saved_sha256", "current_sha256", "correlation_first_10s"]
        )
        for uid in ("Q007", "Q070", "Q052", "Q142"):
            path = Path(tmp) / (uid + ".mid")
            shutil.copyfile(folder / path.name, path)
            now = render(Synthesizer(str(font), sample_rate=RATE), path)
            saved = folder / (uid + ".mp3")
            x = decode(saved)
            y = decode(path.with_suffix(".mp3"))
            writer.writerow(
                [
                    uid,
                    sha(saved),
                    now["audio_sha256"],
                    round(float(np.corrcoef(x, y)[0, 1]), 7),
                ]
            )


def comparison(synth, path, docs):
    """Isolate each pitch and length once, then mix both versions with v/127 gain."""
    score = Score(path)
    if score.tpq != 480:
        raise ValueError("Expected the controlled two-passage MIDI")
    events = [
        ((t.program, t.is_drum, n.pitch, n.duration), n.time, n.velocity)
        for t in score.tracks
        for n in t.notes
    ]

    def attacks(side):
        return sorted((k[:3], t % 4800) for k, t, _ in events if t // 4800 == side)

    if attacks(0) != attacks(1) or not attacks(0):
        raise ValueError("Comparison must keep the same attacks")
    source = Score(480)
    locations = {}
    slots = {}
    now = 0
    for key in sorted({k for k, _, _ in events}):
        pg, drum, pitch, dur = key
        if (pg, drum) not in slots:
            slots[pg, drum] = Track(program=pg, is_drum=drum)
        slots[pg, drum].notes.append(Note(now * 960, dur, pitch, 95))
        locations[key] = RATE * now
        now += math.ceil(dur / 960) + 3
    for t in slots.values():
        source.tracks.append(t)
    bank = synth.render(source)
    mixed = np.zeros((2, 10 * RATE), np.float64)
    for key, t, vel in events:
        start = round(t * RATE / 960)
        sample = locations[key]
        length = round(key[3] * RATE / 960) + RATE
        tone = bank[:, sample : sample + length].copy()
        if tone.shape[1] != length:
            raise ValueError("Truncated diagnostic sample")
        fade = RATE // 50
        tone[:, -fade:] *= np.linspace(1.0, 0.0, fade)
        mixed[:, start : start + length] += tone * (vel / 127.0)
    peak = np.max(np.abs(mixed))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Invalid comparison")
    mixed *= 0.78 / peak
    target = docs / "delay-linear.mp3"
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
            str(target),
        ],
        input=mixed.T.astype("<f4").tobytes(),
        check=True,
    )
    return [rms_db(mixed[:, RATE * i : RATE * (i + 4)]) for i in (0, 5)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research/midi-audit"))
    parser.add_argument("--docs", type=Path, default=Path("docs/quality/midi"))
    parser.add_argument(
        "--auditions", type=Path, default=Path("data/research/quality/auditions")
    )
    parser.add_argument("--font", type=Path, default=Path("data/lakh-eval/muse.sf3"))
    parser.add_argument("--skip-panel", action="store_true")
    args = parser.parse_args()
    args.docs.mkdir(parents=True, exist_ok=True)
    source = args.root / "delay-comparison.mid"
    engine = Synthesizer(str(args.font), sample_rate=RATE)
    render(engine, source)
    shutil.copyfile(source.with_suffix(".mp3"), args.docs / "delay-comparison.mp3")
    print(
        "Explicit linear gain A/B, RMS in dBFS",
        comparison(engine, source, args.docs),
        flush=True,
    )
    sweep(engine, args.docs / "velocity_sweep.csv")
    if not args.skip_panel:
        panel(engine, sha(args.font), args.auditions, args.docs)
        saved_check(args.font, args.auditions, args.docs)


if __name__ == "__main__":
    main()
