"""Build a listening comparison for one bar of model-generated guitar.

Use the same symusic environment and SoundFont as experiments/render.py.
The exported HTML is self-contained. It includes all draws, even identical
ones and those with no attack after the supplied chord.
"""

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from symusic import Note, Score, Synthesizer, Track

try:
    from . import render
except ImportError:
    import render

RATE = render.RATE
ARMS = ("major", "minor", "value", "key", "softer")
EXAMPLE = "864018"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(events):
    s = Score(480)
    guitar = Track(name="Electric Guitar (jazz)", program=26)
    for tick, pitch, velocity, duration in events:
        guitar.notes.append(Note(120 * tick, 120 * duration, pitch, velocity))
    s.tracks.append(guitar)
    return s


def waveform(synth, events):
    """Keep all the attacks, allowing the last note to ring past the bar."""
    data = synth.render(score(events))
    if not np.isfinite(data).all() or np.max(np.abs(data)) < 1e-8:
        raise ValueError("Invalid synthesized guitar")
    y = np.zeros((2, round(RATE * 2.45)), dtype=np.float32)
    n = min(y.shape[1], data.shape[1])
    y[:, :n] = data[:, :n]
    y[:, -8820:] *= np.linspace(1, 0, 8820)
    return y


def b64(blob):
    return base64.b64encode(blob).decode()


def payload(audio, events):
    result = subprocess.run(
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
            "-ac",
            "1",
            "-ar",
            "32000",
            "-b:a",
            "96k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        input=audio.T.astype("<f4", copy=False).tobytes(),
        capture_output=True,
        check=True,
    )
    return {
        "midi": b64(score(events).dumps_midi()),
        "audio": b64(result.stdout),
        "events": events,
    }


def bake(file, font, out):
    doc = json.loads(file.read_text())
    if (
        doc["version"] != 1
        or doc["seeds"] != list(range(864001, 864065))
        or doc["prior"] != digest(file.with_name("chord-memory.json"))
        or doc["head"] != "8.2"
    ):
        raise ValueError("Need the recorded Dynamics interventions")
    arms = doc["arms"]
    library = {}
    rows = []
    for seed in map(str, doc["seeds"]):
        takes = {arm: arms[arm]["events"][seed] for arm in ARMS}
        for arm in ("key", "value"):
            # Six notes are supplied. The sampler can strike a higher pitch
            # on tick zero before moving on. Those notes belong to the model.
            if takes[arm][:6] != takes["minor"][:6]:
                raise ValueError("An activation edit changed the supplied notes")
        row = {"seed": seed}
        for arm, notes in takes.items():
            signature = tuple(map(tuple, notes))
            row[arm] = library.setdefault(signature, len(library))
        rows.append(row)
    synth = Synthesizer(str(font), sample_rate=RATE)
    # One common gain for the entire collection, including the softer version.
    peak = 0.0
    for events in library:
        peak = max(peak, float(np.abs(waveform(synth, events)).max()))
    gain = 0.9 / peak
    for seed, tag in ((EXAMPLE, "third"), ("864005", "rhythm")):
        clips = [gain * waveform(synth, arms[arm]["events"][seed]) for arm in ARMS[:3]]
        render.encode(out / f"guitar-{tag}.mp3", clips, pause=0.5)
    clips = []
    for k, events in enumerate(library):
        audio = gain * waveform(synth, events)
        if np.max(np.abs(audio)) > 1:
            raise ValueError("Peak drifted between renders")
        clips.append(payload(audio, events))
        if k % 32 == 0:
            print(k, len(library), flush=True)
    return {
        "sha": digest(file),
        "font": digest(font),
        "draws": rows,
        "clips": clips,
        "means": {arm: arms[arm]["summary"] for arm in ARMS},
        "n": int(EXAMPLE) - doc["seeds"][0],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/research"))
    p.add_argument("--font", type=Path, default=Path("data/lakh-eval/muse.sf3"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--render-only", action="store_true")
    args = p.parse_args()
    file = args.root / "augmented" / "chord-reply.json"
    out = args.root / "listen"
    out.mkdir(parents=True, exist_ok=True)
    if args.cache and args.cache.exists():
        doc = json.loads(args.cache.read_text())
        if doc["sha"] != digest(file) or doc["font"] != digest(args.font):
            raise ValueError("Cache belongs to a different study or SoundFont")
    else:
        doc = bake(file, args.font, out)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            args.cache.write_text(json.dumps(doc, separators=(",", ":")))
    if args.render_only:
        return
    doc["memory"] = {}
    for key in ("augmented", "score", "scale"):
        trace = json.loads((args.root / key / "chord-memory.json").read_text())
        if trace["max_error"] > 2e-4 or trace["sample"] != digest(
            file.parent / "listening" / "sample-7.score.npz"
        ):
            raise ValueError("Unverified forecast replay")
        doc["memory"][key] = {
            k: trace[k]
            for k in ("bar", "tick", "attention", "head", "forecasts", "split")
        }
    template = Path(__file__).with_name("chord_player.html").read_text()
    page = out / "guitar-memory.html"
    page.write_text(
        template.replace("__DATA__", json.dumps(doc, separators=(",", ":")))
    )
    print(page, len(doc["draws"]), len(doc["clips"]), page.stat().st_size)


if __name__ == "__main__":
    main()
