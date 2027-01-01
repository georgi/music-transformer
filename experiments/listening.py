# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["symusic==0.5.8", "numpy==1.26.4"]
# ///
"""Build a portable, offline audio comparison from selected model MIDIs."""

import argparse
import base64
import hashlib
import json
import tempfile
from pathlib import Path

from symusic import Score, Synthesizer

if __package__:
    from . import render
else:
    import render


def pack(src):
    return base64.b64encode(src.read_bytes()).decode("ascii")


def roll(score, start, duration):
    """Use the exact MIDI used for rendering. The clock is in seconds."""
    scale = 0.5 / score.tpq
    stop = start + duration
    tracks = []
    for track in score.tracks:
        notes = []
        for note in track.notes:
            a = note.time * scale
            b = (note.time + note.duration) * scale
            if a < stop and b > start:
                notes.append(
                    [
                        round(1000 * (a - start)),
                        round(1000 * (b - start)),
                        note.pitch,
                        note.velocity,
                    ]
                )
        if notes:
            tracks.append(
                {
                    "name": track.name
                    or ("Drums" if track.is_drum else f"Program {track.program}"),
                    "drum": track.is_drum,
                    "notes": notes,
                    "program": track.program,
                }
            )
    tracks.sort(key=lambda t: (t["drum"], -len(t["notes"]), t["program"]))
    # The tokenizer emits a meter for each bar. MIDI can merge consecutive
    # identical meters, so reconstruct the intervening bar lines here.
    changes = {t.time: (t.numerator, t.denominator) for t in score.time_signatures}
    clock, bars, number = 0, [], 1
    num, den = 4, 4
    while clock * scale < stop + 0.001:
        num, den = changes.get(clock, (num, den))
        step = score.tpq * 4 * num // den
        if step <= 0:
            raise ValueError("Invalid meter")
        if (clock + step) * scale > start:
            bars.append([round(1000 * (clock * scale - start)), number, f"{num}/{den}"])
        clock += step
        number += 1
    return tracks, bars


def build(root, manifest, out, font):
    data = json.loads(manifest.read_text())
    synth = Synthesizer(str(font), sample_rate=render.RATE)
    if len({d["id"] for d in data}) != len(data):
        raise ValueError("Comparison IDs must be unique")
    for group in data:
        for i, take in enumerate(group["takes"]):
            path = root / take["midi"]
            report = json.loads(path.with_suffix(".json").read_text())
            panel = json.loads((path.parent / "panel.json").read_text())
            if report["seed"] not in panel["seeds"]:
                raise ValueError(f"{path} missing from panel")
            score = Score(path)
            if score.note_num() != report["midi_notes"]:
                raise ValueError(f"MIDI changed after generation for {path}")
            clip = render.excerpt(synth, path, take["start"], take["seconds"])
            duration = clip.shape[1] / render.RATE
            tracks, bars = roll(score, take["start"], duration)
            with tempfile.TemporaryDirectory() as work:
                tmp = Path(work) / "excerpt.mp3"
                render.encode(tmp, [clip])
                media = pack(tmp)
            take.update(
                media=media,
                tracks=tracks,
                bars=bars,
                length=round(duration, 4),
                seed=report["seed"],
                midiData=pack(path),
                events=report["events"],
                digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                weights=panel["weights_sha256"],
                eos=report["eos"],
                totalBars=report["bars"],
            )
            if panel.get("intervention") == "single_pitch":
                trial = report["trial"]
                if (
                    trial["query"] != panel["query"]
                    or trial["delta"] != panel["delta"]
                    or report["intervention"] != path.stem
                    or report["isolated"] != panel["isolated"]
                ):
                    raise ValueError(f"Inconsistent pitch intervention for {path}")
                take["intervention"] = (
                    "Isolated pair" if report["isolated"] else "Full mix"
                )
                take["intervention"] += f" through bar {trial['bar']}"
            if take.get("replay", False):
                trace = json.loads(path.with_suffix(".replay.json").read_text())
                digest = hashlib.sha256(path.with_suffix(".score.npz").read_bytes())
                if (
                    trace["midi"] != take["digest"]
                    or trace["weights"] != take["weights"]
                    or trace["score"] != digest.hexdigest()
                ):
                    raise ValueError(f"Stale score replay for {path}")
                names = {
                    -1 if tr.is_drum else tr.program: tr.name
                    for tr in score.tracks
                    if tr.name
                }
                window = {bar[1] for bar in bars}
                choices = []
                for d in trace["decisions"]:
                    if d["bar"] in window:
                        pg = d["program"]
                        d["name"] = names.get(
                            pg, "Drums" if pg == -1 else f"Program {pg}"
                        )
                        choices.append(d)
                take["replay"] = {
                    "diagnostics": trace["diagnostics"],
                    "decisions": choices,
                }
            if group.get("activations"):
                traced = root / "listen" / "traces" / f"{group['id']}-{i}.json"
                trial = json.loads(traced.read_text())
                if (
                    trial["weights"] != take["weights"]
                    or trial["midi"] != take["digest"]
                    or trial["start"] != take["start"]
                    or trial["seconds"] != take["seconds"]
                    or trial["error"] > 0.0001
                ):
                    raise ValueError(f"Mismatched activation trace for {path}")
                # Show one pitch per simultaneous onset, selected by attention
                # weight without inspecting the measured change in probability.
                moments = {}
                for event in trial["records"]:
                    t = event["target"][0]
                    if t not in moments or event["weight"] > moments[t]["weight"]:
                        moments[t] = event
                take["activation"] = {
                    "layer": trial["layer"],
                    "head": trial["head"],
                    "moments": [moments[t] for t in sorted(moments)],
                }
    template = Path(__file__).with_name("listening.html").read_text()
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        template.replace(
            "/*DATA*/null",
            json.dumps(
                data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).replace("<", "\\u003c"),
        )
    )
    tmp.replace(out)
    print(
        out,
        len(data),
        "comparisons",
        sum(len(g["takes"]) for g in data),
        "clips",
        out.stat().st_size,
        "bytes",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_suffix(".json")
    )
    parser.add_argument("--font", type=Path, default=Path("data/lakh-eval/muse.sf3"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/research/listen/index.html")
    )
    args = parser.parse_args()
    build(args.root, args.manifest, args.out, args.font)


if __name__ == "__main__":
    main()
