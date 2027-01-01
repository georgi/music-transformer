# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["symusic==0.5.8", "numpy==1.26.4"]
# ///
"""Render a full, generated song and package its bar map and decision replay."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from symusic import Score, Synthesizer

if __package__:
    from . import render
    from .listening import pack
else:
    import render
    from listening import pack


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def marked_events(rows, names):
    """Match MIDI events to the tokenizer's four steps per notated beat."""
    time = 0.0
    marks, notes = [], []
    bar = -1
    for row in rows:
        kind = names[row[0]]
        if kind == "Bar_None":
            bar += 1
        elif kind.startswith("TimeSig_"):
            meter = kind.split("_")[1]
            n, d = map(int, meter.split("/"))
            if bar != len(marks):
                raise ValueError("Missing or repeated time signature")
            marks.append([time, meter])
            tick = 0.5 / d
            time += n * 4 * tick
        elif kind == "MASK_None":
            if bar < 0 or bar != len(marks) - 1:
                raise ValueError("Note outside a bar")
            t, pg, pitch = (int(names[k].split("_")[1]) for k in row[1:4])
            note_time = marks[-1][0] + tick * t
            if note_time >= time:
                raise ValueError("Onset outside the current meter")
            notes.append((pg, bar, t, pitch, note_time))
    if not marks or not notes:
        raise ValueError("Choose a nonempty song")
    return marks, notes


def describe(midi, cache):
    panel = json.loads((midi.parent / "panel.json").read_text())
    report = json.loads(midi.with_suffix(".json").read_text())
    if report["seed"] not in panel["seeds"]:
        raise ValueError("Seed does not belong to this panel")
    with np.load(cache, allow_pickle=False) as d:
        vocab = json.loads(str(d["vocab"]))
    with np.load(midi.with_suffix(".npz"), allow_pickle=False) as d:
        rows = d["rows"]
    if hashlib.sha256(rows.tobytes()).hexdigest() != report["rows_sha256"]:
        raise ValueError("Generated rows differ from their report")
    marks, notes = marked_events(rows, {int(i): k for k, i in vocab.items()})
    score = Score(midi)
    if len(marks) != report["bars"] or len(notes) != score.note_num():
        raise ValueError("Decoded score changed the number of bars or notes")
    expected = Counter(
        (program, pitch, round(2 * sec * score.tpq))
        for program, _, _, pitch, sec in notes
    )
    actual = Counter()
    tracks = {}
    for track in score.tracks:
        pg = -1 if track.is_drum else track.program
        actual.update((pg, note.pitch, note.time) for note in track.notes)
        tracks[pg] = {
            "program": pg,
            "name": track.name or f"Program {pg}",
            "notes": [],
        }
    if expected != actual:
        raise ValueError("MIDI onsets or programs differ from the sampler's events")
    for pg, bar, tick, pitch, _ in notes:
        tracks[pg]["notes"].append([bar, tick, pitch])
    result = {
        "midi": digest(midi),
        "weights": panel["weights_sha256"],
        "seed": report["seed"],
        "end": report["eos"],
        "bars": marks,
        "tracks": sorted(tracks.values(), key=lambda t: -len(t["notes"])),
        "notes": len(notes),
        "step": panel.get("step"),
        "events": report["events"],
    }
    replay = midi.with_suffix(".replay.json")
    if replay.is_file():
        source = json.loads(replay.read_text())
        if (
            source["weights"] != result["weights"]
            or source["midi"] != result["midi"]
            or source["score"] != digest(midi.with_suffix(".score.npz"))
        ):
            raise ValueError("Replay does not belong to this score")
        counts = Counter((bar + 1, pg) for pg, bar, *_ in notes)
        recorded = source["decisions"]
        if counts != {
            (r["bar"], r["program"]): r["notes"] for r in recorded if r["notes"]
        }:
            raise ValueError(
                "Replayed instrument counts differ from the rendered score"
            )
        result["replay"] = source["decisions"]
        result["check"] = source["diagnostics"]
        if "outline" in source:
            outline = source["outline"]
            if len(outline["details"]) not in (len(marks), len(marks) - 1):
                raise ValueError("Outline replay does not match the score")
            result["outline"] = outline
    form = midi.parent / "form.json"
    if form.exists():
        entry = json.loads(form.read_text())["songs"][str(report["seed"])]
        if entry["a"] is not None:
            result["phrases"] = [entry[k] - 1 for k in ("a", "b", "reprise")]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Destination HTML file")
    parser.add_argument("--title", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--font", type=Path, default=Path("data/lakh-eval/muse.sf3"))
    args = parser.parse_args()
    if args.out.suffix != ".html":
        parser.error("Choose an HTML destination")
    data = describe(args.midi, args.cache)
    audio = args.out.with_suffix(".mp3")
    clip = render.excerpt(
        Synthesizer(str(args.font), sample_rate=render.RATE), args.midi
    )
    render.encode(audio, [clip])
    data.update(
        title=args.title,
        model=args.model,
        guide=args.note,
        duration=clip.shape[1] / render.RATE,
        media=pack(audio),
        midiData=pack(args.midi),
    )
    template = Path(__file__).with_suffix(".html").read_text()
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(
        template.replace(
            "/*DATA*/null",
            json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
                "<", "\\u003c"
            ),
        )
    )
    tmp.replace(args.out)
    print(
        args.out,
        len(data["bars"]),
        "bars",
        data["notes"],
        "notes",
        round(data["duration"], 2),
        "seconds",
    )


if __name__ == "__main__":
    main()
