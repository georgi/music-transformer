"""Small, measured excerpts for the audit. Use digest-checked source files."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from symusic import Note, Score, Track

from experiments.midi_audit import DATA, OUTPUT
from experiments.midi_choices import variants
from experiments.midi_distributions import DOCS
from experiments.midi_raw import archive_path, midi_members
from experiments.midi_replay import GRIDS, configuration
from src import compound_codec as cc

PROGRAM_EXAMPLES = ("a43547b3", "409079b8", "9ecd864a")
NOTE_EXAMPLES = {
    "185a633c": (25, 50, 4),
    "a631b5c6": (118, 72, 4),
    "71c4b667": (62, None, None),
}


def excerpt(score, spec):
    pg, pitch, anchor = spec
    tracks = [t for t in score.tracks if not t.is_drum and t.program == pg]
    if pitch is None:
        # Find the largest velocity contrast where at least three tracks agree
        # on a pitch at the same tick. Resolve ties by the earliest tick.
        keys = defaultdict(dict)
        for i, t in enumerate(tracks):
            for n in t.notes:
                keys[n.time, n.pitch][i] = n.velocity
        tick, pitch = max(
            (k for k, g in keys.items() if len(g) >= 3),
            key=lambda k: (np.ptp(list(keys[k].values())), -k[0], -k[1]),
        )
        anchor = tick / score.tpq
    start = anchor - (0.75 if pg == 25 else 0.5)

    def inside(t):
        return start <= t < start + 2

    raw = []
    for i, t in enumerate(tracks):
        notes = [
            [n.time / score.tpq, n.velocity, n.duration / score.tpq]
            for n in t.notes
            if n.pitch == pitch and inside(n.time / score.tpq)
        ]
        if notes:
            raw.append({"label": f"Source {i + 1}", "notes": notes})
    return {
        "start": start,
        "program": pg,
        "pitch": pitch,
        "tpq": score.tpq,
        "rows": raw,
    }


def note_lanes(rows, codec, steps, out, title):
    mask = rows[:, 0] == codec.note
    hits = rows[mask]
    bars = (rows[:, 0] == codec.bar).cumsum()[mask] - 1
    pos = codec.position[hits[:, 1]] - 1
    t = bars * 4 + pos / steps
    match = (codec.program[hits[:, 2]] == out["program"] + 2) & (
        hits[:, 3] == codec.vocab["Pitch_" + str(out["pitch"])]
    )
    match &= (t >= out["start"]) & (t < out["start"] + 2)
    vel = codec.velocity[hits[match, 4]].astype(int) * 16 - 1
    dur = codec.duration[hits[match, 5]] / steps
    out["rows"].append(
        {
            "label": title,
            "notes": np.column_stack([t[match], vel, dur]).tolist(),
            "steps": steps,
        }
    )


def program_example(rows, codec):
    mask = rows[:, 0] == codec.note
    pg = codec.program[rows[mask, 2]] - 2
    bar = (rows[:, 0] == codec.bar).cumsum()[mask] - 1
    n = int((rows[:, 0] == codec.bar).sum())
    return [
        [int(p), np.bincount(bar[pg == p], minlength=n).tolist()]
        for p in np.unique(pg)
        if 0 <= p < 120
    ]


def write_comparison(tok, original, bounded, path):
    """Match tempo, voices and onset keys. A single render also gives a shared gain."""
    if not np.array_equal(original[:, :4], bounded[:, :4]):
        raise ValueError("The A/B pair must have identical note keys")
    pair = Score(480)
    instruments = {}
    notes = []
    for offset, rows in ((0, original), (4800, bounded)):
        score = tok.decode(cc.decode(rows, tok.vocab).tolist())
        if 480 % score.tpq:
            raise ValueError("Unexpected tick resolution")
        scale = 480 // score.tpq
        onsets = []
        for t in score.tracks:
            key = (t.program, t.is_drum)
            if key not in instruments:
                instruments[key] = Track(program=t.program, is_drum=t.is_drum)
            for n in t.notes:
                start = int(n.time) * scale
                if start >= 3840:
                    continue
                length = min(int(n.duration) * scale, 3840 - start)
                instruments[key].notes.append(
                    Note(offset + start, length, n.pitch, n.velocity)
                )
                onsets.append((key, start, n.pitch))
        notes.append(sorted(onsets))
    if not notes[0] or notes[0] != notes[1]:
        raise ValueError("Render would change attacks")
    for t in instruments.values():
        if t.notes:
            pair.tracks.append(t)
    pair.dump_midi(path)


def build(data, root, docs):
    with np.load(root / "train_metrics.npz", allow_pickle=False) as z:
        ids = z["digest"]
        names = z["filename"]
        sources = z["source"]
        fields = {
            k: z[k]
            for k in (
                "program_events",
                "played_changes",
                "family_changes",
                "programs",
                "small_programs",
                "targets",
                "notes",
            )
        }
    wanted = defaultdict(dict)
    for h in (*PROGRAM_EXAMPLES, *NOTE_EXAMPLES):
        (i,) = np.flatnonzero(np.char.startswith(ids, h))
        wanted[sources[i]][names[i]] = i
    result = {}
    for src, pending in wanted.items():
        for name, _, blob in midi_members(archive_path(data, src), src, pending):
            i = pending.pop(name)
            h = ids[i][:8]
            raw = Score.from_midi(blob)
            if h in NOTE_EXAMPLES and any(
                (t.numerator, t.denominator) != (4, 4) for t in raw.time_signatures
            ):
                raise ValueError("This example assumes four quarter notes per measure")
            if h in NOTE_EXAMPLES:
                out = excerpt(raw, NOTE_EXAMPLES[h])
            else:
                out = {k: int(a[i]) for k, a in fields.items()}
            for steps in GRIDS if h in NOTE_EXAMPLES else (4,):
                tok, codec = configuration(steps)
                values = np.asarray(tok(Score.from_midi(blob)).ids, dtype="<u2")
                if steps == 4 and hashlib.sha256(values).hexdigest() != ids[i]:
                    raise ValueError(f"Different source for {h}")
                packed = cc.encode(values, codec.vocab)
                rows = codec.prepare(packed)
                if h in PROGRAM_EXAMPLES:
                    out["matrix"] = program_example(rows, codec)
                    assert len(out["matrix"]) == out["programs"]
                    assert (
                        sum(sum(x) < 16 for _, x in out["matrix"])
                        == out["small_programs"]
                    )
                else:
                    note_lanes(rows, codec, steps, out, f"{steps} steps")
                    if steps == 4:
                        _, bounded, _ = next(variants(packed, codec, ("bounded",)))
                        if h == "71c4b667":
                            write_comparison(
                                tok, rows, bounded, root / "delay-comparison.mid"
                            )
                        note_lanes(bounded, codec, steps, out, "4 · bounded")
            result[h] = out
            if not pending:
                break
        if pending:
            raise ValueError("Missing training examples")
    target = root / "examples.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    render(root, docs)


def render(root, docs):
    docs.mkdir(exist_ok=True, parents=True)
    data = json.loads((root / "examples.json").read_text())
    html = Path(__file__).with_suffix(".html").read_text()
    players = []
    for stem, title in [
        ("delay-linear", "Isolated samples with linear velocity gain"),
        ("delay-comparison", "Original listening-study renderer"),
    ]:
        if (docs / (stem + ".mp3")).exists():
            players.append(
                f'<p class="key">{title}</p><audio style="display:block;width:100%" controls preload="none" src="{stem}.mp3"></audio>'
            )
    panel = ""
    if players:
        panel = (
            '<div class="callout">Listen at a low volume. Both clips start with the current rule. At 0:05, the bounded version repeats the same 45 attacks. Compare levels within each clip.'
            + "".join(players)
            + "</div>"
        )
    html = html.replace("__PAIR_AUDIO__", json.dumps(panel))
    explorer = docs / "explore.html"
    if explorer.exists():
        previous = explorer.read_text()
        if "<!-- CASE_LINK -->" in previous:
            explorer.write_text(
                previous.replace(
                    "<!-- CASE_LINK -->", '<a href="cases.html">Six examples</a>'
                )
            )
    (docs / "cases.html").write_text(
        html.replace("__EXAMPLES__", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument(
        "--render", action="store_true", help="Rebuild from saved excerpts"
    )
    args = parser.parse_args()
    if args.render:
        render(args.root, args.docs)
    else:
        build(args.data, args.root, args.docs)
