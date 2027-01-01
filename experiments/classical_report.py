"""Offline listening, MIDI collection and training charts from a single verified run."""

import argparse
import base64
import csv
import json
import struct
import subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from symusic import Score

from experiments.classical_dataset import TARGET
from experiments.openscore import sha

STUDY = Path("data/research/classical")
REFS = [
    (
        "quartet",
        "07c854e8686342d0",
        "String Quartet No. 1",
        "Ludwig van Beethoven · Op. 18 No. 1, I",
    ),
    (
        "lied",
        "0a72f12af7421906",
        "Ich stand in dunklen Träumen",
        "Clara Schumann · Op. 13 No. 1",
    ),
    (
        "orchestra",
        "ec7c8c9e8b476f5c",
        "Symphony No. 1",
        "Ludwig van Beethoven · Op. 21, I",
    ),
]
KINDS = {"StringQuartets": "Quartet", "Hauptstimme": "Orchestra", "Lieder": "Lieder"}


def encoded(data):
    return base64.b64encode(data).decode("ascii")


def name(row):
    parts = row["file"].replace("_", " ").split("/")
    work = parts[2]
    if row["source"] == "StringQuartets":
        work += " · " + row["movement"]
    else:
        section = parts[3]
        if section.isdigit():
            section = str(int(section))
        work = section if not work.strip() else work + " · " + section
    return work


def catalog(root):
    path = root / "classical-midi.zip"
    raw = path.read_bytes()
    audit = json.loads((root / "audit.json").read_text())
    if sha(path) != audit["midi_sha256"]:
        raise ValueError("Wrong archive")
    items = []
    with ZipFile(path) as z, (root / "catalog.csv").open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            info = z.getinfo(row["midi"])
            start = info.header_offset
            n, e = struct.unpack_from("<HH", raw, start + 26)
            if info.compress_type != 8:
                raise ValueError("Expected deflate")
            items.append(
                [
                    row["composer"].replace("_", " "),
                    name(row),
                    KINDS[row["source"]],
                    row["split"],
                    int(row["bars"]),
                    int(row["notes"]),
                    start + 30 + n + e,
                    info.compress_size,
                    row["digest"][:12],
                ]
            )
    return items, encoded(raw), audit


def preview(path, title, subtitle, source, detail):
    audio = path.with_suffix(".mp3")
    duration = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio),
            ]
        )
    )
    score = Score(path).to("second")
    stacks = Counter(
        (t.name, n.time)
        for t in score.tracks
        if t.name.startswith("Voice ")
        for n in t.notes
    )
    warning = ""
    if stacks and max(stacks.values()) > 2:
        (_, at), count = stacks.most_common(1)[0]
        warning = f"At {int(at) // 60}:{int(at) % 60:02d} the vocal part plays {count} notes at once."
    if source == "Model" and score.time_signatures:
        first = score.time_signatures[0]
        meter = f"{first.numerator}/{first.denominator}"
        if len(score.time_signatures) == 1:
            title += f" in {meter}"
        else:
            detail = f"Opens in {meter} · {detail}"
    voices = []
    for track in score.tracks:
        notes = [
            [
                round(n.time, 3),
                round(min(n.duration, duration - n.time), 3),
                n.pitch,
                n.velocity,
            ]
            for n in track.notes
            if n.time < duration
        ]
        if notes:
            voices.append([track.name, notes])
    if not voices:
        raise ValueError("Nothing to play")
    return {
        "title": title,
        "subtitle": subtitle,
        "source": source,
        "detail": detail,
        "warning": warning,
        "seconds": duration,
        "excerpt": duration < score.end(),
        "voices": voices,
        "midi": encoded(path.read_bytes()),
        "mp3": encoded(audio.read_bytes()),
        "filename": path.stem,
    }


def ensemble(parts):
    roles = [part.rsplit(" ", 1)[0] for part in parts]
    if sorted(roles) == ["Cello", "Viola", "Violin", "Violin"]:
        return "String quartet"
    if sorted(roles) == ["Piano", "Voice"]:
        return "Voice and piano"
    if len(roles) > 6:
        return f"Ensemble of {len(roles)} parts"
    return ", ".join(dict.fromkeys(roles))


def build(root, study, run, output, generated, *, render_refs=False, diagnostics=None):
    items, archive, audit = catalog(root)
    info = json.loads((run / "run.json").read_text())
    if info["corpus"] != audit["npz_sha256"]:
        raise ValueError("Stale training run")
    weights = {}
    results = []
    for folder in generated:
        meta = json.loads((folder / "samples.json").read_text())
        if (
            meta["corpus"] != info["corpus"]
            or weights.setdefault(str(meta["step"]), meta["weights"]) != meta["weights"]
        ):
            raise ValueError("Wrong checkpoint")
        for s in sorted(meta["outputs"], key=lambda row: row["end"] != "complete"):
            if not s.get("midi"):
                continue
            path = folder / s["midi"]
            title = ensemble(s["parts"])
            label = f"Seed {s['seed']} · Step {meta['step']:,}"
            if meta["length"]:
                label += f" · {meta['length']} bars requested"
            else:
                label += " · Model chose length"
            limited = bool(meta.get("part_limits"))
            if meta.get("meter_mass"):
                label += " · Meter correction"
            elif limited:
                label += " · Part limits on"
            ending = {
                "continuation": "Model requested another section",
                "complete": "End of score",
                "context_limit": "Context limit",
            }[s["end"]]
            detail = f"{s['notes']:,} notes · {s['bars']} bars · {ending}"
            item = preview(path, title, label, "Model", detail)
            item["finished"] = s["end"] == "complete"
            item["seed"] = s["seed"]
            item["step"] = meta["step"]
            item["length"] = meta["length"]
            item["filename"] = f"classical-{meta['step']}-{s['seed']}"
            item["limited"] = limited
            item["meterMass"] = bool(meta.get("meter_mass"))
            if limited:
                item["filename"] += "-limited"
                item["redraws"] = sum(s["redraws"].values())
            if item["meterMass"]:
                item["filename"] += "-meter"
            results.append(item)
    with ZipFile(root / "classical-midi.zip") as z, (root / "catalog.csv").open() as f:
        train = {
            r["digest"][:16]: r for r in csv.DictReader(f) if r["split"] == "train"
        }
        for key, prefix, title, subtitle in REFS:
            r = train[prefix]
            dest = study / "audition" / (key + ".mid")
            if render_refs:
                from experiments.classical_audio import render, save

                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(r["midi"]))
                save(render(Score(dest), 28), dest.with_suffix(".mp3"))
            if z.read(r["midi"]) != dest.read_bytes():
                raise ValueError("Stale reference")
            detail = f"{int(r['notes']):,} notes · {r['bars']} bars · OpenScore"
            results.append(preview(dest, title, subtitle, "Source", detail))
    history = [
        json.loads(line) for line in (run / "compound.jsonl").read_text().splitlines()
    ]
    points = [
        [r["step"], r.get("train_loss"), r.get("validation_loss")]
        for r in history
        if r.get("train_loss") is not None or r.get("full")
    ]
    test = run / "evaluation" / "test.json"
    held = None
    panels = {}
    if diagnostics:
        study_data = json.loads(diagnostics.read_text())
        if study_data["corpus"] != info["corpus"] or any(
            weights.get(step) != digest
            for step, digest in study_data["weights"].items()
        ):
            raise ValueError("Sample comparison has different weights or data")
        for key, group in study_data["groups"].items():
            length, model = key.split("/")
            panels.setdefault(length, {})[model] = group["summary"]
    if test.is_file():
        val = json.loads(test.read_text())
        if val["weights"] != sha(run / "best.pt") or val["corpus"] != info["corpus"]:
            raise ValueError("Test weights changed")
        held = val["results"]["all"]["bits_per_note"]
    payload = {
        "pieces": results,
        "catalog": items,
        "points": points,
        "test": held,
        "panels": panels,
        "totals": audit["statistics"],
        "steps": info["command"][info["command"].index("--steps") + 1],
    }
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace(
        "__PAYLOAD__",
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace(
            "<", "\\u003c"
        ),
    ).replace("__ARCHIVE__", archive)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(page)
    print(
        output,
        len(items),
        "scores",
        len(results),
        "playable excerpts",
        len(points),
        "measurements",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=TARGET)
    p.add_argument("--study", type=Path, default=STUDY)
    p.add_argument("--run", type=Path, default=STUDY / "score-v1")
    p.add_argument("--output", type=Path, default=STUDY / "study.html")
    p.add_argument("--samples", nargs="*", type=Path, default=[])
    p.add_argument("--diagnostics", type=Path)
    p.add_argument(
        "--render-refs",
        action="store_true",
        help="Extract and render source excerpts from the training archive",
    )
    args = p.parse_args()
    build(
        args.root,
        args.study,
        args.run,
        args.output,
        args.samples,
        render_refs=args.render_refs,
        diagnostics=args.diagnostics,
    )
