"""Bundle the classical comparison for offline listening, including raw MIDI pairs."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from symusic import Score

from experiments.classical_build import codec
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import export_sample


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def index(reports, followups):
    a, b = reports
    held = a["test"]
    page = [
        "# Score studies · Qwen3 and Llama",
        "",
        "Extract this folder first. All four HTML pages work offline. The audio and MIDI downloads inside the listening pages work without Python.",
        "",
        "1. [Listen blind](qwen3-listen.html). Try switching at bar 17 in the quartet, song and symphony. The last two pairs start with no music supplied.",
        "2. [Change a reference](qwen3-cue.html). Play both versions of the quartet and expand the activation experiment.",
        "3. [Compare learning curves](qwen3-curves.html). Select a training seed and zoom in on the last 2,000 updates.",
        "4. [Explore the attention maps](qwen3-maps.html). Pick a passage and select a head in either decoder. Check what happens when the whole model loses direct attention to the first 48 bars.",
        "",
        "## Prediction",
        "",
        "We pretrained both 29-million-parameter decoders from scratch on 1,537 classical movements. Each saw the same musical events in the same order within each training seed. Lower loss is better.",
        "",
        "| Bits per sounding note | Llama | Qwen3 |",
        "|---|---:|---:|",
    ]
    for name, row in (
        ("Validation, seed 37", a["validation"]),
        ("Validation, seed 71", b["validation"]),
        ("Test, seed 37", held),
    ):
        page.append(
            f"| {name} | {row['baseline']['bits_per_note']:.4f} | {row['qwen3']['bits_per_note']:.4f} |"
        )
    page.extend(
        [
            "",
            "## Recalling a melody",
            "",
            "The detector needs the same pitch intervals and onset spacings over eight single-note onsets in one part at least eight bars apart. Transposition is allowed. A repeated accompaniment can count. An embellished theme can be missed.",
            "",
            "| At least one detected return | Llama | Qwen3 |",
            "|---|---:|---:|",
        ]
    )
    for seed, report in zip((37, 71), reports, strict=True):
        for length, panel in report["panels"].items():
            counts = [
                f"{panel['summary'][arm]['totals']['any_return']} / {panel['summary'][arm]['pieces']}"
                for arm in ("baseline", "qwen3")
            ]
            page.append(f"| {length} bars, seed {seed} | {counts[0]} | {counts[1]} |")
    page.extend(
        [
            "",
            "Among 66 written validation openings of 48 bars, 52 had a return. Different unprompted players may choose different instruments on a shared random seed. The separate opening study uses identical music through bar 16 and tests only returns that cross that boundary.",
            "",
            "| Same 66 prompts, training seed 37 | Llama | Qwen3 | Written |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, study, metric in [
        ("Instruments and meter supplied, return anywhere", "ensembles", "anywhere"),
        ("First 16 bars supplied, answer in the last 32", "openings", "return"),
        ("First 16 bars supplied, answer transposed", "openings", "shifted"),
    ]:
        counts = followups[study][metric]
        page.append(
            f"| {label} | {counts['baseline']} | {counts['qwen3']} | {counts['written']} |"
        )
    page.extend(
        [
            "",
            "The strongest evidence favors Qwen3 for predicting notes. The generations give no consistent advantage in bringing back earlier music. The two follow-ups use a separate definition of a return across the boundary. The first eight notes must fit entirely inside the opening and the reply must start after bar 16.",
            "",
            "## Hear the returns",
            "",
            "Start with [the first violin](supplement/theme-5512-solo.mp3), then [the quartet](supplement/theme-5512.mp3). The opening comes from Emilie Mayer. After the pause, Qwen3 plays the same eight notes an octave higher. The notes after that phrase diverge. In the corresponding MIDI, the first 16 bars are supplied and the next 32 are generated.",
            "",
            "The other two transposed examples use Haydn (5505) and Schumann (5562) openings. Each theme file starts with the written excerpt and switches to the generated music after a pause. A match can be a scale. For a piece generated from only an instrument list and meter, try [the quartet in triple meter](supplement/sample-501.mp3).",
            "",
            "For a change of texture, listen to [13 seconds of the orchestra](supplement/sample-339-excerpt.mp3). Qwen3 chose all the parts and meter in this [48-bar generation](supplement/sample-339.mp3). The [MIDI](seed-71/Qwen3/48-bars/sample-339.mid) and score are in the seed 71 panel. This example was chosen for its unusually large ensemble.",
            "",
            "## Files",
            "",
            "* Each training seed has the recorded losses in CSV, the measured results in JSON and matching MIDI and raw score files for each length and sampling seed. In the results, baseline means Llama.",
            "* [Find a piece by composer](supplement/openings.csv). Both supplementary panels use the same 66 validation movements from 27 works. In opening-panel, the first 16 bars are written and the last 32 generated. In ensemble-panel the model gets only the length, instruments and starting meter. Both folders use baseline for Llama.",
            "* The public-domain score transcriptions come from OpenScore Lieder, OpenScore String Quartets and Hauptstimme. The earlier label in the quartet demonstration is a diagnostic change. Ordinary generations use the latest copy.",
            "* The MIDI renderings use synthesized instruments at 100 BPM. Model weights and the training collection are separate from this listening package.",
            "",
        ]
    )
    return "\n".join(page)


def paired_files(archive, root, work):
    """Include both follow-ups, keeping each score beside its playable MIDI."""
    manifest = (TARGET / "manifest.jsonl").read_text().splitlines()
    names = {r["digest"]: r for r in map(json.loads, manifest)}
    c = codec()
    index = io.StringIO()
    rows = csv.writer(index)
    rows.writerow(["seed", "work", "movement", "collection"])
    titles = {}
    results = {}
    trial = read(root / "qwen3-trial.json")
    for experiment, folder, given in (
        ("openings", "opening-panel", 16),
        ("ensembles", "ensemble-panel", 0),
    ):
        panel = read(root / f"qwen3-{experiment}.json")
        results[experiment] = panel["summary"]
        if panel["given"] != given or any(
            panel[k] != trial[k] for k in ("corpus", "weights")
        ):
            raise ValueError(f"{experiment} does not match the main study")
        for item in panel["pieces"]:
            seed = item["seed"]
            if given:
                record = names[item["piece"]]
                titles[seed] = item["piece"]
                rows.writerow(
                    [
                        seed,
                        record["work"].replace("_", " "),
                        record["movement"],
                        item["source"],
                    ]
                )
            elif titles[seed] != item["piece"]:
                raise ValueError("Unpaired ensemble and opening")
            for arm in ("baseline", "qwen3"):
                name = f"{folder}/{arm}/{seed}.npz"
                path = root / name
                if item[arm]["file"] != name or digest(path) != item[arm]["sha256"]:
                    raise ValueError(f"Different supplementary sample {name}")
                with np.load(path, allow_pickle=False) as data:
                    packed = c.decode(data["score"], partial=True)
                if (packed[:, 0] == c.bar).sum() != item[arm]["bars"]:
                    raise ValueError("Changed bar count")
                midi = Path(work) / "sample.mid"
                export_sample(packed, c, midi)
                dest = "Score-Qwen3/supplement/" + name
                archive.write(path, dest)
                archive.write(midi, dest.removesuffix(".npz") + ".mid")
    archive.writestr("Score-Qwen3/supplement/openings.csv", index.getvalue())
    return results


def bundle(root):
    root = root.resolve()
    reports = []
    with TemporaryDirectory(dir=root) as work:
        tmp = Path(work) / "study.zip"
        with zipfile.ZipFile(
            tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as z:

            def add(name, path):
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f"Outside study directory {path}")
                z.write(path, "Score-Qwen3/" + name)

            for filename in (
                "qwen3-listen.html",
                "qwen3-curves.html",
                "qwen3-cue.html",
                "qwen3-maps.html",
            ):
                add(filename, root / filename)
            for filename in (
                "qwen3-plan.md",
                "qwen3-opening-plan.md",
                "qwen3-ensemble-plan.md",
                "qwen3-alignment-plan.md",
                "qwen3-aliases.json",
                "qwen3-batches.json",
                "qwen3-openings.json",
                "qwen3-ensembles.json",
            ):
                add("supplement/" + filename, root / filename)
            for suffix in (".mid", ".mp3"):
                name = "sample-501" + suffix
                add("supplement/" + name, root / "qwen3-quartet" / name)
            for name in ("sample-339.mp3", "sample-339-excerpt.mp3"):
                add("supplement/" + name, root / "seed71" / "qwen3-panel-48-5" / name)
            openings = read(root / "qwen3-openings.json")
            for row in openings["pieces"]:
                if not row["qwen3"]["shifted"]:
                    continue
                stem = f"theme-{row['seed']}"
                info = read(root / "qwen3-audio" / (stem + ".json"))
                if (
                    info["sha256"] != row["qwen3"]["sha256"]
                    or info["weights"] != openings["weights"]["qwen3"]
                    or not info["shift"]
                ):
                    raise ValueError(f"Different transposed answer for {stem}")
                for suffix in (".mid", ".mp3", "-solo.mp3", ".json"):
                    add(
                        "supplement/" + stem + suffix,
                        root / "qwen3-audio" / (stem + suffix),
                    )
            add("supplement/handoff.json", root / "continuations" / "handoff.json")
            add(
                "supplement/quartet-comparison.mp3",
                root / "continuations" / "relabel" / "quartet.mp3",
            )
            # Include the longest-gap pair from the most detected returns at
            # each length, with the original note locations and full audio.
            study = read(root / "qwen3-trial.json")
            for panel in study["panels"].values():
                example = max(panel["pieces"]["qwen3"], key=lambda x: x["return_bars"])
                title = "qwen3-" + str(example["id"])
                info = read(root / "qwen3-audio" / (title + ".json"))
                if (
                    info["sha256"] != example["sha256"]
                    or info["weights"] != study["weights"]["qwen3"]
                ):
                    raise ValueError("Selected audio differs from trial")
                for suffix in (".mp3", ".json"):
                    add(
                        "supplement/" + title + suffix,
                        root / "qwen3-audio" / (title + suffix),
                    )
                if example["return_bars"]:
                    clip = f"return-{example['id']}.mp3"
                    add("supplement/" + clip, root / "qwen3-audio" / clip)
            for n, path in [(37, root), (71, root / "seed71")]:
                base = f"seed-{n}/"
                report = read(path / "qwen3-comparison.json")
                trial = read(path / "qwen3-trial.json")
                if trial["weights"] != report["weights"] or ("test" in report) != (
                    n == 37
                ):
                    raise ValueError("Mismatched panels or test use")
                reports.append(report)
                for filename in [
                    "qwen3-comparison.json",
                    "qwen3-trial.json",
                    "qwen3-contexts.json",
                    "qwen3-alias-probe.json",
                ]:
                    add(base + filename, path / filename)
                for player, folder, label in [
                    ("baseline", "score-v1", "Llama"),
                    ("qwen3", "qwen3-v1", "Qwen3"),
                ]:
                    if digest(path / folder / "best.pt") != report["weights"][player]:
                        raise ValueError("Selected weights have changed")
                    add(base + label + "/loss.csv", path / folder / "loss.csv")
                    add(
                        base + label + "/metrics.jsonl", path / folder / "metrics.jsonl"
                    )
                    for probe in ("alignment", "attention", "history", "recall"):
                        name = probe + ".json"
                        add(
                            base + label + "/" + name,
                            path / folder / "evaluation" / name,
                        )
                    for length, part in trial["panels"].items():
                        for row in part["pieces"][player]:
                            source = path / row["file"]
                            if digest(source) != row["sha256"]:
                                raise ValueError(
                                    f"Generated score changed for {source}"
                                )
                            dest = base + label + "/" + length + "-bars/" + source.stem
                            add(dest + ".npz", source)
                            if row["notes"]:
                                midi = source.with_suffix(".mid")
                                if not Score(midi).tracks:
                                    raise ValueError("Empty rendering")
                                add(dest + ".mid", midi)
            if reports[0]["corpus"] != reports[1]["corpus"]:
                raise ValueError("Different musical material")
            followups = paired_files(z, root, work)
            z.writestr("Score-Qwen3/README.md", index(reports, followups))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("Failed archive verification")
            print(len(z.namelist()), "files", tmp.stat().st_size, "bytes")
        tmp.replace(root / "qwen3-study.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research/classical"))
    bundle(parser.parse_args().root)
