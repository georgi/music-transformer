"""Verify Colab results and add the candidate to the local research reports."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from experiments import colab_checks, guide_gate, paired_loss
from experiments.colab import sha
from experiments.compare import read, write


def publish(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Different results already exist in {path}")
    else:
        write(path, payload)


def check_control(previous, current, arm):
    """Compare the repeated control to a prior evaluation, song for song."""
    for key in ("split", "corpus", "precision", "excluded_song_ids"):
        if previous[key] != current[key]:
            raise ValueError("Incompatible validation sets")
    a, b = [v["models"][arm] for v in (previous, current)]
    if a["weights_sha256"] != b["weights_sha256"] or a["step"] != b["step"]:
        raise ValueError("Control checkpoint changed")
    x, y = a["per_song"], b["per_song"]
    if x["notes"] != y["notes"]:
        raise ValueError("Different notes for the repeated control")
    notes = np.asarray(x["notes"])
    errors = (np.asarray(y["bits"]) - np.asarray(x["bits"])) / notes
    result = {
        "songs": len(notes),
        "change": float(np.average(errors, weights=notes)),
        "max_absolute_song_change": float(abs(errors).max()),
    }
    if not np.all(np.isfinite(errors)) or result["max_absolute_song_change"] > 0.001:
        raise ValueError(f"Check numerical agreement of repeated control {result}")
    return result


def collect(root):
    folder = root / "checks"
    saved = read(folder / "completed.json")
    cfg = saved["selection"]
    name = cfg["candidate"]
    if (
        name != root.name
        or sha(root / "best.pt") != cfg["weights"][name]
        or sha(folder / "assess.zip") != saved["bundle"]
        or sha(folder / "results.zip") != saved["sha256"]
    ):
        raise ValueError("Checkpoint or validation archive changed")
    with zipfile.ZipFile(folder / "assess.zip") as z:
        if json.loads(z.read("selection.json")) != cfg:
            raise ValueError("Wrong validation selection")
    with zipfile.ZipFile(folder / "results.zip") as z:
        records = {k: json.loads(z.read(k)) for k, _ in colab_checks.tasks(cfg)}
    colab_checks.verify(cfg, records)
    if any(read(folder / k) != v for k, v in records.items()):
        raise ValueError("Extracted outputs differ from the verified archive")
    data = records["validation.json"]
    control = next(iter(cfg["weights"]))
    joint = cfg["checks"] == "arranger"
    target = f"{name}+{control}" if joint else name
    if control != name:
        path = root.parent / control / "validation.json"
        if path.is_file():
            repeat = check_control(read(path), data, control)
            print("Repeated control", control, repeat)
            publish(folder / "parity.json", repeat)
        comparison = paired_loss.compare(data, control, data, target)
        comparison.update(
            {k: data[k] for k in ("split", "corpus", "precision", "sample")}
        )
        publish(root / "comparison.json", comparison)
        print(target, comparison["no_exact_overlap"]["metrics"]["overall"])
        if cfg["checks"] == "outline" and name in ("binding", "echo"):
            gate = guide_gate.compare(
                records[f"{control}/guide.json"],
                records[f"{name}/guide.json"],
                control=control,
                candidate=name,
            )
            publish(root / "gate.json", gate)
            print("Action", gate["summary"]["brier_change"])
    for k, record in records.items():
        if k.startswith(name + "/"):
            publish(root / Path(k).name, record)
    # Keep both checkpoints for the joint model. Only the complete combination
    # is comparable with systems paying for headers and notes together.
    if joint:
        if target not in data.get("combined", {}):
            raise ValueError("Need a pretrained player and arranger")
        report = dict(data, report_models=[target])
    else:
        report = dict(data, models={name: data["models"][name]})
    publish(root / "validation.json", report)
    return cfg


def panels(root, config):
    folder = root / "checks" / "panels"
    received = read(folder / "received.json")
    archive = folder.parent / "panels.zip"
    if sha(archive) != received["sha256"]:
        raise ValueError("Panel archive changed")
    with zipfile.ZipFile(archive) as z:
        for arm in config["study"]["arms"]:
            if arm["name"] != root.name:
                continue
            src = folder / root.name / arm["folder"]
            dest = root / arm["folder"]
            members = [k for k in z.namelist() if folder / Path(k).parent == src]
            if not members or not any(k.endswith("/panel.json") for k in members):
                raise ValueError("Missing selected panel")
            for k in members:
                output = dest / Path(k).name
                data = z.read(k)
                if (folder / k).read_bytes() != data or (
                    output.exists() and output.read_bytes() != data
                ):
                    raise ValueError(f"Different data for {output}")
            dest.mkdir(exist_ok=True)
            for k in members:
                output = dest / Path(k).name
                if not output.exists():
                    shutil.copyfile(folder / k, output)
            print("Verified", len(members), "files in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--panels", action="store_true")
    args = parser.parse_args()
    selection = collect(args.run)
    if args.panels:
        panels(args.run, selection)
