"""Publish the recorded pretraining curves and matched generation results offline."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.compare import MEDIANS, read
from experiments.paired_loss import paired_bits
from training_stats import events

NAMES = {
    "v2": "Compound v2",
    "unique": "Deduplicated",
    "ordered": "Sorted",
    "score": "Score",
    "outline": "Outline",
    "vertical": "Vertical",
    "pointer": "Part pointer",
    "binding": "Outline with direct choice",
    "profile": "Reuse profile",
    "scale": "Score · 66M",
    "arranger": "Arranger",
    "echo": "Outline with editable parts",
    "onsets": "Score with onset sizes",
    "expanded": "Score with rewritten context",
    "reprise": "Score with expressive repeats",
    "forecast": "Score with bar forecasts",
    "passage": "Score with four-bar cues",
    "long": "Score · 66M, extended pretraining",
    "large": "Score · 16 layers, width 768",
    "scale94": "Score · 94M",
    "musical": "Score · Musical coordinates",
    "augment": "Score · Transposition",
    "augmented": "Score · Dynamics augmentation",
    "handoff": "Score · Melody handoffs",
}
POLICIES = {
    "development": "Base",
    "ramp": "Instrument prior",
    "rampcool": "Cooler notes",
    "cue": "One head +4",
    "cue8": "One head +8",
    "cue12": "Head 2 +12",
    "cue86": "Layer 8 head 6 +12",
    "h412": "Head 4 +12",
    "scale": "Head ×1.5",
    "joint8": "Two heads +8",
    "joint12": "Two heads +12",
    "jointnop": "Two heads +12, no prior",
    "canonical": "Enforce order",
    "dev": "Base",
    "modest": "All references +0.6",
    "bias": "All references +1.5",
    "distant": "Distant references +1.5",
    "fresh": "Distant +1.5, penalize repeat visits",
    "tail": "Reduce oversized chords",
    "fresh-tail": "Distant returns and smaller chords",
    "drums": "Distant bonus and visit cost on drums",
    "pitched": "Distant bonus and visit cost on pitched parts",
    "freshcool": "Distant and visit cost, notes at 0.85",
    "align": "Follow outline +1.5",
    "strong": "Follow outline +3.5",
    "phrase": "Distant plan +4",
    "propose": "Suggest a four-bar return +1.5",
    "propose-follow": "Suggest a return +1.5 and follow it +4",
    "light": "Distant plan +1.25",
    "aliases": "Merge identical parts",
    "plan3": "Distant plan +3",
}


def display(k):
    if "+" in k:
        return " + ".join(display(part) for part in k.split("+"))
    arm, _, p = k.partition("/")
    name = NAMES.get(arm, arm.replace("-", " ").capitalize())
    policy, _, step = p.rpartition("-")
    if step.isdigit() and policy in POLICIES:
        p = policy
    return (
        name
        if not p or p in ("development", "confirmation")
        else name + " · " + POLICIES.get(p, p)
    )


def series(path, total):
    train = {}
    val = {}
    for event in events(path):
        step = event["step"]
        if "train_loss" in event:
            train[step] = event
        if "validation_loss" in event and event.get("full"):
            val[step] = event
    if not val:
        return None
    curve = []
    for step, v in sorted(val.items()):
        if step not in train or step > total:
            raise ValueError(f"Unmatched full validation for step {step}")
        row = train[step]
        curve.append([step, round(row["epoch"], 5), round(v["validation_loss"], 6)])
    return {
        "curve": curve,
        "steps": max(train),
        "planned": total,
        "best": min(curve, key=lambda r: r[2]),
    }


def training(root, baseline):
    records = {"v2": series(baseline / "compound.jsonl", 22000)}
    manifests = sorted(root.glob("*/run.json"), key=lambda path: read(path)["start"])
    for path in manifests:
        cfg = read(path)
        cmd = cfg["command"]
        if "--arranger" in cmd:
            # Only the combined system pays for the actual notes.
            continue
        planned = int(cmd[cmd.index("--steps") + 1])
        data = series(path.parent / "compound.jsonl", planned)
        if data:
            data["command"] = " ".join(cmd)
            data["start"] = cfg["start"]
            records[path.parent.name] = data
    return {k: {**v, "label": display(k)} for k, v in records.items() if v}


def panels(path):
    d = read(path)
    output = []
    names = d["summary"]
    for k, row in names.items():
        p = d["arms"][k]
        output.append(
            {
                "id": k,
                "label": display(k),
                "scores": row,
                "n": p["count"],
                "sha256": p["panel_sha256"],
                "weights": p["manifest"]["weights_sha256"],
                "paired": d["paired"].get(k, {}),
            }
        )
    return {"reference": d["reference"], "control": d["control"], "rows": output}


def likelihood(paths):
    populations = {}
    output = []
    for path in paths:
        d = read(path)
        split = d["split"]
        excluded = sorted(d["excluded_song_ids"])
        if d.get("sample") is not None:
            raise ValueError("Use full populations for the main report")
        for k, m in {**d["models"], **d.get("combined", {})}.items():
            if "report_models" in d and k not in d["report_models"]:
                continue
            if m.get("view") == "headers_only":
                continue
            if "arranger" in m:
                arranger, player = (
                    d["models"][m[role]] for role in ("arranger", "player")
                )
                m = {
                    **m,
                    "view": "combined",
                    "step": player["step"],
                    "weights_sha256": player["weights_sha256"],
                    "arranger_step": arranger["step"],
                    "arranger_weights": arranger["weights_sha256"],
                }
            if m["view"] == "original":
                raise ValueError("Compare the baseline on the cleaned songs")
            per = m["per_song"]
            notes, bits = np.array(per["notes"]), np.array(per["bits"])
            valid = np.ones(len(notes), bool)
            valid[excluded] = False
            scores = m["no_exact_overlap"]
            if (
                len(notes) != m["all"]["songs"]
                or int(notes.sum()) != m["all"]["notes"]
                or int(valid.sum()) != scores["songs"]
                or int(notes[valid].sum()) != scores["notes"]
                or not np.isclose(bits[valid].sum() / scores["notes"], scores["bpn"])
                or (
                    "by_event" in scores
                    and not np.isclose(sum(scores["by_event"].values()), scores["bpn"])
                )
            ):
                raise ValueError(f"Inconsistent per-song loss for {k}")
            cohort = (d["corpus"], d["precision"], excluded, per["notes"])
            recorded, name, reference = populations.setdefault(
                split, (cohort, k, bits[valid])
            )
            if recorded != cohort:
                raise ValueError(f"Cannot merge different {split} populations")
            output.append(
                {
                    "label": display("v2" if k == "cleanv2" else k),
                    "id": k,
                    "step": m["step"],
                    "full": m["all"]["bpn"],
                    "strict": scores["bpn"],
                    "n": len(notes),
                    "remaining": scores["songs"],
                    "notes": m["all"]["notes"],
                    "split": split,
                    "precision": d["precision"],
                    "fields": dict(zip(m["fields"], scores["fields"], strict=True)),
                    "events": scores.get("by_event"),
                    "arranger_step": m.get("arranger_step"),
                    "arranger_weights": m.get("arranger_weights"),
                    "weights": m["weights_sha256"],
                    "paired": None
                    if k == name
                    else paired_bits(reference, bits[valid], notes[valid]),
                }
            )
    return output


def collect(root, baseline):
    runs = training(root, baseline)
    groups = {}
    for name in ("confirmation", "development", "sampling", "ordering"):
        path = root / (name + ".json")
        if path.exists():
            groups[name] = panels(path)
    path = root / "arranger" / "realizations.json"
    if path.exists():
        groups["Shared arrangements"] = panels(path)
    for path in sorted(root.glob("*/feedback-*.json")):
        step = int(path.stem.removeprefix("feedback-"))
        arm = path.parent.name
        group = panels(path)
        if len({r["weights"] for r in group["rows"]}) != 1:
            raise ValueError(f"Different weights in same-model comparison {path}")
        groups[f"{display(arm)} · {step:,} steps"] = group
    for path in sorted(root.glob("*/checks/panels/comparison.json")):
        if not (path.parent / "received.json").is_file():
            continue
        arm = path.parents[2].name
        group = panels(path)
        selections = read(path.parent.parent / "completed.json")["selection"]
        if (
            selections["candidate"] != arm
            or any(
                selections["weights"][r["id"].partition("/")[0]] != r["weights"]
                for r in group["rows"]
            )
            or len(group["rows"]) != len(selections["study"]["arms"])
        ):
            raise ValueError(f"Different panel selection in {path}")
        groups[f"{display(arm)} · paired on Colab"] = group
    paths = []
    for arm in dict.fromkeys([*runs, "arranger"]):
        file = "validation-cleanv2.json" if arm == "v2" else "validation.json"
        path = root / arm / file
        if path.exists():
            paths.append(path)
    final = root / "final-test" / "results.json"
    if final.exists():
        paths.append(final)
    return {
        "runs": runs,
        "panels": groups,
        "likelihood": likelihood(paths),
        "medians": sorted(MEDIANS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument(
        "--baseline", type=Path, default=Path("data/lakh-eval/compound-v2")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/experiments.html"))
    args = parser.parse_args()
    data = collect(args.root, args.baseline)
    if not data["runs"]:
        parser.error("No full validation records")
    template = Path(__file__).with_name("report_view.html").read_text()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(
        template.replace(
            "/*DATA*/null", json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        )
    )
    tmp.replace(args.out)
    print(
        args.out, {k: d["steps"] for k, d in data["runs"].items()}, list(data["panels"])
    )


if __name__ == "__main__":
    main()
