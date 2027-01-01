"""Pair two full players on the original handoffs and a separate validation group."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.answer_probe import summarize
from experiments.colab import sha
from experiments.compare import read, write


def screened(main, extra, audit):
    """Keep the original group visible and pool only after the full overlap check."""
    excluded = set(audit["potential_songs"])
    if (
        audit["split"] != "validation"
        or audit["version"] != 1
        or sorted({m["song"] for m in audit["matches"]}) != audit["potential_songs"]
        or not excluded.issubset(range(audit["songs"]))
    ):
        raise ValueError("Use the full validation overlap screen")
    weights = None
    pooled = [{}, {}]
    seen = set()
    result = {}

    def compare(pair):
        return {
            "control": summarize(pair[0]),
            "candidate": summarize(pair[1], pair[0]),
        }

    for label, (manifest, digest, control, candidate) in zip(
        ("main", "pilot"), (main, extra), strict=True
    ):
        items = manifest["examples"]
        keys = {item["id"]: item["song"] for item in items}
        current = [control["weights"], candidate["weights"]]
        if (
            manifest["source"] != audit["corpus"]
            or manifest["screen"] != main[0]["screen"]
            or manifest.get("pilot_only", False) != (label == "pilot")
            or len(keys) != len(items)
            or seen.intersection(keys.values())
            or not set(keys.values()).issubset(range(audit["songs"]))
            or weights is not None
            and current != weights
            or candidate["against"] != control["weights"]
            or any(
                t["panel"] != digest or t["trials"].keys() != keys.keys()
                for t in (control, candidate)
            )
        ):
            raise ValueError("Need the same players on two disjoint, matched panels")
        weights = current
        seen.update(keys.values())
        pair = [control["trials"], candidate["trials"]]
        if any(pair[0][i]["recorded"] != pair[1][i]["recorded"] for i in keys):
            raise ValueError("Mismatched recorded answers")
        result[label] = compare(pair)
        clean = [
            {i: t[i] for i, sid in keys.items() if sid not in excluded} for t in pair
        ]
        result[label + "_screened"] = compare(clean)
        for all_trials, part in zip(pooled, clean, strict=True):
            all_trials.update(part)
    result["both_screened"] = compare(pooled)
    result["weights"] = weights
    result["panels"] = [main[1], extra[1]]
    result["excluded"] = sorted(excluded)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--root", type=Path, default=Path("data/research"))
    args = p.parse_args()

    def panel(stem):
        path = args.root / (stem + ".npz")
        with np.load(path, allow_pickle=False) as data:
            manifest = json.loads(str(data["manifest"]))
        return (
            manifest,
            sha(path),
            read(args.control / (stem + ".json")),
            read(args.candidate / (stem + ".json")),
        )

    audit = args.root / "augmentation-overlap.json"
    result = screened(panel("answer-probe"), panel("answer-pilot"), read(audit))
    result["audit"] = sha(audit)
    write(args.candidate / "answer-screen.json", result)
    for group in ("main_screened", "pilot_screened", "both_screened"):
        for role, record in result[group]["candidate"].items():
            print(group, role, record["songs"], record["change_bits"])


if __name__ == "__main__":
    main()
