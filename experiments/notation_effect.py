"""Pair two models' responses to the same notation edit, song by song."""

import argparse
from pathlib import Path
from statistics import mean

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta


def load(folder, sound):
    source = folder / "expansion.json"
    base = read(source)
    perf = None
    if sound:
        perf = read(folder / "sounding-return.json")
        if (
            perf["probe"] != sha(source)
            or perf["weights"] != base["weights"]
            or perf["trials"].keys() != base["trials"].keys()
        ):
            raise ValueError("Sounding estimates must match this notation study")
    return base, perf


def paired(before, after):
    return {
        key: {
            "control": mean(v[key] for v in before.values()),
            "candidate": mean(v[key] for v in after.values()),
            "change": bootstrap_delta(before, after, key),
        }
        for key in next(iter(before.values()))
    }


def responses(a, b):
    return {
        "original": a,
        "written": b,
        "gap": a - b,
        "absolute_gap": abs(a - b),
    }


def compare(control, candidate, *, sound=True):
    records = [load(p, sound) for p in (control, candidate)]
    (a, v), (b, w) = records
    songs = a["trials"]
    if (
        not songs
        or a["step"] != b["step"]
        or a["audit"] != b["audit"]
        or songs.keys() != b["trials"].keys()
        or any(
            trial[k] != b["trials"][i][k]
            for i, trial in songs.items()
            for k in ("digest", "first", "n", "lengths")
        )
    ):
        raise ValueError("Pair identical songs and edits at the same training step")
    if sound and (
        v["draws"] != w["draws"]
        or any(
            v["trials"][i][k] != w["trials"][i][k]
            for i in songs
            for k in ("program", "candidates")
        )
    ):
        raise ValueError("Use the same draw count and the same earlier performances")
    result = {
        "step": a["step"],
        "audit": a["audit"],
        "weights": [a["weights"], b["weights"]],
        "songs": list(songs),
        "draws": v["draws"] if sound else None,
    }
    for group, repeated in (("all", None), ("reused", True), ("new", False)):
        keys = [
            k
            for k, s in songs.items()
            if repeated is None or bool(s["first"]) == repeated
        ]
        if not keys:
            continue
        section = result[group] = {"n": len(keys)}
        for period in ("first", "next_four"):
            section[period] = {}
            for field in ("reuse", "distant", "bits", "brier"):
                both = []
                for study, _ in records:
                    rows = {}
                    for i in keys:
                        pred = study["trials"][i]["predictions"]
                        rows[i] = responses(
                            pred["original"][period][field],
                            pred["pitched"][period][field],
                        )
                    both.append(rows)
                section[period][field] = paired(*both)
        if sound:
            section["sound"] = {}
            for field in ("attacks", "exact", "conditional_attacks"):
                section["sound"][field] = paired(
                    *[
                        {
                            i: responses(
                                trials[i]["original"][field],
                                trials[i]["pitched"][field],
                            )
                            for i in keys
                        }
                        for trials in [v["trials"], w["trials"]]
                    ]
                )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--signs-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.control, args.candidate, sound=not args.signs_only)
    write(args.out, result)
    print(result["step"], result["all"]["n"], result["all"]["first"]["reuse"]["gap"])
    if not args.signs_only:
        print("Matched attacks", result["all"]["sound"]["attacks"]["gap"])


if __name__ == "__main__":
    main()
