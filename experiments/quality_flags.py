"""Exploratory review list. Never modify a training corpus or assign new labels."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def reason(x):
    if not x["pitched"]:
        return "No pitched instrument attacks"
    if x["fx_share"] > 0.10:
        return "More than 10% effects program notes"
    if x["loop_run_share"] > 0.65 and x["distinct_bars"] < 0.20:
        return "Extended exact cycle across pitched parts"
    return ""


def review(data, dest):
    counts = Counter()
    fields = (
        "bars",
        "pitched",
        "fx_share",
        "loop_run_share",
        "distinct_bars",
        "empty_run",
    )
    rows = []
    for source in ("clean", "pdmx", "lmd-full"):
        with (data / (source + ".jsonl")).open() as f:
            for song in map(json.loads, f):
                x = song["features"]
                flag = reason(x)
                gap = x["empty_run"] >= 8
                if not flag and not gap:
                    continue
                group = "Inspect arrangement" if flag else "Check for intentional rest"
                counts[group] += 1
                rows.append(
                    dict(
                        group=group,
                        reason=flag or "Eight or more consecutive bars without attacks",
                        source=source,
                        source_index=song["number"],
                        digest=song["id"],
                        **{k: x[k] for k in fields},
                    )
                )
    rows.sort(
        key=lambda r: (
            r["group"] != "Inspect arrangement",
            r["reason"],
            -r["empty_run"],
            r["digest"],
        )
    )
    with dest.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/research/quality"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    review(a.data, a.out)
