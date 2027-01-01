"""Paired validation comparisons, one unit per song across initialization seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.colab import sha
from experiments.colab_augment import put, read, verify
from experiments.paired_loss import paired_bits

NAMES = {
    "original": "Real songs",
    "transpose": "Change key",
    "answers": "Hand off the hook",
    "thin": "Rest a backing part",
    "articulation": "Change note lengths",
    "dynamics": "Change dynamics",
    "mixed": "Four edits",
    "mixed_key": "Four edits + key",
}


def arrays(result):
    per = result["per_song"]
    return {
        "total": np.array(per["bits"]),
        "playing": np.array(per["roles"])[:, 0],
        "arranging": np.array(per["roles"])[:, 1],
        "distant": np.array(per["decisions"]["distant_part"])[:, 0],
        "pitch": np.array(per["decisions"]["pitch"])[:, 0],
    }


def summarize(config, results, samples=5000):
    """Average bit counts within song before bootstrapping paired songs."""
    seeds = config["design"]["seeds"]
    arms = list(dict.fromkeys(r["arm"] for r in config["jobs"].values()))
    if set(results) != set(config["jobs"]) or "original" not in arms:
        raise ValueError("Require every registered pilot")
    notes = None
    costs = {}
    exposure = {}
    for name, result in results.items():
        job = config["jobs"][name]
        n = result["per_song"]["notes"]
        if (
            result["ids"] != config["song_ids"]["validation"]
            or result["job"] != job
            or len(n) != len(result["ids"])
            or min(n) < 1
            or (notes is not None and not np.array_equal(n, notes))
        ):
            raise ValueError("Need matched real validation songs")
        notes = np.asarray(n)
        costs[job["arm"], job["seed"]] = arrays(result)
        run = result["run"]
        exposure[name] = {
            k: run.get(k, 0)
            for k in (
                "synthetic_windows",
                "extra_targets",
                "by_transform",
                "affected_notes",
            )
        }

    def stack(arm, metric):
        return np.stack([costs[arm, seed][metric] for seed in seeds])

    def comparison(base, arm, metric):
        a, b = stack(base, metric), stack(arm, metric)
        if a.shape != (len(seeds), len(notes)) or not np.isfinite(a + b).all():
            raise ValueError("Incomplete paired bit counts")
        mean_a, mean_b = a.mean(0), b.mean(0)
        return {
            "bpn": float(mean_b.sum() / notes.sum()),
            "by_seed": (b.sum(1) / notes.sum()).tolist(),
            "seed_delta": ((b - a).sum(1) / notes.sum()).tolist(),
            "improved": int((mean_a > mean_b).sum()),
            **paired_bits(mean_a, mean_b, notes, samples=samples),
        }

    ranked = {
        arm: {k: comparison("original", arm, k) for k in next(iter(costs.values()))}
        for arm in arms
    }
    supplemental = {
        b + "_vs_" + a: comparison(a, b, "total")
        for a, b in (("transpose", "mixed_key"), ("mixed", "mixed_key"))
        if a in arms and b in arms
    }
    return {
        "seeds": seeds,
        "samples": samples,
        "songs": len(notes),
        "notes": int(notes.sum()),
        "exposure": exposure,
        "comparisons": ranked,
        "secondary": supplemental,
    }


def curves(root, config):
    """Keep both partial and full loss checks. They use different song counts."""
    rows = []
    for name, job in config["jobs"].items():
        stats = [
            json.loads(s)
            for s in (root / name / "metrics.jsonl").read_text().splitlines()
        ]
        for x in stats:
            rows.append(
                [
                    job["arm"],
                    job["seed"],
                    x["step"],
                    x.get("train_loss", ""),
                    x.get("validation_loss", ""),
                    x.get("full", ""),
                    x.get("validation_chunks", ""),
                    x.get("validation_notes", ""),
                    x.get("lr", ""),
                    x.get("notes", ""),
                ]
            )
    checks = {(r[1], r[2]): r[5:8] for r in rows if r[0] == "original" and r[4] != ""}
    if any(checks.get((r[1], r[2])) != r[5:8] for r in rows if r[4] != ""):
        raise ValueError("Need the same validation material at each paired update")
    with (root / "curves.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "arm",
                "seed",
                "step",
                "training_bpn",
                "validation_bpn",
                "full",
                "validation_windows",
                "validation_notes",
                "lr",
                "batch_notes",
            ]
        )
        writer.writerows(rows)
    return rows


def publish(root, out):
    saved = read(root / "completed.json")
    if saved["selection"] != sha(root / "selection.json"):
        raise ValueError("Changed pilot selection")
    config = read(root / "selection.json")["plan"]
    verify(root, config, saved["results"])
    results = {name: read(root / name / "validation.json") for name in config["jobs"]}
    summary = summarize(config, results)
    summary["fields"] = {
        arm: np.mean(
            [
                results[name]["all"]["fields"]
                for name, run in config["jobs"].items()
                if run["arm"] == arm
            ],
            axis=0,
        ).tolist()
        for arm in summary["comparisons"]
    }
    put(root / "results.json", summary)
    rows = curves(root, config)
    data = {
        "names": NAMES,
        "summary": summary,
        "design": config["design"],
        "curves": rows,
    }
    template = Path(__file__).with_name("augmentation_report.html").read_text()
    out.write_text(template.replace("__PILOTS__", json.dumps(data, allow_nan=False)))
    for arm, metrics in sorted(
        summary["comparisons"].items(), key=lambda p: p[1]["total"]["bpn"]
    ):
        r = metrics["total"]
        print(
            arm,
            *(round(r[k], 5) for k in ("bpn", "change", "low", "high")),
            [round(v, 5) for v in r["seed_delta"]],
            r["improved"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research/augmentation"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/augmentation-results.html")
    )
    args = parser.parse_args()
    publish(args.root, args.out)
