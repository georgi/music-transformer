"""Reconcile training, held-out scores, motif timing and paired generations."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.classical_attention import paired_attention
from experiments.classical_motif_probe import interval
from experiments.classical_timing import paired_bits
from experiments.classical_trial import PANELS, PLAYERS, REPLICATION, ROOT
from experiments.openscore import sha
from src import pretraining as pt


def runs(candidate):
    return {arm: PLAYERS[arm][1] for arm in ("baseline", candidate)}


def read(path):
    return json.loads(path.read_text())


def paired_probability(x, y):
    """Two-sided exact McNemar test, conditioning on disagreeing seeds."""
    n = x + y
    return min(1.0, sum(math.comb(n, k) for k in range(min(x, y) + 1)) * 2 / 2**n)


def curves(root, *, candidate="motif"):
    rows = {}
    settings = {}
    extra = {}
    for arm, name in runs(candidate).items():
        path = root / name
        args = read(path / "run.json")["command"]
        if "--classical-test" in args:
            args.remove("--classical-test")
        if arm == "motif":
            i = args.index("--motif-weight")
            extra["weight"] = float(args[i + 1])
            del args[i : i + 2]
        if arm == "qwen3":
            i = args.index("--backbone")
            if args[i + 1] != arm:
                raise ValueError("Wrong backbone for this comparison")
            del args[i : i + 2]
        settings[arm] = args
        data = [
            json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()
        ]
        rows[arm] = {
            "train": [
                (r["step"], r["lr"], r["notes"]) for r in data if "train_loss" in r
            ],
            "valid": {r["step"]: r for r in data if r.get("full")},
        }
    a, b = rows.values()
    if settings["baseline"] != settings[candidate] or a["train"] != b["train"]:
        raise ValueError("Mismatched training settings or logged note counts")
    if a["valid"].keys() != b["valid"].keys() or not a["valid"]:
        raise ValueError("Different validation schedules")
    pairs = []
    for step, row in a["valid"].items():
        other = b["valid"][step]
        if row["validation_notes"] != other["validation_notes"]:
            raise ValueError("Different validation denominators")
        pair = {
            "step": step,
            "baseline": row["validation_loss"],
            candidate: other["validation_loss"],
        }
        if candidate == "motif":
            pair["auxiliary"] = other["validation_motif_loss"]
            pair["expected"] = other["validation_motif_rate"]
        pairs.append(pair)
    return {
        "command": settings["baseline"],
        **extra,
        "logged_updates": len(a["train"]),
        "curve": pairs,
    }


def verify_gpu(folder, summary, timing=None):
    entries = [
        json.loads(s)["classical_test"]
        for s in (folder / "progress.log").read_text().splitlines()
        if s.startswith('{"classical_test":')
    ]
    if len(entries) != 1:
        raise ValueError("Expected one Colab test result")
    (gpu,) = entries
    for key in ("step", "weights", "corpus", "notes", "windows"):
        if gpu[key] != summary[key]:
            raise ValueError(f"Colab and CPU disagree on {key}")
    if timing is not None and (gpu["motif_bars"], gpu["motif_returns"]) != (
        timing["eligible"],
        timing["returns"],
    ):
        raise ValueError("Colab motif count mismatch")
    # GPU uses BF16 autocast while the paired local scores use float32.
    if abs(gpu["bits_per_note"] - summary["bits_per_note"]) > 0.01:
        raise ValueError("Large difference between Colab and CPU scores")
    out = folder / "evaluation" / "colab-test.json"
    out.write_text(json.dumps(gpu, indent=2, allow_nan=False) + "\n")
    return gpu


def held_out(root, *, candidate="motif", validation_only=False):
    report = curves(root, candidate=candidate)
    folders = runs(candidate)
    weights = {k: sha(root / v / "best.pt") for k, v in folders.items()}
    report["weights"] = weights
    for split in ("validation",) if validation_only else ("validation", "test"):
        details = {}
        scores = {}
        for arm, folder in folders.items():
            path = root / folder / "evaluation"
            scored = read(path / f"{split}.json")
            details[arm] = read(path / f"{split}-details.json")
            picked = min(report["curve"], key=lambda x: x[arm])
            for record in (scored, details[arm]):
                if (
                    record["step"] != picked["step"]
                    or record["weights"] != weights[arm]
                    or record["corpus"] != report.setdefault("corpus", record["corpus"])
                ):
                    raise ValueError("Evaluation differs from selected player")
            scores[arm] = {
                "step": scored["step"],
                "parameters": scored["parameters"],
                **scored["results"]["all"],
                "sources": {
                    k: v["bits_per_note"]
                    for k, v in scored["results"].items()
                    if k != "all"
                },
            }
        paired = paired_bits(details["baseline"], details[candidate])
        delta = scores[candidate]["bits_per_note"] - scores["baseline"]["bits_per_note"]
        if abs(paired["difference"] - delta) > 2e-5:
            raise ValueError("Detail and aggregate scores differ")
        report[split] = {**scores, "paired": paired}
        if candidate == "motif":
            report[split]["timing"] = details[candidate]["timing"]
        if "intervention" in details[candidate]:
            report[split]["intervention"] = details[candidate]["intervention"]
        if split == "test":
            gpu = verify_gpu(
                root / folders[candidate],
                {
                    **scores[candidate],
                    "weights": weights[candidate],
                    "corpus": report["corpus"],
                },
                report[split].get("timing", {}).get("onset"),
            )
            report["colab_test"] = gpu["bits_per_note"]
    return report


def replication(root):
    """Verify fresh runs using their full validation curves only."""
    data = curves(root)
    command = data["command"]
    if command[command.index("--seed") + 1] != "71" or data["weight"] != 0.25:
        raise ValueError("Unexpected replication configuration")
    data["weights"] = {}
    data["validation"] = {}
    for arm, name in runs("motif").items():
        path = root / name
        checkpoint = pt.read_checkpoint(path / "best.pt")
        digest = sha(path / "best.pt")
        chosen = min(data["curve"], key=lambda r: r[arm])
        if (
            read(path / "completed.json")["best_sha256"] != digest
            or checkpoint["step"] != chosen["step"]
            or abs(checkpoint["full_loss"] - chosen[arm]) > 1e-6
            or checkpoint["run"]["digest"]
            != data.setdefault("corpus", checkpoint["run"]["digest"])
        ):
            raise ValueError("Replication selection mismatch")
        data["weights"][arm] = digest
        data["validation"][arm] = {"step": chosen["step"], "bits_per_note": chosen[arm]}
    return data


def verify_backbones(root, report, seed):
    """Check that the only recorded model/training change is the backbone."""
    settings = {}
    for arm, name in runs("qwen3").items():
        path = root / name
        checkpoint = pt.read_checkpoint(path / "best.pt")
        spec = dict(checkpoint["spec"])
        run = dict(checkpoint["run"])
        architecture = "llama" if arm == "baseline" else arm
        if (
            run.pop("backbone", "llama") != architecture
            or spec.pop("backbone", "llama") != architecture
            or run["seed"] != seed
            or run["digest"] != report["corpus"]
            or read(path / "completed.json")["best_sha256"] != report["weights"][arm]
        ):
            raise ValueError("Unexpected backbone, seed, corpus or weights")
        chosen = min(report["curve"], key=lambda r: r[arm])
        if (
            chosen["step"] != checkpoint["step"]
            or abs(chosen[arm] - checkpoint["full_loss"]) > 1e-6
            or report["curve"][-1]["step"] != run["steps"]
        ):
            raise ValueError("Incomplete run or incorrect checkpoint selection")
        settings[arm] = (spec, run)
    if settings["baseline"] != settings["qwen3"]:
        raise ValueError("Backbone comparison changed other settings")


def paired_memory(baseline, candidate):
    """Effect of cached history on identical passages, clustered by work."""
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Memory probes require the same passages")
    keys = sorted(baseline)
    for k in keys:
        for field in ("group", "rows_sha256", "counts"):
            if baseline[k][field] != candidate[k][field]:
                raise ValueError("Unpaired memory probes")
    groups = [baseline[k]["group"] for k in keys]

    def values(pieces, mode):
        for k in keys:
            modes = pieces[k]["modes"]
            loss = modes[mode]["bpn"]
            yield loss if mode == "full" else loss - modes["full"]["bpn"]

    result = {"passages": len(keys), "works": len(set(groups))}
    for mode in (
        "full",
        "attention_32",
        "attention_16",
        "no_direct",
        "no_relay",
        "all_16",
    ):
        a = list(values(baseline, mode))
        b = list(values(candidate, mode))
        result[mode] = {
            "baseline": interval(a, groups),
            "qwen3": interval(b, groups),
            "difference": interval([y - x for x, y in zip(a, b, strict=True)], groups),
        }
    return result


def field_effects(baseline, candidate):
    """Cost of hiding bars 1–48 by decision type, paired by passage and work."""
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Unpaired field probes")
    keys = sorted(baseline)
    for k in keys:
        if any(
            baseline[k][f] != candidate[k][f]
            for f in ("counts", "group", "rows_sha256")
        ):
            raise ValueError("Different passages in field probes")
    results = {}
    for field in (
        "pitch",
        "old_pitch",
        "recent_pitch",
        "unseen_pitch",
        "lag",
        "remote",
        "local",
        "new",
        "program",
    ):
        work = {}
        contribution = np.zeros(2)
        for key in keys:
            a, b = baseline[key], candidate[key]
            count = a["counts"][field]
            if not count:
                continue
            costs = (
                np.asarray(
                    [
                        r["modes"]["attention_16"][field] - r["modes"]["full"][field]
                        for r in (a, b)
                    ]
                )
                * count
            )
            totals = work.setdefault(a["group"], np.zeros(3))
            totals[:2] += costs
            totals[2] += count
            # Use exactly the same per-passage denominator as paired_memory().
            contribution += costs / a["counts"]["bpn"]
        if not work:
            continue
        values = np.stack(list(work.values()))
        group_totals = values.sum(axis=0)
        # Per-decision uncertainty conditions on works containing that decision.
        picks = np.random.default_rng(21173).integers(
            len(values), size=(20000, len(values))
        )
        draws = values[picks].sum(axis=1)
        draws = (
            np.column_stack((draws[:, :2], draws[:, 1] - draws[:, 0]))
            / draws[:, 2, None]
        )
        left, right, count = group_totals
        mean = np.array([left, right, right - left]) / count
        intervals = np.vstack((mean, np.quantile(draws, [0.025, 0.975], axis=0)))
        results[field] = {
            "decisions": int(count),
            "works": len(values),
            "bits_per_decision": dict(
                zip(
                    ("baseline", "qwen3", "difference"),
                    intervals.T.tolist(),
                    strict=True,
                )
            ),
            "contribution_per_note": dict(
                zip(
                    ("baseline", "qwen3"),
                    (contribution / len(keys)).tolist(),
                    strict=True,
                )
            ),
        }
    return results


def memory(root, report):
    pieces = {}
    attention = {}
    for name, folder in runs("qwen3").items():
        history = read(root / folder / "evaluation" / "history.json")
        trace = read(root / folder / "evaluation" / "attention.json")
        if (
            history["corpus"] != report["corpus"]
            or history["weights"] != report["weights"][name]
            or (history["start"], history["bars"]) != (65, 4)
            or trace["corpus"] != history["corpus"]
            or trace["weights"] != history["weights"]
        ):
            raise ValueError("Wrong checkpoint or excerpt for the memory probe")
        pieces[name] = history["pieces"]
        attention[name] = trace
    result = paired_memory(pieces["baseline"], pieces["qwen3"])
    result["fields"] = field_effects(pieces["baseline"], pieces["qwen3"])
    result["attention"] = {name: v["summary"] for name, v in attention.items()}
    result["attention"]["difference"] = paired_attention(
        attention["baseline"]["pieces"],
        attention["qwen3"]["pieces"],
        pieces["baseline"],
    )
    return result


def recall(root, report):
    results = {}
    settings = {}
    for arm, folder in runs("qwen3").items():
        r = read(root / folder / "evaluation" / "recall.json")
        observed = report["validation"][arm]
        if (
            r["weights"] != report["weights"][arm]
            or r["corpus"] != report["corpus"]
            or r["step"] != observed["step"]
            or abs(
                r["pitch_bits_per_note"]
                + r["lag_bits_per_note"]
                - observed["fields"]["lag_or_pitch"]
            )
            > 2e-5
        ):
            raise ValueError("Reference audit differs from the selected player")
        settings[arm] = (
            r["parts"],
            {
                k: (v["choices"], v["observed"], v["multiple_sources"])
                for k, v in r["groups"].items()
            },
        )
        results[arm] = r
    if settings["baseline"] != settings["qwen3"]:
        raise ValueError("Reference decisions are unpaired")
    return results


def compare(root, *, replicate=False, candidate="motif"):
    if replicate and candidate == "motif":
        results = replication(root)
    else:
        results = held_out(root, candidate=candidate, validation_only=replicate)
    if candidate == "qwen3":
        verify_backbones(root, results, 71 if replicate else 37)
        results["memory"] = memory(root, results)
        results["recall"] = recall(root, results)
    trial = read(root / f"{candidate}-trial.json")
    sim = read(root / f"{candidate}-trial-similarity.json")
    checks = [(trial, results["weights"]), (sim, results["weights"])]
    for length, (start, count, _) in (REPLICATION if replicate else PANELS).items():
        for arm in runs(candidate):
            ids = [r["id"] for r in trial["panels"][str(length)]["pieces"][arm]]
            if ids != list(range(start, start + count)):
                raise ValueError("Unexpected generation seeds")
    free = None
    if not replicate and candidate == "motif":
        free = read(root / PLAYERS["motif"][1] / "evaluation" / "free-timing.json")
        checks.append((free, results["weights"]["motif"]))
    for src, expected in checks:
        if src["corpus"] != results["corpus"] or src["weights"] != expected:
            raise ValueError("Sample provenance mismatch")
    results["panels"] = {}
    for length, panel in trial["panels"].items():
        paired = panel["paired"]
        stats = sim["panels"][length]
        for arm, rows in panel["pieces"].items():
            if list(stats["pieces"][arm]) != [str(r["id"]) for r in rows]:
                raise ValueError("Inconsistent similarity panel")
        results["panels"][length] = {
            "summary": panel["summary"],
            "paired": paired,
            "exact_p": paired_probability(
                paired["baseline_only"], paired[f"{candidate}_only"]
            ),
            "similarity": stats["summary"],
            "paired_similarity": stats["paired"],
        }
        if free is not None:
            results["panels"][length]["timing"] = free["groups"][length]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--qwen3", action="store_true")
    args = parser.parse_args()
    candidate = "qwen3" if args.qwen3 else "motif"
    data = compare(args.root, replicate=args.replication, candidate=candidate)
    (args.root / f"{candidate}-comparison.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    if "test" in data:
        print("Test bits per note", data["test"]["paired"])
    print(
        "48-bar return probability",
        data["panels"]["48"]["paired"]["difference"]["piece_return"],
    )
