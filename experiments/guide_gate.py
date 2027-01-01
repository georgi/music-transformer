"""Separate routing a planned reference from deciding when to accept it.

Redirect only the extra action in OutlineBinding. This moves the same
unnormalized score from one legal destination to another. The drop in
probability of the original destination is therefore the action's mass.
Compare it with what the recorded musician played. Selection of the song
and competing reference was independent of the recorded decision.
"""

import argparse
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.metrics import bootstrap_delta


def action(estimates):
    a, b = estimates["original"], estimates["binding"]
    moved = a["target"] - b["target"]
    if (
        not np.isclose(moved, b["other"] - a["other"], atol=1e-5)
        or not np.isclose(a["new"], b["new"], atol=1e-5)
        or not -1e-5 <= moved <= 1 + 1e-5
    ):
        raise ValueError("The score did not move between two legal choices")
    return min(1.0, max(0.0, moved))


def metrics(p, hit):
    accept = p[hit]
    reject = p[~hit]
    if not len(accept) or not len(reject):
        raise ValueError("Need examples of both following and declining a plan")
    margin = accept[:, None] - reject[None, :]
    return {
        "p": float(p.mean()),
        "hit": float(accept.mean()),
        "miss": float(reject.mean()),
        "auc": float(((margin > 0) + 0.5 * (margin == 0)).mean()),
        "brier": float(np.mean((p - hit) ** 2)),
    }


def compare(original, treatment, *, control="outline", candidate="binding"):
    if original["step"] != treatment["step"]:
        raise ValueError("Match pretraining steps")
    if set(original["songs"]) != set(treatment["songs"]):
        raise ValueError("Different intervention songs")
    reserved = {"action", "hit", "plan_lag", "program", "n", "hits", "brier_change"}
    if control == candidate or {control, candidate} & reserved:
        raise ValueError("Use distinct model names")
    ids = list(treatment["songs"])
    trials = {}
    for k in ids:
        arm, base = treatment["songs"][k], original["songs"][k]
        meta = {key: value for key, value in arm.items() if key != "estimates"}
        if meta != {key: value for key, value in base.items() if key != "estimates"}:
            raise ValueError("Song or decision differs between runs")
        hit = arm["observed"] == arm["lag"]
        record = {
            "hit": hit,
            "plan_lag": arm["plan_lag"],
            "program": arm["program"],
            control: base["estimates"]["original"]["target"],
            candidate: arm["estimates"]["original"]["target"],
            "action": action(arm["estimates"]),
        }
        trials[k] = record
    hit = np.array([trials[k]["hit"] for k in ids], dtype=bool)
    stats = {"n": len(ids), "hits": int(hit.sum())}
    for name in (control, candidate, "action"):
        vals = np.array([trials[k][name] for k in ids])
        stats[name] = metrics(vals, hit)

    def errors(name):
        return {k: {"brier": (r[name] - r["hit"]) ** 2} for k, r in trials.items()}

    stats["brier_change"] = bootstrap_delta(errors(control), errors(candidate), "brier")
    return {
        "step": treatment["step"],
        "weights": treatment["weights"],
        "control": original["weights"],
        "summary": stats,
        "songs": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--control-label", default="outline")
    parser.add_argument("--candidate-label", default="binding")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        read(args.control),
        read(args.binding),
        control=args.control_label,
        candidate=args.candidate_label,
    )
    write(args.out, result)
    print(result["step"], result["summary"])


if __name__ == "__main__":
    main()
