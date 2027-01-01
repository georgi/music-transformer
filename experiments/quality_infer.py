"""Portable, non-pickle inference for the recorded MIDI review classifier."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = Path("docs/quality/gbt.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matrix(entries, names):
    if (
        not names
        or len(set(names)) != len(names)
        or any(set(r["features"]) != set(names) for r in entries)
    ):
        raise ValueError("Use the registered symbolic measurements only")
    x = np.array([[r["features"][k] for k in names] for r in entries], dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Missing or non-finite music measurements")
    return x


def output(model, x):
    """Exactly match scikit-learn's float32 splits and float64 logit sum."""
    if model["format"] != 1 or x.shape[1] != len(model["features"]):
        raise ValueError("Incompatible classifier or input width")
    score = np.full(len(x), float(model["bias"]), dtype=np.float64)

    def add(tree, indices):
        if len(tree) == 1:
            score[indices] += float(tree[0]) * model["learning_rate"]
        else:
            column, threshold, left, right = tree
            le = x[indices, column].astype(np.float64) <= threshold
            add(left, indices[le])
            add(right, indices[~le])

    all_rows = np.arange(len(x))
    for tree in model["trees"]:
        add(tree, all_rows)
    return 1 / (1 + np.exp(-score))


def score(model, rows):
    return output(model, matrix(rows, model["features"]))


def rank(model, paths, dest):
    threshold = model["review_cutoff"]
    scores = []
    seen = set()
    for path in paths:
        report = json.loads(path.with_suffix(".json").read_text())
        if (
            report["file_sha256"] != sha(path)
            or report["features_sha256"] != model["features_sha256"]
        ):
            raise ValueError("Verify the measurement file and feature version")
        with path.open() as f:
            while True:
                from itertools import islice

                batch = [json.loads(line) for line in islice(f, 2048)]
                if not batch:
                    break
                for r, v in zip(batch, score(model, batch), strict=True):
                    if r["id"] in seen:
                        raise ValueError("Duplicate song ID")
                    seen.add(r["id"])
                    scores.append(
                        {
                            "id": r["id"],
                            "source": r["source"],
                            "number": r["number"],
                            "score": float(v),
                            "flag": bool(v >= threshold)
                            if threshold is not None
                            else None,
                            "used_for_fit": r["id"] in model["training_ids"],
                        }
                    )
    scores.sort(key=lambda r: (-r["score"], r["id"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        for record in scores:
            f.write(json.dumps(record, allow_nan=False) + "\n")
    print("Ranked", len(scores), "scores", sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", nargs="+", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rank(json.loads(a.model.read_text()), a.data, a.out)
