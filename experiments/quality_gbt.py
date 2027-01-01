# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6","scikit-learn==1.7.2"]
# ///
"""Fit and independently assess a small GBT on full-song listening judgments.

Run the fit subcommand first. It only opens the 110 fit records. The
assessment subcommand loads the frozen JSON model and cannot refit it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from experiments.quality_infer import matrix, output, sha

SEED = 719084
CONFIG = {
    "loss": "log_loss",
    "n_estimators": 60,
    "learning_rate": 0.06,
    "max_depth": 2,
    "min_samples_leaf": 8,
    "subsample": 0.85,
    "random_state": SEED,
}


def get_rows(path, split, size):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != size or any(
        r["split"] != split or r["bad"] != int(r["verdict"] == "bad") for r in rows
    ):
        raise ValueError(f"Expected {size} {split} judgments")
    for field in ("uid", "group", "id", "audio_sha256", "midi_sha256"):
        if len({r[field] for r in rows}) != size:
            raise ValueError(f"Duplicate {field} in {split}")
    return sorted(rows, key=lambda r: r["uid"])


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def portable(estimator, names):
    def node(t, i=0):
        left, right = int(t.children_left[i]), int(t.children_right[i])
        if left < 0:
            return [float(t.value[i, 0, 0])]
        return [int(t.feature[i]), float(t.threshold[i]), node(t, left), node(t, right)]

    return {
        "format": 1,
        "features": names,
        "bias": float(
            np.log(estimator.init_.class_prior_[1] / estimator.init_.class_prior_[0])
        ),
        "learning_rate": estimator.learning_rate,
        "trees": [node(t.tree_) for t in estimator.estimators_[:, 0]],
    }


def oof(x, y):
    folds = min(5, int(np.bincount(y, minlength=2).min()))
    if folds < 2:
        raise ValueError(
            "Too few independent positive or negative songs for cross-validation"
        )
    cv = RepeatedStratifiedKFold(n_repeats=5, n_splits=folds, random_state=SEED)
    scores = np.zeros(len(y))
    counts = np.zeros(len(y), int)
    for train, test in cv.split(x, y):
        model = GradientBoostingClassifier(**CONFIG).fit(x[train], y[train])
        scores[test] += model.predict_proba(x[test])[:, 1]
        counts[test] += 1
    if not (counts == 5).all():
        raise ValueError("Incomplete out-of-fold predictions")
    return scores / counts, folds


def choose(y, p):
    options = []
    for threshold in np.unique(p):
        selected = p >= threshold
        if selected.sum() >= 8 and y[selected].mean() >= 0.85:
            options.append(
                (int(y[selected].sum()), float(y[selected].mean()), float(threshold))
            )
    return max(options)[2] if options else None


def interval(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    scale = 1 + z * z / n
    center = p + z * z / (2 * n)
    return [max(0.0, (center - half) / scale), min(1.0, (center + half) / scale)]


def confusion(y, flags, ids):
    good, bad = y == 0, y == 1
    tp, fp, tn, fn = [
        int(m.sum()) for m in (flags & bad, flags & good, ~flags & good, ~flags & bad)
    ]
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision_wilson95": interval(tp, tp + fp),
        "recall_wilson95": interval(tp, tp + fn),
        "false_positives": ids[flags & good].tolist(),
        "missed": ids[(~flags) & bad].tolist(),
    }


def evaluate(y, p, ids, cutoff=None, uncertainty=False):
    if len(y) == 0 or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    result = {
        "n": len(y),
        "bad": int(y.sum()),
        "baseline_ap": float(y.mean()),
        "average_precision": None,
        "auc": None,
        "half": confusion(y, p >= 0.5, ids),
        "brier": float(np.mean((p - y) ** 2)),
    }
    if len(y) >= 10:
        top = np.zeros(len(y), bool)
        top[np.lexsort((ids, -p))[:10]] = True
        result["top_ten"] = confusion(y, top, ids)
    if cutoff is not None:
        result["review"] = confusion(y, p >= cutoff, ids)
    if np.unique(y).size == 2:
        result["average_precision"] = float(average_precision_score(y, p))
        result["auc"] = float(roc_auc_score(y, p))
        if uncertainty:
            rng = np.random.default_rng(SEED)
            groups = [np.flatnonzero(y == k) for k in (0, 1)]
            values = []
            for _ in range(3000):
                ix = np.concatenate([rng.choice(g, size=len(g)) for g in groups])
                values.append(
                    [roc_auc_score(y[ix], p[ix]), average_precision_score(y[ix], p[ix])]
                )
            result["stratified_bootstrap_95"] = dict(
                zip(
                    ("auc", "average_precision"),
                    np.percentile(values, [2.5, 97.5], axis=0).T.tolist(),
                    strict=True,
                )
            )
    return result


def predictions(rows, p):
    return [
        {
            "uid": r["uid"],
            "verdict": r["verdict"],
            "score": float(v),
            "source": r["source"],
            "stratum": "random" if r["lane"] == "random" else "challenge",
        }
        for r, v in zip(rows, p, strict=True)
    ]


def fit(root, out):
    path = root / "fit.jsonl"
    rows = get_rows(path, "fit", 110)
    names = sorted(rows[0]["features"])
    x = matrix(rows, names)
    y = np.array([r["bad"] for r in rows], dtype=int)
    ids = np.array([r["uid"] for r in rows])
    probabilities, folds = oof(x, y)
    cutoff = choose(y, probabilities)
    fitted = GradientBoostingClassifier(**CONFIG).fit(x, y)
    model = portable(fitted, names)
    np.testing.assert_allclose(
        output(model, x), fitted.predict_proba(x)[:, 1], rtol=0.0, atol=2e-14
    )
    model.update(
        config=CONFIG,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        review_cutoff=cutoff,
        target="Bad vs keep or borderline, one AI listener, rendered MIDI",
        fit_sha256=sha(path),
        features_sha256=sha(Path("experiments/arrangement_quality.py")),
        protocol_sha256=sha(root / "protocol.md"),
        training_ids=[r["id"] for r in rows],
        training_groups=[r["group"] for r in rows],
        training_audio=[r["audio_sha256"] for r in rows],
        training_midi=[r["midi_sha256"] for r in rows],
        training_uids=ids.tolist(),
    )
    out.mkdir(exist_ok=True, parents=True)
    save(out / "gbt.json", model)
    stats = evaluate(y, probabilities, ids, cutoff)
    save(
        out / "cross-validation.json",
        {
            "classifier_sha256": sha(out / "gbt.json"),
            "folds": folds,
            "repeats": 5,
            "scores": predictions(rows, probabilities),
            "review_cutoff": cutoff,
            "summary": stats,
            "importance": dict(
                zip(names, fitted.feature_importances_.tolist(), strict=True)
            ),
        },
    )
    print(
        "Fit",
        len(rows),
        "positives",
        stats["bad"],
        "OOF AP",
        stats["average_precision"],
        "AUC",
        stats["auc"],
        "cutoff",
        cutoff,
        flush=True,
    )
    print("Frozen", sha(out / "gbt.json"), flush=True)


def assess(root, out):
    model_path = out / "gbt.json"
    frozen = sha(model_path)
    model = json.loads(model_path.read_text())
    if (
        frozen
        != json.loads((out / "cross-validation.json").read_text())["classifier_sha256"]
        or sha(root / "protocol.md") != model["protocol_sha256"]
        or sha(root / "fit.jsonl") != model["fit_sha256"]
    ):
        raise ValueError("Use the frozen model and sample")
    rows = get_rows(root / "assessment.jsonl", "assessment", 40)
    for field, key in (
        ("id", "training_ids"),
        ("group", "training_groups"),
        ("audio_sha256", "training_audio"),
        ("midi_sha256", "training_midi"),
        ("uid", "training_uids"),
    ):
        if not set(model[key]).isdisjoint(r[field] for r in rows):
            raise ValueError(f"Training overlap on {field}")
    x = matrix(rows, model["features"])
    p = output(model, x)
    labels = np.array([r["bad"] for r in rows], dtype=int)
    uid = np.array([r["uid"] for r in rows])
    cutoff = model["review_cutoff"]
    scores = predictions(rows, p)
    groups = {}
    for key in ("source", "stratum"):
        for name in sorted({s[key] for s in scores}):
            ix = np.array([s[key] == name for s in scores])
            groups[name] = evaluate(labels[ix], p[ix], uid[ix], cutoff)
    summary = evaluate(labels, p, uid, cutoff, uncertainty=True)
    save(
        out / "evaluation.json",
        {
            "classifier_sha256": frozen,
            "assessment_sha256": sha(root / "assessment.jsonl"),
            "review_cutoff": cutoff,
            "summary": summary,
            "subsets": groups,
            "scores": scores,
        },
    )
    print("Assessment", json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "assess"))
    p.add_argument("--root", type=Path, default=Path("docs/quality"))
    p.add_argument("--out", type=Path, default=Path("docs/quality"))
    a = p.parse_args()
    (fit if a.action == "fit" else assess)(a.root, a.out)
