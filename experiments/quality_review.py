"""Publish a small local listening index for a frozen bad-MIDI classifier."""

import csv
import json
from collections import Counter
from pathlib import Path

from experiments.quality_infer import sha

REPORT = Path("docs/quality")
DATA = Path("data/research/quality")


def percent(value):
    return "undefined" if value is None else f"{100 * value:.1f}%"


def view(report=REPORT, data=DATA):
    fit = json.loads((report / "cross-validation.json").read_text())
    ev = json.loads((report / "evaluation.json").read_text())
    model = json.loads((report / "gbt.json").read_text())
    if (
        fit["classifier_sha256"] != ev["classifier_sha256"]
        or sha(report / "gbt.json") != ev["classifier_sha256"]
    ):
        raise ValueError("Inconsistent frozen model")
    scores = {r["uid"]: r["score"] for r in fit["scores"] + ev["scores"]}
    rows = []
    for r in [
        json.loads(t) for t in (report / "listening.jsonl").read_text().splitlines()
    ]:
        name = r["uid"]
        version = "Full" if len(r["spans"]) == 1 else "Excerpts"
        filename = data / "auditions" / (name + ".mp3")
        if sha(filename) != r["audio_sha256"]:
            raise ValueError("Audio changed")
        rows.append(
            {
                "uid": name,
                "set": r["split"],
                "source": r["source"],
                "mode": version,
                "label": r["verdict"],
                "score": round(scores[name], 6),
                "cause": r["cause"],
                "note": r["note"],
                "spans": r["spans"],
                "id": r["id"],
            }
        )
    if len(rows) != 150 or len(scores) != 150:
        raise ValueError("Expected 150 scored performances")
    with (report / "labels.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = ev["summary"]
    metrics = {
        name: summary.get(name)
        for name in (
            "bad",
            "n",
            "auc",
            "average_precision",
            "baseline_ap",
            "review",
            "top_ten",
            "half",
            "stratified_bootstrap_95",
        )
    }
    counts = Counter(r["label"] for r in rows)
    top = summary["top_ten"]
    cutoff = model["review_cutoff"]
    study_rows = []
    for group, rec in [("All", summary), *ev["subsets"].items()]:
        study_rows.append(
            f"| {group} | {rec['n']} | {rec['bad']} | {percent(rec['baseline_ap'])} | {percent(rec['average_precision'])} | {percent(rec['auc'])} |"
        )
    ranked = Counter()
    marked = Counter()
    with (data / "ranking.jsonl").open() as f:
        for line in f:
            song = json.loads(line)
            ranked[song["source"]] += 1
            if song["flag"]:
                marked[song["source"]] += 1
    total = sum(ranked.values())
    if total != 77119:
        raise ValueError("Corpus row count changed")
    limits = summary.get("stratified_bootstrap_95", {})
    intervals = " ".join(
        f"{k} {percent(v[0])} to {percent(v[1])}." for k, v in limits.items()
    )
    review = (
        "No out-of-fold threshold reached the prespecified 85% precision at eight or more flags. Use ranking for review only."
        if cutoff is None
        else f"The review threshold selected on the fit set was {cutoff:.4f}. It flagged {sum(marked.values()):,} of {total:,} songs for inspection."
    )
    factors = sorted(fit["importance"], key=fit["importance"].get, reverse=True)[:5]
    lines = [
        "# Screening MIDI by ear",
        "",
        "[Browse the recordings and notes](review.html) · [Labels](labels.csv) · [Model](gbt.json) · [40-song evaluation](evaluation.json)",
        "",
        f"One AI listener rated 150 scores. I marked {counts['bad']} bad, {counts['borderline']} borderline and {counts['keep']} keep. The positive class is bad. The other two labels form the negative class.",
        "",
        "I heard the first 50 songs in full. At the user's request I switched to two four-second excerpts at 20% and 75% of each remaining recording. These can miss an ending, a gap or a loop. The labels describe the quantized score at 120 BPM through one SoundFont. They reflect the encoding and instrument rendering as well as the arrangement. File names, scores and the split were hidden during listening. Source batches became available at different times.",
        "",
        "## What the classifier found",
        "",
        f"Of the ten highest-ranked held-out recordings, **{top['tp']} were labeled bad**. The other picks were {', '.join(top['false_positives']) or 'none'}. There were {summary['bad']} bad labels in the 40 held-out songs. A random ten from this sample would average {summary['bad'] / 4:.2f} bad songs. The sample deliberately includes unusual music. It cannot establish the fraction of bad MIDI in the full corpus.",
        "",
        "| Assessment group | Songs | Bad | Positive fraction | Average precision | ROC AUC |",
        "|---|---:|---:|---:|---:|---:|",
        *study_rows,
        "",
        f"Stratified 95% bootstrap intervals on the assessment songs are {intervals} These condition on class counts and this one set of judgments.",
        "",
        review,
        "",
        "| Decision rule | Correct flags | False flags | Missed | Correct passes | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("review", "Review threshold"),
        ("half", "Score ≥ 0.50"),
        ("top_ten", "First ten"),
    ):
        if key in summary:
            m = summary[key]
            lines.append(
                f"| {label} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | {percent(m['precision'])} | {percent(m['recall'])} |"
            )
    lines += [
        "",
        "## Training and use",
        "",
        f"I used 110 fitting songs, including {fit['summary']['bad']} positive labels. The remaining 40 were scored after the classifier and cutoff were frozen. The fit set entries in the player use out-of-fold predictions. The portable JSON stores the intercept, splits, leaves and learning rate for 60 depth-two gradient-boosted trees. The {len(model['features'])} measurements describe notes and arrangements. The strongest split-importance features were "
        + ", ".join(f"`{k}`" for k in factors)
        + ". They are associations in a small set.",
        "",
        f"The [local ranking](../../data/research/quality/ranking.jsonl) covers {total:,} songs, including {ranked['clean']:,} from Lakh Clean, {ranked['pdmx']:,} from PDMX and {ranked['lmd-full']:,} from Lakh Full. In-sample scores are marked. The score is a relative review priority. No tracks were removed and no model was retrained on filtered music.",
        "",
        "Use Python 3.12 with NumPy 2.2.6 and scikit-learn 1.7.2 to reproduce the fit from the two included JSONL files. Inference on precomputed measurements only needs NumPy. Run from the repository root with a fresh output directory.",
        "",
        "```sh",
        "python -m experiments.quality_gbt fit --out logs/repeat-gbt",
        "python -m experiments.quality_gbt assess --out logs/repeat-gbt",
        "python -m experiments.quality_infer data/research/quality/clean.jsonl data/research/quality/pdmx.jsonl data/research/quality/lmd-full.jsonl --model logs/repeat-gbt/gbt.json --out logs/repeat-ranking.jsonl",
        "```",
        "",
        "[Original protocol](protocol.md) · [Excerpt change](snippets.md) · [Render correction](render-check.md) · [Cross-validation](cross-validation.json) · [Fit data](fit.jsonl) · [Assessment data](assessment.jsonl)",
    ]
    (report / "README.md").write_text("\n".join(lines) + "\n")
    template = Path("experiments/quality_review.html").read_text()
    payload = json.dumps(
        {"rows": rows, "summary": summary}, ensure_ascii=False
    ).replace("<", "\\u003c")
    (report / "review.html").write_text(template.replace("/*DATA*/", payload))
    print(counts, total, fit["summary"]["bad"], len(model["features"]))
    print(
        json.dumps(
            {k: v for k, v in metrics.items() if k not in ("top_ten", "half", "review")}
        )
    )
    for k in ("top_ten", "half", "review"):
        if metrics[k]:
            print(k, *(metrics[k][i] for i in ("tp", "fp", "fn", "tn")))


if __name__ == "__main__":
    view()
