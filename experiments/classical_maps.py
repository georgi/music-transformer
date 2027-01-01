"""Pair each measured attention map with the loss of the same four bars."""

import argparse
import json
from pathlib import Path

import numpy as np

FIELDS = ("distant", "recent", "header", "self", "peak", "entropy_bits")


def passage(trace, history):
    if any(trace[k] != history[k] for k in ("group", "rows_sha256")):
        raise ValueError("Different passages in attention and history")
    if trace["meters"] != 4:
        raise ValueError("Expected the meter queries of bars 65 to 68")
    data = np.asarray([[layer[k] for layer in trace["layers"]] for k in FIELDS])
    if data.shape != (len(FIELDS), 8, 8) or not np.isfinite(data).all():
        raise ValueError("Expected eight layers of eight attention heads")
    if not np.allclose(data[:4].sum(axis=0), 1.0, atol=1e-5):
        raise ValueError("Attention regions must cover the entire history")
    if np.any(data < -1e-6) or np.any(data[:5] > 1 + 1e-6):
        raise ValueError("Invalid attention values")
    modes = history["modes"]
    return {
        "heads": data,
        "full": modes["full"]["bpn"],
        "hidden": modes["attention_16"]["bpn"],
    }


def summarize(rows):
    def compact(row):
        return {
            "heads": row["heads"].round(5).tolist(),
            "full": round(row["full"], 6),
            "hidden": round(row["hidden"], 6),
        }

    mean = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
    return [compact(mean), *map(compact, rows)]


def build(root, seeds, manifest):
    names = {r["digest"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    runs = {}
    ids, order, corpus = None, None, None
    for seed in seeds:
        base = root if seed == 37 else root / f"seed{seed}"
        models = {}
        for label, sub in [("Llama", "score-v1"), ("Qwen3", "qwen3-v1")]:
            folder = base / sub
            weights = json.loads((folder / "completed.json").read_text())["best_sha256"]
            trace, history = (
                json.loads((folder / "evaluation" / name).read_text())
                for name in ("attention.json", "history.json")
            )
            if corpus is None:
                corpus = trace["corpus"]
            if any(
                r["weights"] != weights or r["corpus"] != corpus
                for r in (trace, history)
            ):
                raise ValueError("Probe does not match the selected player or corpus")
            if (history["start"], history["bars"]) != (65, 4):
                raise ValueError("Unexpected history intervention")
            a, h = trace["pieces"], history["pieces"]
            current = {i: p["rows_sha256"] for i, p in a.items()}
            if ids is None:
                ids = current
                order = sorted(
                    ids, key=lambda i: (names[i]["work"], names[i]["movement"], i)
                )
            if ids != current or a.keys() != h.keys() or not ids:
                raise ValueError("Mismatched passages across models or training seeds")
            models[label] = summarize([passage(a[i], h[i]) for i in order])
        runs[seed] = models
    titles = [f"Mean over {len(order)} passages"]
    for i in order:
        r = names[i]
        work = r["work"].replace("_", " ").replace("/", " · ")
        titles.append(f"{work} · {r['movement']}")
    data = json.dumps(
        {"runs": runs, "titles": titles, "fields": FIELDS},
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_suffix(".html").read_text()
    (root / "qwen3-maps.html").write_text(html.replace("__DATA__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research/classical"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[37, 71])
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/training/classical/manifest.jsonl")
    )
    args = parser.parse_args()
    build(args.root, args.seeds, args.manifest)
