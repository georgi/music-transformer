"""Vary only the middle of the four-note cue to a player on a new instrument."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.answer_entry import align, path
from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc

FIELDS = (
    "drop",
    "gain",
    "key_gain",
    "new_pitch_gain",
    "attention",
    "original",
    "edited",
    "bits",
)


def recast(raw, pairs, shift):
    indices = [pairs[k][1] for k in (1, 2)]
    if (
        shift not in (-1, 1)
        or len(pairs) != 5
        or any(
            raw[t, sc.KIND] != sc.NOTE
            or not 1 <= int(raw[t, sc.B]) + shift <= sc.PITCHES
            for t in indices
        )
    ):
        raise ValueError("Invalid change to the middle pitches")
    other = raw.copy()
    other[indices, sc.B] += shift
    return other


def analyze(model, raw, item, trial, head):
    pairs = align(raw, item)
    if (
        pairs is None
        or trial["digest"] != item["digest"]
        or pairs != [(r["source"], r["query"]) for r in trial["path"]]
    ):
        raise ValueError("Mismatched five-attack trial")
    result = {"original": trial["path"][-1]}
    for label, shift in [("down", -1), ("up", 1)]:
        rows = recast(raw, pairs, shift)
        result[label] = path(model, rows, item, [pairs[-1]], head, trial["delta"])[0]
    return result


def summarize(trials):
    a = {k: v["original"] for k, v in trials.items()}
    b = {
        k: {f: (v["down"][f] + v["up"][f]) / 2 for f in FIELDS}
        for k, v in trials.items()
    }
    return {
        f: {
            "intact": mean(v[f] for v in a.values()),
            "altered": mean(v[f] for v in b.values()),
            "intact_minus_altered": bootstrap_delta(b, a, f),
        }
        for f in FIELDS
    }


def replay(root, evaluate):
    """Run a new query intervention on the same weights, sources and songs."""
    parent = root / "answer-entry.json"
    prior = read(parent)
    weights = root / "best.pt"
    if (
        sha(weights) != prior["weights"]
        or sha(root / "distant-note.json") != prior["prior"]
        or read(root / "distant-note.json")["summary"]["selected"] != prior["head"]
    ):
        raise ValueError("Use the existing weights and selected head")
    model, _, _, step = checkpoint(weights)
    if step != prior["step"]:
        raise ValueError("Checkpoint step changed")
    trials = {}
    for name, digest in prior["panels"].items():
        panel = root.parent / (name + ".npz")
        if digest != sha(panel):
            raise ValueError("Validation panel has changed")
        with np.load(panel, allow_pickle=False) as d:
            for item in json.loads(str(d["manifest"]))["examples"]:
                key = item["id"]
                if key not in prior["trials"]:
                    continue
                p = prior["trials"][key]
                if p["panel"] != name or key in trials:
                    raise ValueError("Panel participant mismatch")
                trials[key] = evaluate(model, d[key], item, p, prior["head"])
                print(len(trials), key, flush=True)
    if not trials or trials.keys() != prior["trials"].keys():
        raise ValueError("Did not reproduce the original selection")
    return parent, prior, trials


def run(root):
    parent, prior, trials = replay(root, analyze)
    error = max(r["max_error"] for t in trials.values() for r in t.values())
    if error > 2e-4:
        raise ValueError("Unpatched trajectory error")
    summary = summarize(trials)
    result = {
        "version": 1,
        "weights": prior["weights"],
        "prior": sha(parent),
        "head": prior["head"],
        "max_error": error,
        "summary": summary,
        "trials": trials,
    }
    write(root / "answer-middle.json", result)
    for k in ("drop", "attention", "gain"):
        print(k, summary[k], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    run(p.parse_args().root)
