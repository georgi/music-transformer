"""Does a pretrained Qwen3 predict written music more easily than controls?

Run after experiments.classical_reward_audit. No training or generation.
"""

import json
import math

import numpy as np
import torch

from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import load
from experiments.classical_motif_probe import interval
from experiments.classical_reward_audit import variants
from experiments.classical_similarity import examples
from experiments.classical_trial import ROOT
from experiments.openscore import sha
from src import score_codec as sc


def ending(window):
    # The swap ends at bar 32. Allow four common bars before scoring new notes.
    # Earlier references may have different lags, so omit track instructions.
    return (window[:, sc.MEASURE] >= 37) & (window[:, sc.KIND] == sc.NOTE)


@torch.inference_mode()
def predict(model, windows):
    a, b = windows["original"], windows["swap"]
    # Match the predicted fields, instrument and bar, excluding link addresses.
    if not np.array_equal(a[ending(a), : sc.LEFT], b[ending(b), : sc.LEFT]):
        raise ValueError("Unmatched ending targets")
    scores = {}
    for kind, window in windows.items():
        rows = torch.as_tensor(window, dtype=torch.long)[None]
        states = model.hidden(rows[:, :-1])
        target = rows[:, 1:]
        bits = float(sum(model.losses(states, target))) / math.log(2)
        notes = int(window[:, sc.COUNT].sum())
        scores[kind] = {"bits": bits, "notes": notes}
        if kind in ("original", "swap"):
            keep = torch.from_numpy(ending(window)[1:])
            n = int(keep.sum())
            scores[kind]["ending_notes"] = n
            if n:
                loss = sum(model.losses(states[:, keep], target[:, keep]))
                scores[kind]["ending_bits"] = float(loss) / math.log(2)
    return scores


def compare(rows, kind, prefix=""):
    differences, groups = [], []
    for row in rows:
        a, b = row["original"], row[kind]
        n, m = a[prefix + "notes"], b[prefix + "notes"]
        if kind == "swap" and n != m:
            raise ValueError("Different note counts after swapping")
        if n and m:
            differences.append(b[prefix + "bits"] / m - a[prefix + "bits"] / n)
            groups.append(row["work"])
    return {
        "movements": len(groups),
        "works": len(set(groups)),
        "original_lower": sum(d > 0 for d in differences),
        "control_lower": sum(d < 0 for d in differences),
        "delta_bits_per_note": interval(differences, groups) if groups else None,
    }


def evaluate(root, audit):
    trial = json.loads((root / "qwen3-trial.json").read_text())
    model, c, meta = load(root / "qwen3-v1/best.pt", TARGET)
    if (
        meta["weights"] != trial["weights"]["qwen3"]
        or meta["corpus"] != trial["corpus"]
    ):
        raise ValueError("Expected the same Qwen3 version and corpus")
    model.eval()
    by_id = {r["piece"]: r for r in audit["pieces"]}
    results = []
    for _, key, packed in examples({"pieces": {}}, 48, root, c):
        windows = {}
        for kind, score in variants(packed, c):
            if kind == "loop8":
                continue
            (block,) = c.windows(score, model.context)
            if block[:, sc.COUNT].sum() != by_id[key][kind]["notes"]:
                raise ValueError("Note count differs from audit")
            windows[kind] = block
        results.append(
            {"piece": key, "work": by_id[key]["work"], **predict(model, windows)}
        )
    if {r["piece"] for r in results} != by_id.keys() or len(results) != len(by_id):
        raise ValueError("Mismatched validation movements")
    return {
        **meta,
        "swap": compare(results, "swap"),
        "swap_ending": compare(results, "swap", "ending_"),
        "loop16": compare(results, "loop16"),
        "pieces": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(3)
    source = ROOT / "structure-reward-audit.json"
    audit = json.loads(source.read_text())
    if sha(ROOT / "qwen3-trial.json") != audit["panel_sha256"]:
        raise ValueError("Mismatch with original panel")
    report = {"audit_sha256": sha(source)}
    for seed, folder in [(37, ROOT), (71, ROOT / "seed71")]:
        run = evaluate(folder, audit)
        print(seed, {k: v for k, v in run.items() if k != "pieces"}, flush=True)
        report[str(seed)] = run
    (ROOT / "structure-reward-likelihood.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
