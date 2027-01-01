"""Score the same first-instrument decisions with both players on three histories.

Use 48-bar validation openings and each model's 48-bar panel. A copy here means
an explicit, legal part reference at least eight bars back. One melodic return
may include many or no such actions.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.classical_evaluate import TARGET, load, songs
from experiments.classical_motif_probe import interval
from experiments.classical_recall import Recall
from experiments.classical_trial import PLAYERS, ROOT
from experiments.openscore import sha
from src import score_codec as sc

ARMS = ("baseline", "qwen3")


def checked(root, c, source, panel):
    if source == "validation":
        wanted = {x["id"] for x in panel}
        for rec, packed in songs(TARGET, c, "validation"):
            starts = np.flatnonzero(packed[:, 0] == c.bar)
            if len(starts) < 48:
                continue
            if len(starts) > 48:
                packed = packed[: starts[48]]
            wanted.remove(rec["digest"])
            (raw,) = c.windows(packed, 32767)
            yield rec["group"], packed, raw
        if wanted:
            raise ValueError("Missing reference openings")
        return
    for row in panel:
        path = root / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError("Saved generation changed")
        with np.load(path, allow_pickle=False) as data:
            raw = data["score"]
        yield row["id"], c.decode(raw, partial=True), raw


def summarize(trackers):
    if any(not t.rows for t in trackers.values()):
        raise ValueError("No reference opportunities")
    a, b = (np.concatenate(trackers[k].rows) for k in ARMS)
    groups = trackers["baseline"].groups
    if groups != trackers["qwen3"].groups or not np.array_equal(
        a[:, [0, 1, 4]], b[:, [0, 1, 4]]
    ):
        raise ValueError("Unpaired reference decisions")
    labels = np.asarray(groups)
    result = {"choices": len(a), "groups_with_choices": len(set(groups))}
    for category, selected in [
        ("all", np.ones(len(a), bool)),
        ("no_cue", a[:, 0] == 0),
        ("cue", a[:, 0] == 1),
    ]:
        if not selected.any():
            continue

        def estimate(values, keep=selected):
            return interval(values[keep], labels[keep])

        result[category] = {
            "choices": int(selected.sum()),
            "actual": estimate(a[:, 1]),
            "baseline": estimate(a[:, 2]),
            "qwen3": estimate(b[:, 2]),
            "paired": estimate(b[:, 2] - a[:, 2]),
            "decision_bits": estimate(b[:, 3] - a[:, 3]),
        }
    return result


@torch.inference_mode()
def run(root):
    meta = json.loads((root / "qwen3-trial.json").read_text())
    models = {}
    for arm in ARMS:
        model, c, ckpt = load(root / PLAYERS[arm][1] / "best.pt", TARGET)
        if ckpt["weights"] != meta["weights"][arm] or ckpt["corpus"] != meta["corpus"]:
            raise ValueError("Mismatched panels and players")
        models[arm] = model
    limit = min(m.context for m in models.values())
    result = {"weights": meta["weights"], "corpus": meta["corpus"], "sources": {}}
    for source in (*ARMS, "validation"):
        trackers = {arm: Recall(m) for arm, m in models.items()}
        panel = meta["panels"]["48"]["pieces"][source]
        excluded = 0
        for i, (group, section, raw) in enumerate(checked(root, c, source, panel), 1):
            if (raw[:, sc.KIND] == sc.BAR).sum() != 48:
                raise ValueError("Need 48 complete bars")
            if len(raw) > limit:
                excluded += 1
                continue
            x = torch.as_tensor(raw, dtype=torch.long)[None, :-1]
            for arm, tracker in trackers.items():
                states = models[arm].hidden(x)
                tracker.collect(c, group, section, raw, states)
            if i % 16 == 0:
                print(source, i, flush=True)
        if i != len(panel):
            raise ValueError("Incomplete panel")
        result["sources"][source] = {
            "pieces": len(panel),
            "excluded": excluded,
            **summarize(trackers),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = run(args.root)
    (args.root / "qwen3-contexts.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
