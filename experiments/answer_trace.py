"""Does the head that retrieves a player's earlier note work across instruments?"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.note_path import exchange, summarize
from experiments.score_panel import checkpoint
from src import score_codec as sc


def match(examples, excluded):
    """Minimize total absolute lag discrepancy without replacing a control.

    With absolute distances a sorted assignment is optimal. The dynamic
    program either skips the next control or pairs it with the next case.
    No pitch or model response is used here.
    """
    available = sorted(
        (x for x in examples if x["single_use"] and x["song"] not in excluded),
        key=lambda x: (x["lag"], x["song"]),
    )
    cases = [x for x in available if x["role"] == "other"]
    used = {x["song"] for x in cases}
    controls = [x for x in available if x["role"] == "same" and x["song"] not in used]
    n, m = len(cases), len(controls)
    if not n or n > m or n != len(used) or m != len({x["song"] for x in controls}):
        raise ValueError("Need distinct songs and at least one control per handoff")
    costs = np.full((n + 1, m + 1), np.inf)
    costs[0] = 0
    for i, a in enumerate(cases, 1):
        for j, b in enumerate(controls, 1):
            assign = costs[i - 1, j - 1] + abs(a["lag"] - b["lag"])
            costs[i, j] = min(assign, costs[i, j - 1])
    shifts = [1 if k % 2 == 0 else -1 for k in range(n)]
    random.Random(26715).shuffle(shifts)
    pairs = []
    j = m
    for i in range(n, 0, -1):
        while costs[i, j] == costs[i, j - 1]:
            j -= 1
        pairs.append((cases[i - 1], controls[j - 1], shifts[i - 1]))
        j -= 1
    return list(reversed(pairs))


def intervene(model, raw, item, head, delta):
    s, t = item["source"], item["query"]
    if not (
        item["single_use"]
        and len(raw) == t + 1
        and raw[t, sc.MEASURE] - raw[s, sc.MEASURE] == item["lag"]
        and raw[s, sc.A] == raw[t, sc.A]
        and (raw[s, sc.PROGRAM] == raw[t, sc.PROGRAM]) == (item["role"] == "same")
    ):
        raise ValueError("Invalid answer prefix or replayed source")
    trial = {
        "source": s,
        "query": t,
        "rows_sha256": item["digest"],
        "source_lag": item["lag"],
        "delta": delta,
    }
    return dict(exchange(model, raw, trial, head), delta=delta, id=item["id"])


def contrast(trials):
    def recovery(role):
        return {
            k: {
                "gain": t["restore"]["value"]["original"]
                - t["restore"]["unchanged"]["original"]
            }
            for k, t in trials[role].items()
        }

    return bootstrap_delta(recovery("same"), recovery("other"), "gain")


def run(root, panel):
    weights = root / "best.pt"
    prior = root / "distant-note.json"
    original = read(prior)
    head = original["summary"]["selected"]
    discovery = list(original["songs"])[: original["summary"]["discovery"]]
    model, _, spec, step = checkpoint(weights)
    if (
        original["version"] != 1
        # Only the chosen head ID and discovery song IDs cross devices.
        # Both endpoints of every new intervention run here, on CPU.
        or original["device"] not in ("cpu", "cuda")
        or original["step"] != step
        or original["weights"] != sha(weights)
        or not spec["references"]
        or model.rotary != "token"
        or any(
            [model.onsets, model.outline, model.profile, model.pointer, model.vertical]
        )
    ):
        raise ValueError("Use the plain model from the original head search")
    trials = {"other": {}, "same": {}}
    with np.load(panel, allow_pickle=False) as scores:
        manifest = json.loads(str(scores["manifest"]))
        pairs = match(manifest["examples"], set(map(int, discovery)))
        for k, (case, control, shift) in enumerate(pairs):
            for item in (case, control):
                trials[item["role"]][str(k)] = intervene(
                    model, scores[item["id"]], item, head, shift
                )
            print(k + 1, case["id"], control["id"], flush=True)
    report = {key: summarize(records) for key, records in trials.items()}
    write(
        root / "answer-trace.json",
        {
            "version": 1,
            "step": step,
            "device": "cpu",
            "discovery_device": original["device"],
            "weights": original["weights"],
            "panel": sha(panel),
            "prior": sha(prior),
            "head": head,
            "summary": report,
            "recovery_other_minus_same": contrast(trials),
            "trials": trials,
        },
    )
    for k, r in report.items():
        print(k, r["restore"]["value"]["original"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--panel", type=Path, default=Path("data/research/answer-probe.npz")
    )
    torch.set_num_threads(1)
    args = parser.parse_args()
    run(args.root, args.panel)
