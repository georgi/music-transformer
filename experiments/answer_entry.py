"""At which attack does a player begin to use another instrument's line?

Reconstruct the five queries from the existing handoff panels. For each query
separately, edit only the corresponding source pitch. Restore the original key
or value for one head at that query. The current pitch and later events never
enter the transformer. Selection of the phrase uses the first four pitches.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.answer_probe import played_events
from experiments.answer_trace import intervene
from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc


def align(raw, item):
    """Require five written, previously unreplayed source notes and five written targets."""
    if (
        item["role"] != "other"
        or item["query"] + 1 != len(raw)
        or item["program"] == item["source_program"]
        or hashlib.sha256(raw.tobytes()).hexdigest() != item["digest"]
    ):
        raise ValueError("Invalid handoff example")
    events, copies = played_events(raw)
    dest = events[item["program"] + 2][-5:]
    distance = 16 * item["lag"]
    prior = [
        n for n in events[item["source_program"] + 2] if n[0] <= dest[-1][0] - distance
    ][-5:]
    if (
        len(prior) != 5
        or len(dest) != 5
        or prior[-1][2] != item["source"]
        or dest[-1][2] != item["query"]
        or distance < 128
        or any(t[0] - s[0] != distance for s, t in zip(prior, dest, strict=True))
        or [n[1] for n in prior[:4]] != [n[1] for n in dest[:4]]
    ):
        raise ValueError("Misaligned source and answer")
    if (
        any(not n[3] for n in prior + dest)
        or any(copies[n[4]] for n in prior)
        or any(n[1] in (1, sc.PITCHES) for n in prior)
    ):
        return None
    return [(s[2], t[2]) for s, t in zip(prior, dest, strict=True)]


def path(model, raw, item, pairs, head, delta):
    results = []
    for s, t in pairs:
        prefix = raw[: t + 1]
        cue = dict(
            item,
            source=s,
            query=t,
            single_use=True,
            digest=hashlib.sha256(prefix.tobytes()).hexdigest(),
        )
        outcome = intervene(model, prefix, cue, head, delta)
        base = outcome["insert"]["unchanged"]
        shifts = outcome["restore"]
        old = shifts["unchanged"]["original"]
        results.append(
            {
                "source": s,
                "query": t,
                "lag": item["lag"],
                "pitch_matches": bool(raw[t, sc.B] == raw[s, sc.B]),
                "bits": -float(np.log2(base["observed"])),
                "original": base["original"],
                "edited": old,
                "drop": base["original"] - old,
                "gain": shifts["value"]["original"] - old,
                "key_gain": shifts["key"]["original"] - old,
                "new_pitch_gain": shifts["unchanged"]["changed"] - base["changed"],
                "attention": outcome["attention"][0],
                "max_error": outcome["max_error"],
            }
        )
    return results


def summarize(trials):
    if not trials or any(len(r["path"]) != 5 for r in trials.values()):
        raise ValueError("Need a full trajectory for each song")
    rows = [{k: v["path"][i] for k, v in trials.items()} for i in range(5)]
    metrics = (
        "original",
        "edited",
        "bits",
        "drop",
        "gain",
        "key_gain",
        "new_pitch_gain",
        "attention",
        "pitch_matches",
    )
    result = {
        "count": len(trials),
        "means": [
            {f: mean(float(v[f]) for v in x.values()) for f in metrics} for x in rows
        ],
    }
    for i in [3, 4]:
        result[f"note_{i + 1}_minus_first"] = {
            f: bootstrap_delta(rows[0], rows[i], f)
            for f in ("drop", "gain", "key_gain", "new_pitch_gain", "attention")
        }
    return result


def run(root):
    weights = root / "best.pt"
    prior = root / "distant-note.json"
    first = read(prior)
    head = first["summary"]["selected"]
    discovery = list(first["songs"])[: first["summary"]["discovery"]]
    audit = root.parent / "augmentation-overlap.json"
    screen = read(audit)
    omit = set(screen["potential_songs"]) | set(map(int, discovery))
    model, _, spec, step = checkpoint(weights)
    if (
        first["step"] != step
        or first["weights"] != sha(weights)
        or screen["split"] != "validation"
        or not spec["references"]
        or model.rotary != "token"
        or any(
            [
                model.onsets,
                model.outline,
                model.profile,
                model.pointer,
                model.vertical,
                model.reprise,
                model.passage,
            ]
        )
    ):
        raise ValueError("Use the plain model and its own independent head search")
    selected, panels = [], {}
    for name in ("answer-probe", "answer-pilot"):
        panel = root.parent / (name + ".npz")
        panels[name] = sha(panel)
        with np.load(panel, allow_pickle=False) as d:
            manifest = json.loads(str(d["manifest"]))
            if manifest["source"] != screen["corpus"] or manifest.get(
                "pilot_only", False
            ) != (name == "answer-pilot"):
                raise ValueError("Select the right validation panels")
            for item in manifest["examples"]:
                if item["role"] != "other" or item["song"] in omit:
                    continue
                raw = d[item["id"]]
                pairs = align(raw, item)
                if pairs:
                    selected.append((name, raw, item, pairs))
    if not selected or len({i["song"] for _, _, i, _ in selected}) != len(selected):
        raise ValueError("Need distinct songs")
    shifts = [1 if k % 2 == 0 else -1 for k in range(len(selected))]
    random.Random(16874).shuffle(shifts)
    trials = {}
    print("Selected", len(selected), head, flush=True)
    for j, ((name, raw, item, pairs), delta) in enumerate(
        zip(selected, shifts, strict=True), 1
    ):
        trial = path(model, raw, item, pairs, head, delta)
        trials[item["id"]] = {
            "panel": name,
            "digest": item["digest"],
            "delta": delta,
            "path": trial,
        }
        print(j, item["id"], flush=True)
    error = max(t["max_error"] for v in trials.values() for t in v["path"])
    if error > 2e-4:
        raise ValueError("The unpatched trajectory did not reproduce the original")
    report = {
        "version": 1,
        "weights": first["weights"],
        "step": step,
        "prior": sha(prior),
        "head": head,
        "panels": panels,
        "audit": sha(audit),
        "max_error": error,
        "summary": summarize(trials),
        "trials": trials,
    }
    write(root / "answer-entry.json", report)
    print(report["summary"]["note_4_minus_first"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    run(p.parse_args().root)
