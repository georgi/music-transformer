"""Intervene on reuse goals and measure whether songs reach their own goals.

At fixed instrument choices and music, replace just the two-rate code on
the PLAN row. Cross the resulting transformer states with the two settings
of the lag correction. The four combinations separate effects transmitted
through attention from the effect of this learned output adjustment.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint, verify
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from src import score_codec as sc
from src import score_profile as sr
from src.score_sampling import Policy

# Positive bins are (lo, hi]. The midpoint of bin 3 is 25%.
GOALS = {"base": (3, 1), "near": (5, 1), "far": (3, 3)}
ZONES = {"near": slice(1, 8), "far": slice(8, None)}


def achieved(rows):
    """Keep silent, unfinished and short cases visible in the denominator."""
    if len(rows) < 2 or rows[1, sc.KIND] != sc.PLAN:
        raise ValueError("Missing length and profile")
    code = int(rows[1, sc.B])
    if not 1 <= code <= len(sr.PAIRS):
        raise ValueError("Invalid reuse profile")
    lags = (
        rows[(rows[:, sc.KIND] == sc.TRACK) & (rows[:, sc.A] != sc.DRUM), sc.B] - sc.NEW
    )
    record = {
        "code": code,
        "n": len(lags),
        "bars": int((rows[:, sc.KIND] == sc.BAR).sum()),
        "ended": bool(rows[-1, sc.KIND] == sc.EOS),
        "achieved_code": sr.encode(lags) if len(lags) else None,
    }
    for zone, level in zip(ZONES, sr.PAIRS[code - 1], strict=True):
        matches = (lags > 0) & (lags < 8) if zone == "near" else lags >= 8
        low, high = max(0, level - 1) / sr.LEVELS, level / sr.LEVELS
        rate = float(matches.mean()) if len(lags) else None
        record[zone] = {
            "bin": level,
            "target": (low + high) / 2,
            "actual": rate,
            "error": None if rate is None else rate - (low + high) / 2,
            "hit": None
            if rate is None
            else sr.PAIRS[record["achieved_code"] - 1][int(zone == "far")] == level,
        }
    return record


def summarize(trials):
    records = [t["outcome"] for t in trials.values()]
    active = [r for r in records if r["n"]]
    metrics = {
        "songs": len(records),
        "pitched": len(active),
        "finished": sum(r["ended"] for r in records),
        "both": sum(r["achieved_code"] == r["code"] for r in active),
    }
    for key in ZONES:
        vals = [r[key] for r in active]
        metrics[key] = {
            name: float(np.mean([v[name] for v in vals])) if vals else None
            for name in ("target", "actual", "error", "hit")
        }
        metrics[key]["mae"] = (
            float(np.mean([abs(v["error"]) for v in vals])) if vals else None
        )
    controlled = {
        k: t["interventions"] for k, t in trials.items() if t.get("interventions")
    }
    if controlled:
        baseline = {k: t["base"] for k, t in controlled.items()}
        metrics["effects"] = {
            name: {
                zone: bootstrap_delta(
                    baseline, {k: t[name] for k, t in controlled.items()}, zone
                )
                for zone in ZONES
            }
            for name in next(iter(controlled.values()))
            if name != "base"
        }
    return metrics


@torch.inference_mode()
def trace(model, codec, rows, policy):
    """Read each probability only where that distance is legally available."""
    if model.profile is None or not policy.references:
        raise ValueError("Need a reuse-profile model with references enabled")
    verify(rows, codec, policy.references)
    x = torch.tensor(rows, dtype=torch.long)
    history = [] if policy.needs_history else None
    _, allowed = alternatives(
        x, codec, True, history_features=history, min_lag=policy.alignment_min_lag
    )
    track = x[x[:, sc.KIND] == sc.TRACK]
    pitched = track[:, sc.A] != sc.DRUM
    if not pitched.any():
        return None
    hist = torch.as_tensor(np.asarray(history)) if history is not None else None
    eligible = {z: pitched & allowed[:, sl].any(-1) for z, sl in ZONES.items()}

    def rates(states, target):
        p = reference_probs(model, states, target, allowed, policy, hist)
        out = {}
        for z, sl in ZONES.items():
            idx = eligible[z]
            out[z] = float(p[idx, sl].sum(1).mean()) if idx.any() else None
            out[z + "_n"] = int(idx.sum())
        return out

    def replay(pair):
        v = x.clone()
        v[1, sc.B] = sr.PAIRS.index(pair) + 1
        return model.hidden(v[None, :-1])[0], v[1:]

    base_h, base_y = replay(GOALS["base"])
    result = {"base": rates(base_h, base_y)}
    for z in ZONES:
        h, y = replay(GOALS[z])
        result[z + "_direct"] = rates(base_h, y)
        result[z + "_transformer"] = rates(h, base_y)
        result[z + "_both"] = rates(h, y)
    return result


@torch.inference_mode()
def response(head):
    """Change one causal count at a time at fixed goal, log odds in bits."""
    code = sr.PAIRS.index((3, 3)) + 1
    curves = {}
    for i, zone in enumerate(ZONES):
        curves[zone] = {}
        for n in (20, 100, 400):
            rows = []
            for pct in range(0, 61, 5):
                counts = [n, n // 4, n // 4]
                counts[1 + i] = n * pct // 100
                adj = head.adjustment(torch.tensor([code]), torch.tensor([counts]))
                values = adj[0, [1, 8]].float() / math.log(2)
                rows.append([pct / 100, *values.tolist()])
            curves[zone][str(n)] = rows
    return curves


def validation(args, codec, context):
    excluded = {
        int(k) for k, v in read(args.overlap)["8"]["records"].items() if v["matches"]
    }
    with np.load(args.cache, allow_pickle=False) as d:
        if json.loads(str(d["vocab"])) != codec.vocab:
            raise ValueError("Wrong validation vocabulary")
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    n = 0
    for i in np.random.default_rng(88512).permutation(len(songs)):
        if i in excluded:
            continue
        raw = next(codec.windows(songs[i], context))
        if raw[-1, sc.KIND] != sc.EOS or raw[1, sc.A] < 32 or not achieved(raw)["n"]:
            continue
        yield str(i), raw
        n += 1
        if n == args.count:
            return
    raise ValueError("Insufficient validation songs")


def panel_rows(panel, manifest):
    for seed in manifest["seeds"]:
        with np.load(panel / f"sample-{seed}.score.npz", allow_pickle=False) as d:
            yield str(seed), d["score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--panel", type=Path, help="Omit to use recorded validation music"
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument(
        "--overlap", type=Path, default=Path("data/research/validation-overlap.json")
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--outcomes-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.profile or not run["references"] or sha(args.weights) != digest:
        parser.error("Use a stable profile checkpoint with references")
    if args.panel:
        manifest = read(args.panel / "panel.json")
        if manifest["weights_sha256"] != digest:
            parser.error("Panel and checkpoint do not match")
        policy = Policy(**manifest["policy"])
        stream = panel_rows(args.panel, manifest)
    else:
        policy = Policy()
        stream = validation(args, codec, model.context)
    trials = {}
    for label, rows in stream:
        out = achieved(rows)
        if not args.panel and out["achieved_code"] != out["code"]:
            raise ValueError("Validation labels do not match the recorded parts")
        item = {"outcome": out}
        if not args.outcomes_only:
            item["interventions"] = trace(model, codec, rows, policy)
        trials[label] = item
        if len(trials) % 8 == 0:
            print(len(trials), label, flush=True)
    metrics = summarize(trials)
    write(
        args.out,
        {
            "sha256": digest,
            "step": step,
            "goals": GOALS,
            "source": str(args.panel or "validation"),
            "policy": vars(policy),
            "summary": metrics,
            "response": response(model.profile),
            "songs": trials,
        },
    )
    print(args.out, {k: v for k, v in metrics.items() if k != "effects"})
    for name, result in metrics.get("effects", {}).items():
        print(name, {k: v["mean_change"] if v else None for k, v in result.items()})


if __name__ == "__main__":
    main()
