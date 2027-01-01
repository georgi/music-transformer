"""When a player declines to name a previous part, will it write it anyway?"""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.expansion import choose, masks
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src.score_expansion import expand
from src.score_sampling import Policy, ScoreSampler, ScoreState

DRAWS = 16


def library(state, program):
    """All reachable performances, counting aliases only once."""
    roots = {
        root
        for (bar, pg, meter), root in state.history.items()
        if pg == program and meter == state.meter and 0 < state.bar - bar <= sc.MAX_LAG
    }
    return {
        tuple(
            tuple(r[1:5]) for r in state.rows[root + 1 : root + 1 + state.sizes[root]]
        )
        for root in roots
    }


def patterns(old):
    # A branch that diverges in pitch or timing cannot recover an exact
    # match later. Its probability is counted as a miss, never resampled.
    full = {tuple(r[:2] for r in part) for part in old}
    starts = {part[:i] for part in full for i in range(1, len(part) + 1)}
    return full, starts


def outcome(events, old, full, starts):
    heard, attacks = [], ()
    for row in events:
        if row[sc.KIND] != sc.NOTE:
            return int(tuple(heard) in old), int(attacks in full)
        heard.append(tuple(row[1:5]))
        attacks += (tuple(row[1:3]),)
        if attacks not in starts:
            return 0, 0
    raise ValueError("Missing end of part")


def continuation(sampler):
    while True:
        yield sampler.advance()


@torch.inference_mode()
def given_new(model, codec, prefix, program, seeds):
    state = ScoreState(codec, continuation=prefix[0, 0] == sc.CONT)
    for row in prefix[1:].tolist():
        if state.push(*row[:5]) != row:
            raise ValueError("Unreachable input")
    old = library(state, program)
    if not old:
        return old, [(0, 0)] * len(seeds)
    if len(prefix) + 1 + max(map(len, old)) > model.context:
        raise ValueError("Not enough context to finish a possible match")
    full, starts = patterns(old)
    # Feed the recording only up to the query. The NEW header is fixed in
    # this conditional branch, even for songs whose true answer was a sign.
    state.push(sc.TRACK, program, sc.NEW)
    past, bars, parts = model.prefill(prefix)
    results = []
    for seed in seeds:
        sampler = ScoreSampler(
            model, codec, seed, Policy(temperature=1), trace=False, reserve=False
        )
        sampler.state = deepcopy(state)
        # Only the KV cache mutates within this part. Restore its exact
        # prefix between draws. New notes have their own part dictionary.
        past.crop(len(prefix))
        sampler.cache = past, bars, parts.copy()
        results.append(outcome(continuation(sampler), old, full, starts))
    return old, results


def estimate(prob, outcomes):
    exact, played = np.mean(outcomes, axis=0)
    return {
        "sign": prob,
        "conditional_exact": float(exact),
        "conditional_attacks": float(played),
        "exact": float(prob + (1 - prob) * exact),
        "attacks": float(prob + (1 - prob) * played),
    }


def trial(model, codec, raw, prior, seeds):
    if prior["digest"] != hashlib.sha256(raw.tobytes()).hexdigest():
        raise ValueError("Changed music")
    controls, query = masks(raw)
    end = int(np.flatnonzero(query)[0])
    prefix = raw[:end]
    program = int(raw[end, sc.A])
    y, _ = expand(prefix, controls["pitched"][:end])
    scores = {}
    first = None
    for key, x in (("original", prefix), ("pitched", y)):
        bank, hits = given_new(model, codec, x, program, seeds)
        if first is not None and bank != first:
            raise ValueError("Changed available performances")
        first = bank
        prob = prior["predictions"][key]["first"]["reuse"]
        scores[key] = estimate(prob, hits)
    return {"program": program - 2, "candidates": len(first), **scores}


def summarize(trials):
    a, b = [{k: t[j] for k, t in trials.items()} for j in ("original", "pitched")]
    return {
        field: {
            "original": float(np.mean([d[field] for d in a.values()])),
            "pitched": float(np.mean([d[field] for d in b.values()])),
            "change": bootstrap_delta(a, b, field),
        }
        for field in next(iter(a.values()))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="Directory of the expansion panel")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--audit", type=Path, default=root / "augmentation-overlap.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out or args.root
    ref = out / "expansion.json"
    prior = read(ref)
    weights = args.root / "best.pt"
    if sha(weights) != prior["weights"] or sha(args.audit) != prior["audit"]:
        raise ValueError(
            "Use the expansion study on the same weights and held-out panel"
        )
    model, codec, spec, _ = checkpoint(weights)
    trials = {}
    for key, raw in choose(
        args.cache,
        args.audit,
        codec,
        spec,
        model.context,
        len(prior["trials"]),
        skip=prior.get("skip", 0),
    ):
        start = 306174 + 100 * int(key)
        trial_seeds = range(start, start + DRAWS)
        trials[key] = trial(model, codec, raw, prior["trials"][key], trial_seeds)
        if len(trials) % 4 == 0:
            print(len(trials), key, flush=True)
    report = summarize(trials)
    write(
        out / "sounding-return.json",
        {
            "version": 1,
            "probe": sha(ref),
            "weights": prior["weights"],
            "draws": DRAWS,
            "trials": trials,
            "summary": report,
        },
    )
    print(report)


if __name__ == "__main__":
    main()
