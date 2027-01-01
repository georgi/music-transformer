"""Reconcile generated music with a shared set of sampled arrangements.

Check both handoffs. The plan must be a legal sequence for the arranger,
and every part actually reached by the player must have the same header.
Retain runs that run out of context. Compare each player to its own
unprompted generation, and both realizations of the same arrangements.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import compare as panels
from experiments.arranger_panel import PLAYER_XOR, aligned, describe, verify_plan_file
from experiments.colab import sha
from experiments.compare import read, write
from experiments.panel import SEEDS
from experiments.score_panel import compound_rows, verify, verify_sample
from src import score_codec as sc
from src.score_sampling import Policy


def check_song(folder, plans, codec, seed, manifest):
    path = folder / f"sample-{seed}"
    record = verify_sample(path, seed)
    plan = verify_plan_file(plans / f"plan-{seed}.npz", codec)
    if describe(plan) != manifest or manifest["sha256"] != record["plan_sha256"]:
        raise ValueError("Selected plan changed")
    with np.load(path.with_suffix(".score.npz"), allow_pickle=False) as d:
        score = d["score"]
    reached = aligned(score, plan)
    if (
        reached != record["headers_played"]
        or len(plan) != record["headers_planned"]
        or len(score) != record["steps"]
    ):
        raise ValueError("Reported length differs from realized arrangement")
    verify(score, codec)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
        if not np.array_equal(compound_rows(score, codec), d["rows"]):
            raise ValueError("Expanded notes changed")
    mask = (score[:, sc.KIND] == sc.TRACK) & (score[:, sc.A] != sc.DRUM)
    lag = score[mask, sc.B] - sc.NEW
    return {
        "headers_played": reached,
        "headers_planned": len(plan),
        "reached_last_header": len(plan) == reached,
        "pitched_parts": len(lag),
        "new": float(np.mean(lag == 0)) if len(lag) else None,
        "far": float(np.mean(lag >= 8)) if len(lag) else None,
    }


def check(root, player, codec, plan_folder="plans", panel="development", output=None):
    planner = root / "arranger"
    source = planner / plan_folder
    folder = planner / (output or player)
    spec = read(source / "panel.json")
    target = read(folder / "panel.json")
    seeds = SEEDS[panel]
    if (
        spec["architecture"] != "arranger"
        or target["architecture"] != "arranged"
        or spec["seeds"] != seeds
        or target["seeds"] != seeds
        or spec["weights_sha256"] != sha(planner / "best.pt")
        or spec["weights_sha256"] != target["arranger_sha256"]
        or target["weights_sha256"] != sha(root / player / "best.pt")
        or spec["step"] != target["arranger_step"]
        or target["player_seed_xor"] != PLAYER_XOR
        or any(
            spec[f] != target[f]
            for f in ("policy", "batch", "threads", "sampler", "max_steps")
        )
        or Policy(**spec["policy"]) != Policy()
        or target["max_steps"] != 8192
        or target["plans_sha256"] != sha(source / "plans.json")
    ):
        raise ValueError(f"Different policy, weights or plans in {folder}")
    manifest = read(source / "plans.json")
    return {
        str(k): check_song(folder, source, codec, k, manifest[str(k)]) for k in seeds
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument("--players", nargs="+", default=["score", "scale"])
    parser.add_argument("--listening", action="store_true")
    args = parser.parse_args()
    root = args.root
    cache = root / "compound.npz"
    with np.load(cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        corpus = str(data["source_sha256"])
    codec = sc.ScoreCodec(vocab)
    if args.listening:
        results = check(
            root, "scale", codec, "listening-plans", "listening", "listening"
        )
        write(root / "arranger" / "listening" / "plan-audit.json", results)
        print(results)
        return
    groups = {}
    audit = {}
    for player in args.players:
        rows = check(root, player, codec)
        name = "arranger+" + player
        audit[name] = rows
        solo = root / player / "development"
        cfg = read(solo / "panel.json")
        if (
            cfg["weights_sha256"] != sha(root / player / "best.pt")
            or cfg["seeds"] != SEEDS["development"]
            or Policy(**cfg["policy"]) != Policy()
            or cfg["max_steps"] != 8192
        ):
            raise ValueError(f"Different standalone player in {solo}")
        groups[player] = panels.score(solo, vocab, save=False)
        groups[name] = panels.score(root / "arranger" / player, vocab, save=True)
        print(
            name,
            len(rows),
            "checked,",
            sum(r["reached_last_header"] for r in rows.values()),
            "reached the last header",
            flush=True,
        )
    results = panels.compare(groups)
    results.update(
        {
            "reference": panels.summarize(
                panels.reference(cache, root, vocab)["stats"]
            ),
            "corpus": corpus,
            "median_fields": sorted(panels.MEDIANS),
            "plans": audit,
            "paired_with_player": {},
        }
    )
    for player in args.players:
        name = "arranger+" + player
        results["paired_with_player"][name] = panels.compare(
            {k: groups[k] for k in (player, name)}
        )["paired"][name]
    arranged = {k: groups[k] for k in audit}
    results["paired_realizations"] = panels.compare(arranged)["paired"]
    write(root / "arranger" / "realizations.json", results)


if __name__ == "__main__":
    main()
