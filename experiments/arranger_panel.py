"""Sample arrangements, then render the same decisions with different players."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.panel import SEEDS, register
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import SAMPLER, checkpoint, save_generated, verify_sample
from src import score_arranger as sa
from src import score_codec as sc
from src.pretraining import read_checkpoint
from src.score_model import ScoreModel
from src.score_sampling import Policy

SOURCES = (*SAMPLER, "src/score_arranger.py", "experiments/arranger_panel.py")
PLAYER_XOR = 0x5EED1048


def load_arranger(path):
    digest = sha(path)
    state = read_checkpoint(path)
    run = state["run"]
    if (
        run.get("architecture") != "arranger"
        or run.get("arranger") != sa.VERSION
        or run.get("codec") != sc.VERSION
        or not run["references"]
        or state["spec"]["parts"]
        or sha(path) != digest
    ):
        raise ValueError("Use a stable structural checkpoint")
    model = ScoreModel(**state["spec"])
    model.load_state_dict(state["model"])
    return model.eval(), sc.ScoreCodec(state["vocab"]), run, state["step"], digest


def signature(rows):
    return hashlib.sha256(rows.tobytes()).hexdigest()


def describe(plan):
    mask = (plan[:, sc.KIND] == sc.TRACK) & (plan[:, sc.A] != sc.DRUM)
    lag = plan[mask, sc.B] - sc.NEW
    return {
        "sha256": signature(plan),
        "headers": len(plan),
        "bars": int((plan[:, sc.KIND] == sc.BAR).sum()),
        "eos": bool(plan[-1, sc.KIND] == sc.EOS),
        "pitched_parts": len(lag),
        "copied": int((lag > 0).sum()),
        "distant": int((lag >= 8).sum()),
    }


def verify_plan_file(path, codec):
    meta = read(path.with_suffix(".json"))
    if sha(path) != meta["file_sha256"]:
        raise ValueError(f"Arrangement file changed at {path}")
    with np.load(path, allow_pickle=False) as data:
        rows = data["plan"]
    sa.verify_plan(rows, codec)
    if describe(rows) != meta["plan"]:
        raise ValueError(f"Arrangement metadata changed at {path}")
    return rows


def batches(seeds, size):
    for i in range(0, len(seeds), size):
        yield seeds[i : i + size]


def sample_plans(decoder, seeds, policy, output, batch):
    plans = {}
    for group in batches(seeds, batch):
        paths = {i: output / f"plan-{i}.npz" for i in group}
        for i, p in paths.items():
            if p.with_suffix(".json").exists():
                plans[i] = verify_plan_file(p, decoder.codec)
        if all(i in plans for i in group):
            continue
        result = decoder.generate(
            group, policy, decoder.model.context, sampler=sa.Arranger
        )
        for i, (raw, _, _) in zip(group, result, strict=True):
            if i in plans and not np.array_equal(plans[i], raw):
                raise ValueError(f"Arrangement batch replay differs at {i}")
        for i, (raw, sampler, _) in zip(group, result, strict=True):
            if i in plans:
                continue
            sa.verify_plan(raw, decoder.codec)
            path = paths[i]
            plans[i] = raw
            np.savez_compressed(
                path, plan=raw, trace=np.asarray(sampler.trace, dtype=np.float32)
            )
            info = {"file_sha256": sha(path), "plan": describe(raw)}
            write(path.with_suffix(".json"), info)
            print(
                "Plan",
                i,
                info["plan"]["bars"],
                info["plan"]["pitched_parts"],
                flush=True,
            )
    return plans


def aligned(score, plan):
    reached = sa.headers(score)
    if not np.array_equal(reached, plan[: len(reached)]):
        raise ValueError(
            "Player deviated from its scheduled entrances or reuse decisions"
        )
    if score[-1, sc.KIND] in (sc.EOS, sc.MORE) and len(reached) != len(plan):
        raise ValueError("Player ended before the arranger")
    return len(reached)


def play(decoder, seeds, plans, policy, output, batch, capture):
    def player(model, codec, seed, policy, **options):
        return sa.Player(
            model, codec, seed ^ PLAYER_XOR, policy, plan=plans[seed], **options
        )

    for group in batches(seeds, batch):
        paths = {i: output / f"sample-{i}" for i in group}
        previous = {}
        for i, p in paths.items():
            if p.with_suffix(".json").exists():
                info = verify_sample(p, i)
                if info.get("plan_sha256") != signature(plans[i]):
                    raise ValueError("Different plan in realized score")
                with np.load(p.with_suffix(".score.npz"), allow_pickle=False) as d:
                    previous[i] = d["score"]
                aligned(previous[i], plans[i])
        if len(previous) == len(group):
            continue
        result = decoder.generate(
            group,
            policy,
            decoder.model.context,
            trace=False,
            capture=capture,
            sampler=player,
        )
        for i, (raw, _, _) in zip(group, result, strict=True):
            if i in previous and not np.array_equal(previous[i], raw):
                raise ValueError(f"Player batch replay differs at {i}")
        for i, (raw, sampler, h) in zip(group, result, strict=True):
            if i not in previous:
                reached = aligned(raw, plans[i])
                save_generated(
                    paths[i],
                    i,
                    raw,
                    sampler,
                    hidden=h,
                    info={
                        "plan_sha256": signature(plans[i]),
                        "headers_played": reached,
                        "headers_planned": len(plans[i]),
                    },
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arranger", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--player", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--panel", choices=SEEDS, default="development")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--capture", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.95)
    args = parser.parse_args()
    if (args.player is None) != (args.out is None):
        parser.error("Use --player and --out together")
    if min(args.batch, args.threads) < 1 or args.capture < 0:
        parser.error("Invalid execution settings")
    torch.set_num_threads(args.threads)
    seeds = args.seeds or SEEDS[args.panel]
    if len(set(seeds)) != len(seeds):
        parser.error("Choose distinct seeds")
    policy = Policy(temperature=args.temperature)
    arranger, codec, run, step, digest = load_arranger(args.arranger)
    spec = {
        "torch": str(torch.__version__),
        "threads": args.threads,
        "batch": args.batch,
        "seeds": seeds,
        "policy": asdict(policy),
        "sampler": {p: sha(Path(p)) for p in SOURCES},
        "max_steps": arranger.context,
        "corpus": run["digest"],
    }
    register(
        args.plans,
        {**spec, "architecture": "arranger", "weights_sha256": digest, "step": step},
    )
    plans = sample_plans(
        BatchedDecoder(arranger, codec), seeds, policy, args.plans, args.batch
    )
    write(args.plans / "plans.json", {i: describe(plans[i]) for i in seeds})
    if args.player:
        key = sha(args.player)
        model, other, config, updates = checkpoint(args.player)
        if (
            sha(args.player) != key
            or not config["references"]
            or model.outline
            or model.profile
            or model.context != arranger.context
            or config["digest"] != run["digest"]
            or codec.vocab != other.vocab
        ):
            parser.error("Use compatible arranger and player checkpoints on one corpus")
        register(
            args.out,
            {
                **spec,
                "architecture": "arranged",
                "weights_sha256": key,
                "step": updates,
                "capture": args.capture,
                "arranger_sha256": digest,
                "arranger_step": step,
                "plans_sha256": sha(args.plans / "plans.json"),
                "player_seed_xor": PLAYER_XOR,
            },
        )
        play(
            BatchedDecoder(model, other),
            seeds,
            plans,
            policy,
            args.out,
            args.batch,
            args.capture,
        )


if __name__ == "__main__":
    main()
