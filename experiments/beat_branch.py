"""Reproduce a heard continuation and change only the end of one dense part."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.listen_blind import load
from experiments.panel import save_sample
from experiments.score_panel import checkpoint, compound_rows, verify
from experiments.stack_source import continue_part, rebuild
from src import score_codec as sc
from src import score_onsets as so
from src.music_corpus import tokenizer
from src.score_sampling import Policy, ScoreSampler

ARMS = {
    "original": Policy(),
    "chord": Policy(chord_tail="lakh"),
    "both": Policy(chord_tail="lakh-beat"),
}


def boundaries(raw, bar, pg):
    match = (raw[:, sc.MEASURE] == bar) & (raw[:, sc.PROGRAM] == pg + 2)
    notes = np.flatnonzero(match & (raw[:, sc.KIND] == sc.NOTE))
    for i in notes:
        if so.excess_beat(raw[: i + 1]) == 0:
            return int(notes[0]), int(i + 1), int(notes[-1] + 1)
    raise ValueError("No four-tick threshold in this written part")


def stats(notes):
    counts = Counter((int(r[sc.A]) - 1) // 4 for r in notes)
    return {
        "notes": len(notes),
        "attacks": len({int(r[sc.A]) for r in notes}),
        "peak": max(counts.values()),
    }


def excerpt(raw, new, codec, pg, bar, end):
    # Keep every player that enters after the regenerated part unchanged.
    state = rebuild(codec, new, Policy())
    for row in raw[end:]:
        if row[sc.KIND] not in (sc.TRACK, sc.NOTE):
            break
        if row[sc.PROGRAM] <= pg + 2 or not state.allows(*row[:5]):
            raise ValueError("Cannot preserve later players in this bar")
        state.push(*row[:5].tolist())
    edited = np.asarray(state.rows, dtype=np.int16)
    verify(edited, codec)
    rows = compound_rows(edited, codec)
    bars = np.flatnonzero(rows[:, 0] == codec.bar)
    if len(bars) != bar:
        raise ValueError("Bar count changed")
    eos = np.zeros_like(rows[:1])
    eos[0, 0] = codec.vocab["EOS_None"]
    return np.concatenate([rows[:1], rows[bars[-2] :], eos])


@torch.inference_mode()
def replay(model, codec, raw, seed, cut):
    """Replay the exact original path to get the RNG at the decision."""
    at = int(np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[16]) + 1
    sampler = ScoreSampler(model, codec, seed, Policy()).prime(raw[:at])
    for i in range(at, cut):
        if not np.array_equal(sampler.advance(), raw[i]):
            raise ValueError(f"Original draw no longer reproduced at {i}")
    return sampler.rng.get_state()


@torch.inference_mode()
def finish(model, codec, prefix, policy, rng):
    sampler = ScoreSampler(model, codec, 0, policy, trace=True)
    sampler.state = rebuild(codec, prefix, policy)
    sampler.cache = model.prefill(prefix[:-1], past=sampler.cache[0])
    sampler.rng.set_state(rng)
    while len(sampler.state.rows) < model.context:
        if sampler.advance()[sc.KIND] != sc.NOTE:
            return np.asarray(sampler.state.rows[:-1], dtype=np.int16), sampler.trace
    raise ValueError("No space left to finish this part")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--song", default="376")
    p.add_argument("--bar", type=int, default=23)
    p.add_argument("--program", type=int, default=57)
    p.add_argument("--draws", type=int, default=32)
    args = p.parse_args()
    folder = args.root / "rollout"
    panel = read(folder / "result.json")
    weights = args.root / "best.pt"
    spec = panel["manifest"]
    if (
        spec["weights"] != sha(weights)
        or Policy(**spec["policy"]) != Policy()
        or spec["start"] != 17
        or args.draws < 1
        or args.bar < 17
    ):
        p.error("Expected an ordinary matched score rollout after 16 bars")
    torch.set_num_threads(spec["threads"])
    model, codec, _, _ = checkpoint(weights)
    tok = tokenizer()
    _, raw = load(folder, args.song)
    start, cut, end = boundaries(raw, args.bar, args.program)
    seed = panel["songs"][args.song]["seed"]
    rng = replay(model, codec, raw, seed, cut)
    prefix = raw[:cut]
    seeds = list(range(932001, 932001 + args.draws))
    args.out.mkdir(exist_ok=True, parents=True)
    report = {
        "weights": spec["weights"],
        "seed": seed,
        "song": args.song,
        "bar": args.bar,
        "program": args.program,
        "threshold": so.LAKH_BEAT_Q999[args.program],
        "start": start,
        "cut": cut,
        "end": end,
        "seeds": seeds,
        "arms": {},
    }
    for label, policy in ARMS.items():
        rows, trace = finish(model, codec, prefix, policy, rng)
        if label == "original" and not np.array_equal(rows, raw[:end]):
            raise ValueError("Lost original suffix")
        two = excerpt(raw, rows, codec, args.program, args.bar, end)
        save_sample(args.out / label, two, tok, seed)
        summary = stats(rows[start:])
        report["arms"][label] = {"heard": summary, "trace": trace}
        print(label, summary, flush=True)
    torch.set_num_threads(1)
    for label, policy in ARMS.items():
        takes = continue_part(model, codec, prefix, policy, seeds, 8, full=True)
        draws = [stats([*prefix[start:], *t]) for t in takes]
        averages = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        report["arms"][label].update(draws=draws, mean=averages)
        print(label, averages, flush=True)
    write(args.out / "comparison.json", report)


if __name__ == "__main__":
    main()
