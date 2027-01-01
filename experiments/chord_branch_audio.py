"""Play two paired endings of one part against the unchanged band."""

import argparse
from pathlib import Path

import numpy as np

from experiments.chord_branch import ARMS, select
from experiments.colab import sha
from experiments.compare import read
from experiments.panel import save_sample
from experiments.score_panel import compound_rows, verify_sample
from experiments.stack_source import rebuild
from src import score_codec as sc
from src import score_onsets as so
from src.music_corpus import tokenizer


def clips(raw, codec, case, index):
    stop = select(raw, burst=True)
    if not stop or stop != case["stop"]:
        raise ValueError("Different selected chord")
    bar = int(raw[stop - 1, sc.MEASURE])
    pg = int(raw[stop - 1, sc.PROGRAM]) - 2
    if (
        bar != case["bar"]
        or pg != case["program"]
        or case["tick"] + 1 != raw[stop - 1, sc.A]
        or so.excess_width(raw[:stop]) != 0
    ):
        raise ValueError("Different prefix")
    # Leave all other programs intact. Include only this bar and the one
    # before it, so no reference in the future can propagate the edit.
    end = stop
    while end < len(raw) and raw[end, sc.KIND] == sc.NOTE:
        end += 1
    limit = end
    while limit < len(raw) and raw[limit, sc.KIND] in (sc.NOTE, sc.TRACK):
        limit += 1
    out = {}
    for arm, policy in ARMS.items():
        state = rebuild(codec, raw[:stop], policy)
        take = case["arms"][arm]["takes"][index]
        for attrs in take:
            if not state.allows(sc.NOTE, *attrs):
                raise ValueError("Invalid sampled attack")
            state.push(sc.NOTE, *attrs)
        for row in raw[end:limit]:
            if not state.allows(*row[:5]):
                raise ValueError("The accompaniment no longer fits")
            state.push(*row[:5].tolist())
        rows = compound_rows(np.array(state.rows), codec)
        bars = np.flatnonzero(rows[:, 0] == codec.bar)
        eos = np.zeros_like(rows[:1])
        eos[0, 0] = codec.vocab["EOS_None"]
        out[arm] = np.concatenate((rows[:1], rows[bars[max(0, bar - 2)] :], eos))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research/scale")
    p.add_argument("--results", type=Path, default=root / "chord-branch.json")
    p.add_argument(
        "--panel", type=Path, default=root / "checks/panels/scale/development"
    )
    p.add_argument("--out", type=Path, default=root / "chord-clips")
    p.add_argument("--piece", type=int, default=71022)
    p.add_argument("--draw", type=int, default=925101)
    args = p.parse_args()
    d = read(args.results)
    if d["panel"] != sha(args.panel / "panel.json"):
        p.error("Panel changed")
    prefix = args.panel / f"sample-{args.piece}"
    verify_sample(prefix, args.piece)
    tok = tokenizer()
    case = d["trials"]["stress"][str(args.piece)]
    with np.load(prefix.with_suffix(".score.npz"), allow_pickle=False) as archive:
        takes = clips(
            archive["score"],
            sc.ScoreCodec(tok.vocab),
            case,
            d["seeds"].index(args.draw),
        )
    args.out.mkdir(exist_ok=True, parents=True)
    for name, music in takes.items():
        save_sample(
            args.out / f"{args.piece}-{args.draw}-{name}",
            music,
            tok,
            args.draw,
            info={
                "piece": args.piece,
                "arm": name,
                "bar": case["bar"],
                "study": sha(args.results),
            },
        )


if __name__ == "__main__":
    main()
