"""Replay a sampled cluster, then change its predecessor with identical draws."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.panel import save_sample
from experiments.recall_audio import excerpt
from experiments.score_panel import checkpoint, verify, verify_sample
from experiments.stack_source import rebuild, span
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import Policy, ScoreSampler


@torch.inference_mode()
def matched(model, codec, raw, seed, policy, source, target, keep=1):
    a, b = span(raw, source)
    c, d = span(raw, target)
    if (
        not (a < a + keep < b < c)
        or model.pointer
        or model.vertical
        or model.echo
        or model.onsets
    ):
        raise ValueError("Check onset pair and checkpoint")
    # Read the original random stream up to the first target note. Only
    # advance it on actual draws, exactly as during ordinary generation.
    replay = ScoreSampler(model, codec, seed, policy, trace=False, reserve=False)
    hidden = model.hidden(torch.tensor(raw[None, :c], dtype=torch.long))[0]
    for i, h in enumerate(hidden, 1):
        if not np.array_equal(replay.choose(h), raw[i]):
            raise ValueError(f"Original draw differs at {i}")
    rng = replay.rng.get_state().clone()

    def branch(prefix):
        s = ScoreSampler(model, codec, seed, policy, trace=False, reserve=False)
        s.state = rebuild(codec, prefix, policy)
        s.rng.set_state(rng)
        s.cache = model.prefill(np.asarray(s.state.rows[:-1]))
        for _ in range(sc.PITCHES):
            row = s.advance()
            if row[sc.KIND] != sc.NOTE or row[sc.A] != raw[c, sc.A]:
                return np.array(s.state.rows[:-1], dtype=raw.dtype)
        raise ValueError("Onset exceeded the pitch range")

    original = branch(raw[: c + 1])
    if not np.array_equal(raw[:d], original):
        raise ValueError("Original cluster did not replay")
    left = np.r_[raw[: a + keep], raw[b : c + 1]]
    revised = branch(left)

    # Outside the chosen two onsets, leave the rest of the notes alone.
    # Reconstruct the indices of every later part after changing row counts.
    def complete(prefix):
        all_rows = np.r_[prefix, raw[d:]]
        state = rebuild(codec, all_rows, policy)
        result = np.asarray(state.rows, dtype=raw.dtype)
        verify(result, codec, references=policy.references)
        return result

    return {
        "original": raw,
        "source": complete(np.r_[left, raw[c + 1 : d]]),
        "response": complete(revised),
    }, {
        "source": a,
        "target": c,
        "original": [b - a, d - c],
        "response": [keep, len(revised) - len(left) + 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--source", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--keep", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = args.sample.with_suffix("").with_suffix("")
    seed = int(base.name.removeprefix("sample-"))
    verify_sample(base, seed)
    digest = sha(args.weights)
    model, codec, _, step = checkpoint(args.weights)
    cfg = read(args.sample.parent / "panel.json")
    if (
        digest != cfg["weights_sha256"]
        or digest != sha(args.weights)
        or sha(args.sample) != read(base.with_suffix(".json"))["score_sha256"]
    ):
        raise ValueError("Changed weights or score")
    with np.load(args.sample, allow_pickle=False) as data:
        raw = data["score"]
    a, b = [int(raw[i, sc.MEASURE]) for i in [args.source, args.target]]
    pg = int(raw[args.source, sc.PROGRAM])
    if a + 1 != b or raw[args.target, sc.PROGRAM] != pg:
        raise ValueError("Use adjacent bars and the same instrument for listening")
    takes, info = matched(
        model,
        codec,
        raw,
        seed,
        Policy(**cfg["policy"]),
        args.source,
        args.target,
        args.keep,
    )
    args.out.mkdir(exist_ok=True, parents=True)
    info.update(weights=digest, step=step, sample=sha(args.sample), bars=[a, b])
    for k, take in takes.items():
        save_sample(
            args.out / k,
            excerpt(take, codec, a, b, pg),
            tokenizer(),
            seed,
            info=dict(info, mode=k),
        )
    write(args.out / "matched.json", info)
    print(info)


if __name__ == "__main__":
    main()
