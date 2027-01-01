"""Play two identical 16-bar prompts, then let the player write four bars.

The prompt is an original guitar and sax piece, never used for pretraining.
We supply the length, instrumentation and meter through bar 17. There are
no future chord, track or attack hints. Compare only under paired seeds.
"""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.answer_demo import performance, write_midi
from experiments.colab import sha
from experiments.compare import write
from experiments.score_panel import checkpoint, verify
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_expansion import expand
from src.score_sampling import Policy, ScoreSampler, ScoreState

SEEDS = (7, 19, 42, 123)


def prompts(codec):
    """ABAB, the first two phrases played twice, with space for an ending."""
    music = performance(codec)
    head = music[: np.flatnonzero(music[:, 0] == codec.bar)[8]]
    # Supply four empty measures to set the length. Their contents and the
    # ending in the written demo are never shown to the model.
    block = np.concatenate((head, head, np.tile(head[:2], (4, 1))))
    raw, _ = codec._encode(block, False, False, True)
    x = raw[: np.flatnonzero(raw[:, 0] == sc.BAR)[16] + 1]
    choice = (
        (x[:, sc.KIND] == sc.TRACK)
        & (x[:, sc.A] != sc.DRUM)
        & (x[:, sc.MEASURE] >= 9)
        & (x[:, sc.B] > sc.NEW)
    )
    y, _ = expand(x, choice)
    if not choice.any() or not np.array_equal(
        codec.decode(x, partial=True), codec.decode(y, partial=True)
    ):
        raise ValueError("The prompts must sound identical")
    for prefix in (x, y):
        verify(prefix, codec)
    return {"signs": x, "written": y}


def align_history(state, canonical):
    """When a sign is rewritten, earlier aliases must not become extra choices.

    Map each historical occurrence to the latest *written* root of that
    exact performance. A sampled sign still names the most recent occurrence,
    whose link already points to that root, so it remains stream-verifiable.
    """
    if canonical.history.keys() != state.history.keys():
        raise ValueError("Instrument entries differ")
    latest = {}
    for key, root in canonical.history.items():
        latest[root] = state.history[key]
    state.history = {k: latest[r] for k, r in canonical.history.items()}


def setup(model, codec, inputs, key, seed, policy):
    sampler = ScoreSampler(model, codec, seed, policy, trace=True).prime(inputs[key])
    canonical = ScoreState(codec)
    for row in inputs["signs"][1:]:
        canonical.push(*row[:5].tolist())
    align_history(sampler.state, canonical)
    return sampler


def report(raw, prefix):
    suffix = raw[len(prefix) :]
    tracks = suffix[(suffix[:, sc.KIND] == sc.TRACK) & (suffix[:, sc.A] != sc.DRUM)]
    return {
        "notes": int(suffix[:, sc.COUNT].sum()),
        "pitched_parts": len(tracks),
        "repeats": int((tracks[:, sc.B] > sc.NEW).sum()),
        "lag_eight": int((tracks[:, sc.B] == sc.NEW + 8).sum()),
        "choices": [
            [int(r[sc.MEASURE]), int(r[sc.A]) - 2, int(r[sc.B]) - sc.NEW]
            for r in tracks
        ],
        "end": {sc.EOS: "EOS", sc.MORE: "MORE"}.get(int(raw[-1, sc.KIND]), "LIMIT"),
    }


@torch.inference_mode()
def run(weights, out):
    torch.set_num_threads(1)
    model, codec, _, step = checkpoint(weights)
    if model.outline or model.profile:
        raise ValueError("Do not supply hints about future music")
    inputs = prompts(codec)
    tok = tokenizer()
    policy = Policy()
    if codec.vocab != tok.vocab:
        raise ValueError("Mismatched decoder")
    settings = {
        "weights": sha(weights),
        "step": step,
        "prompts": {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in inputs.items()
        },
        "policy": asdict(policy),
        "seeds": list(SEEDS),
    }
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    for seed in SEEDS:
        for key, prefix in inputs.items():
            sampler = setup(model, codec, inputs, key, seed, policy)
            raw = sampler.generate(min(model.context, len(prefix) + 768))
            verify(raw, codec)
            name = f"{key}-{seed}"
            data = out / (name + ".npz")
            np.savez_compressed(data, rows=raw, trace=sampler.trace)
            details = report(raw, prefix)
            if details["end"] != "LIMIT":
                sound = out / (name + ".mid")
                write_midi(tok, codec, raw, sound)
                details["midi_sha256"] = sha(sound)
            records[name] = {**details, "sha256": sha(data)}
            write(out / "results.json", {**settings, "examples": records})
            print(
                name,
                details["repeats"],
                details["pitched_parts"],
                details["end"],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root / "best.pt", args.root / "endings")
