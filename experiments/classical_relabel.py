"""Listen to a counterfactual Qwen3 quartet. Preserve the prefix and all sampler rules.

The intervention changes only the past embeddings in the transformer cache.
Group references in the played score remain in the canonical most-recent format.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from symusic import Score

from experiments.classical_ab import prefix_digest, read
from experiments.classical_audio import RATE, render, save
from experiments.classical_continue import GIVEN, LENGTH
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import export_sample, load, songs
from experiments.classical_handoff import agreement, bars, relabel
from experiments.classical_trial import PLAYERS, ROOT
from experiments.score_panel import verify
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler, append_cache


def first_part_root(prefix):
    tracks = (prefix[:, sc.KIND] == sc.TRACK) & (prefix[:, sc.MEASURE] == GIVEN)
    k = np.flatnonzero(tracks)[0]
    return int(prefix[prefix[k, sc.LINK], sc.MEASURE])


@torch.inference_mode()
def run(root):
    folder = root / "continuations" / "qwen3"
    meta = read(folder / "samples.json")
    item = next(v for v in meta["pieces"] if v["source"] == "StringQuartets")
    model, c, ckpt = load(root / PLAYERS["qwen3"][1] / "best.pt", TARGET)
    if any(meta[k] != v for k, v in ckpt.items()) or meta["temperature"] != 0.95:
        raise ValueError("Different model, source or temperature")
    with np.load(folder / "StringQuartets.npz", allow_pickle=False) as data:
        raw = data["score"]
    if prefix_digest(raw) != item["prefix_sha256"]:
        raise ValueError("The opening changed")
    boundary = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[GIVEN]
    given = raw[: boundary + 1]
    source = first_part_root(given)
    other, changes = relabel(given, c, bar=GIVEN, source=source)
    dest = root / "continuations" / "relabel"
    dest.mkdir(parents=True, exist_ok=True)
    stats = {
        **ckpt,
        "seed": item["seed"],
        "source": source,
        "changed_rows": changes.tolist(),
    }
    clips = []
    sequences = {}
    for name, prefix in [("regular", given), ("earliest", other)]:
        sampler = ScoreSampler(
            model, c, item["seed"], Policy(length=LENGTH, temperature=0.95)
        ).prime(given)
        sampler.cache = model.prefill(prefix[:-1], past=append_cache(model))
        out = sampler.generate()
        verify(out, c)
        if not np.array_equal(given, out[: len(given)]) or (
            name == "regular" and not np.array_equal(out, raw)
        ):
            raise ValueError("Control generation changed")
        packed = c.decode(out, partial=True)
        sequences[name] = bars(packed, c)
        np.savez_compressed(dest / (name + ".npz"), score=out)
        midi = dest / (name + ".mid")
        export_sample(packed, c, midi)
        perf = Score(midi)
        audio = render(perf, seconds=perf.to("second").end() + 3)
        clip = audio[
            round((item["handoff_seconds"] - 2.4) * RATE) : round(
                (item["handoff_seconds"] + 9.6) * RATE
            )
        ].copy()
        clip[:640] *= np.linspace(0, 1, 640)[:, None]
        clip[-640:] *= np.linspace(1, 0, 640)[:, None]
        clips.append(clip)
        save(audio, dest / (name + ".mp3"))
        print(name, len(out), flush=True)
    save(
        np.concatenate([clips[0], np.zeros((RATE, 2), dtype=np.float32), clips[1]]),
        dest / "quartet.mp3",
    )
    # Only now open the original continuation for comparison.
    human = next(
        m
        for rec, m in songs(TARGET, c, "validation")
        if rec["digest"] == item["digest"]
    )
    for k, v in sequences.items():
        stats[k] = agreement(v, bars(human, c))
    (dest / "result.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["regular"], stats["earliest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.root)
