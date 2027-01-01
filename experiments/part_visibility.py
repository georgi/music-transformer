"""Compare playing a reference versus spelling out the exact same notes.

The expanded context is a legal but noncanonical representation. It gives
the transformer more tokens, changes relative distances and removes a lag
symbol. It is a useful diagnostic, not a pure ablation of a single input.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments import part_intervention as part
from experiments.branch_cache import retrieval_paths
from experiments.colab import sha
from experiments.compare import write
from experiments.ensemble import predict
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src import score_vertical as sv


def expand(rows, trial):
    """Replace the last retrieval. Return a prefix including the target."""
    i, root, q = trial["now"], trial["root"], trial["query"]
    if not (root < i and i + 2 == q and rows[i, sc.LINK] == root):
        raise ValueError("Expected the preceding part to be a reference")
    n = int(rows[i, sc.COUNT])
    notes = rows[root + 1 : root + n + 1].copy()
    if (
        not n
        or (notes[:, sc.KIND] != sc.NOTE).any()
        or (notes[:, sc.LINK] != root).any()
    ):
        raise ValueError("Invalid source part")
    notes[:, sc.LINK] = i
    for field in [sc.MEASURE, sc.LEFT]:
        notes[:, field] = rows[i, field]
    changed = np.vstack([rows[: i + 1], notes, rows[i + 1 : q + 1]])
    changed[i, [sc.B, sc.LINK, sc.COUNT]] = sc.NEW, 0, 0
    changed[-1, sc.LINK] = q + n - 1
    return changed


def outcomes(p, pitch):
    """Average over the two directions of change, keeping the query fixed."""
    return {
        "p_target": float(p[0, pitch - 1]),
        "bits": float(-p[0, pitch - 1].log2()),
        "tv": float((p[1:] - p[0]).abs().sum(1).mean() * 0.5),
        "drop": float(p[0, pitch - 1] - p[1:, pitch - 1].mean()),
    }


@torch.inference_mode()
def measure(model, codec, rows, trial, *, cached=True):
    q, onset, pitch = trial["query"], trial["onset"], trial["pitch"]
    visible = expand(rows, trial)
    if model.training or len(visible) > model.context:
        raise ValueError("Expected an evaluation model and in-context prefix")
    if not np.array_equal(
        codec.decode(rows[: q + 1], partial=True), codec.decode(visible, partial=True)
    ):
        raise ValueError("Writing out the part changed the music")
    # Intervene on the retrieved vector at the earlier and current locations.
    x = torch.tensor(rows[:q], dtype=torch.long)
    y = torch.tensor(rows[q], dtype=torch.long)
    inputs = part.change_vectors(model, x, trial, only_onset=onset)
    batch = x[None].expand(len(inputs), -1, -1)
    if model.form:
        inputs = model.form(inputs, batch[..., sc.KIND])
    if cached:
        prefix, h = retrieval_paths(model, inputs, batch, trial)
    else:
        h = model.decode_embeddings(inputs, batch).last_hidden_state[:, -1]
    # Now spell the part out. Only the single shared onset is shifted.
    tokens = torch.tensor(visible[:-1], dtype=torch.long)
    eligible = (
        (tokens[:, sc.KIND] == sc.NOTE)
        & (tokens[:, sc.LINK] == trial["now"])
        & (tokens[:, sc.A] == onset)
    )
    (at,) = torch.where(eligible)[0].tolist()
    alt = tokens.repeat(3, 1, 1)
    alt[1:, at, sc.B] += torch.tensor([-1, 1])
    masks = compact_masks = None
    if model.vertical:
        # In this comparison we change the realized note in both pathways.
        # The earlier retrieval control cannot affect this bar's live mask.
        masks = sv.query_context(alt, y)
        torch.testing.assert_close(masks[:1], sv.query_context(x[None], y))
        compact_masks = masks[[0, 0, 0, 1, 2]]
    p = predict(model, h, y, masks=compact_masks, prefix=x)
    alt_h = (
        prefix.replay(model.contextualize(alt), alt, trial["now"])
        if cached
        else model.hidden(alt)[:, -1]
    )
    expanded = predict(model, alt_h, y, masks=masks, prefix=tokens)
    return {
        **trial,
        "earlier_row": trial["earlier"],
        "inserted": len(visible) - q - 1,
        "base_change": float((expanded[0] - p[0]).abs().sum() * 0.5),
        "earlier": outcomes(p[:3], pitch),
        "compact": outcomes(p[[0, 3, 4]], pitch),
        "written": outcomes(expanded, pitch),
    }


def summarize(trials):
    stats = {"n": len(trials)}
    for k in ("tv", "drop", "p_target", "bits"):

        def values(condition, field=k):
            return {i: {field: r[condition][field]} for i, r in trials.items()}

        stats[k] = {
            key: float(np.mean([r[key][k] for r in trials.values()]))
            for key in ("earlier", "compact", "written")
        }
        stats[k]["delta"] = bootstrap_delta(values("compact"), values("written"), k)
        if k in ("tv", "drop"):
            stats[k]["location"] = bootstrap_delta(
                values("earlier"), values("compact"), k
            )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not model.parts or not run["references"]:
        parser.error("Choose a model with a part dictionary")

    def find(rows):
        for r in part.candidates(rows):
            n = int(rows[r["now"], sc.COUNT])
            if len(r["chord"]) == 1 and r["query"] + n + 1 <= model.context:
                yield r

    trials = {}
    for j, rows, trial in part.examples(
        args.cache, codec, args.overlap, model.context, args.count, find=find
    ):
        trials[j] = measure(model, codec, rows, trial)
        if len(trials) % 16 == 0:
            print(len(trials), j, flush=True)
    stats = summarize(trials)
    write(
        args.out, {"weights": digest, "step": step, "summary": stats, "songs": trials}
    )
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
