"""Does a retrieved instrument's content affect the *next* instrument?

Find a referenced pitched part followed immediately by a new pitched part
with a shared onset. Shift the contents retrieved for that bar by one
semitone in either direction. As a location control, apply the same changes
at an earlier retrieval of the same original part. All observed input tokens,
the complete outline, all lag choices and the source notes stay unchanged.

The experimental unit is one point in a validation song. Select it without
looking at model outputs or restricting the target's relationship to the
retrieved pitches. Only the next event and onset are given to the pitch head.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.branch_cache import retrieval_paths
from experiments.colab import sha
from experiments.compare import write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src import score_vertical as sv

CONDITIONS = ("clean", "earlier_down", "earlier_up", "now_down", "now_up")


def candidates(rows):
    kind = rows[:, sc.KIND]
    last = {}
    groups = {}
    for i in np.flatnonzero(kind == sc.TRACK):
        pg, ref = rows[i, sc.A : sc.B + 1]
        if pg == sc.DRUM or ref == sc.NEW:
            continue
        root = int(rows[i, sc.LINK])
        previous = last.get(root)
        last[root] = int(i)
        if previous is None or i + 2 >= len(rows):
            continue
        if (
            kind[i + 1] != sc.TRACK
            or rows[i + 1, sc.B] != sc.NEW
            or kind[i + 2] != sc.NOTE
        ):
            continue
        bar = int(rows[i, sc.MEASURE])
        separation = bar - int(rows[previous, sc.MEASURE])
        note = rows[i + 2]
        if separation > 32 or not 1 < note[sc.B] < sc.PITCHES:
            continue
        if root not in groups:
            groups[root] = rows[(kind == sc.NOTE) & (rows[:, sc.LINK] == root)]
        source = groups[root]
        if source[:, sc.B].min() <= 1 or source[:, sc.B].max() >= sc.PITCHES:
            continue
        chord = source[source[:, sc.A] == note[sc.A], sc.B].astype(int).tolist()
        if not chord:
            continue
        yield {
            "query": int(i + 2),
            "bar": bar,
            "root": root,
            "now": int(i),
            "earlier": previous,
            "separation": separation,
            "onset": int(note[sc.A]),
            "pitch": int(note[sc.B]),
            "chord": chord,
            "source_program": int(pg),
            "target_program": int(note[sc.PROGRAM]),
        }


def change_vectors(model, x, trial, *, only_onset=None):
    """Project the retrieved part before/after shifts, including its original context."""
    root = trial["root"]
    notes = (x[:, sc.KIND] == sc.NOTE) & (x[:, sc.LINK] == root)
    if not bool(notes.any()):
        raise ValueError("No previous source notes")
    base = model.embed(x[None])
    if model.outline:
        base = model.outline(base, x[None])
    source = base[0, notes]
    indices = x[notes, sc.B] + model.melodic
    lookup = model.backbone.embed_tokens
    shifted = torch.stack(
        [source, *(source + (lookup(indices + k) - lookup(indices)) for k in (-1, 1))]
    )
    if only_onset is not None:
        selected = x[notes, sc.A] == only_onset
        if int(selected.sum()) != 1:
            raise ValueError("Choose an onset with just one note")
        shifted = torch.where(selected[None, :, None], shifted, source[None])
    values = model.parts.mix(model.parts.encode(shifted).float().mean(1))
    inputs = model.parts(base, x[None])[0]
    # Check that the isolated clean vector recovers both actual retrievals.
    for j in [trial["now"], trial["earlier"]]:
        if not (x[j, sc.LINK] == root and x[j, sc.KIND] == sc.TRACK):
            raise ValueError("Mismatched reference")
        torch.testing.assert_close(
            base[0, j] + values[0], inputs[j], atol=2e-6, rtol=2e-5
        )
    alternatives = inputs[None].repeat(len(CONDITIONS), 1, 1)
    for i, j in enumerate((trial["earlier"], trial["now"])):
        alternatives[1 + i * 2 : 3 + i * 2, j] = base[0, j] + values[1:]
    return alternatives


@torch.inference_mode()
def measure(model, rows, trial, *, cached=True):
    q = trial["query"]
    x = torch.as_tensor(rows[:q], dtype=torch.long)
    y = torch.as_tensor(rows[q], dtype=torch.long)
    if not model.parts or model.training:
        raise ValueError("An evaluated model with part memory is required")
    inputs = change_vectors(model, x, trial)
    if model.form:
        inputs = model.form(inputs, x[:, sc.KIND].expand(len(inputs), -1))
    batch = x[None].expand(len(inputs), -1, -1)
    if cached:
        _, h = retrieval_paths(model, inputs, batch, trial)
    else:
        h = model.decode_embeddings(inputs, batch).last_hidden_state[:, -1]
    state = model.project(h)
    for i, token in enumerate(model._ids(y)[:2]):
        state, logits = model.attribute_step(state, i, token.expand(len(inputs)))
    if model.echo:
        logits = model.echo.query(logits, state, x, y, sc.B)
    if model.vertical:
        # This ablation edits only the pooled memory vector. Keep any
        # independent inputs to the pitch head at their original values.
        logits = model.vertical(logits, state, sv.query_context(x[None], y))
    logp = logits[:, : sc.PITCHES].float().log_softmax(-1)
    p = int(y[sc.B]) - 1
    window = logp[:, p - 1 : p + 2]
    predictions = {
        key: values for key, values in zip(CONDITIONS, window.exp().tolist())
    }
    # For symmetric +/- shifts, ask whether the model prefers the neighbor
    # in the direction of the intervention over the opposite neighbor.
    effects = {}
    for name, start in [("earlier", 1), ("now", 3)]:
        down, up = window[start : start + 2]
        effects[name] = {
            "direction_bits": float(
                (down[0] - down[2] + up[2] - up[0]) / (2 * np.log(2))
            ),
            "direction_mass": float(
                (down[0].exp() - down[2].exp() + up[2].exp() - up[0].exp()) / 2
            ),
            "truth_drop": float(window[0, 1].exp() - (up[1].exp() + down[1].exp()) / 2),
        }
    return {**trial, "predictions": predictions, "effects": effects}


def summarize(data):
    def series(when):
        return {k: v["effects"][when] for k, v in data.items()}

    result = {"songs": len(data)}
    current = series("now")
    earlier = series("earlier")
    for field in ("direction_bits", "direction_mass", "truth_drop"):
        result[field] = {
            "now": float(np.mean([d[field] for d in current.values()])),
            "earlier": float(np.mean([d[field] for d in earlier.values()])),
            "paired": bootstrap_delta(earlier, current, field),
        }
    return result


def examples(
    cache, codec, overlap, context, count, *, find=candidates, references=True
):
    with np.load(cache, allow_pickle=False) as d:
        if codec.vocab != json.loads(str(d["vocab"])):
            raise ValueError("Vocabulary mismatch")
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    excluded = {
        int(k)
        for k, v in json.loads(overlap.read_text())["8"]["records"].items()
        if v["matches"]
    }
    found = 0
    for j in np.random.default_rng(55017).permutation(len(songs)):
        if j in excluded:
            continue
        rows = next(codec.windows(songs[j], context, references=references))
        options = list(find(rows))
        if not options:
            continue
        index = np.random.default_rng(793 + j).integers(len(options))
        yield str(j), rows, options[index]
        found += 1
        if found == count:
            return
    raise ValueError(f"Only {found} eligible songs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    root = Path("data/research")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not run["references"] or not model.parts:
        parser.error("Choose a model with a part dictionary")
    trials = {}
    for j, rows, trial in examples(
        args.cache, codec, args.overlap, model.context, args.count
    ):
        trials[j] = measure(model, rows, trial)
        if len(trials) % 16 == 0:
            print(len(trials), j, flush=True)
    summary = summarize(trials)
    write(
        args.out, {"step": step, "weights": digest, "summary": summary, "songs": trials}
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
