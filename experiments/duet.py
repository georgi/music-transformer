"""Listen to a pitch intervention in a generated score.

Replay the actual sampler to recover its random state before each selected
response. Change one earlier instrument by a semitone. Draw the response
pitch with the same noise, with and without a single head restored at the
final query. Each trial is independent. Export only through this bar, with
all later decisions within the bar held fixed. This is a local controlled
edit, not an unconstrained continuation or an estimate of musical quality.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.branch_cache import SharedPrefix
from experiments.colab import sha
from experiments.compare import write
from experiments.ensemble import candidates, predict
from experiments.panel import register, save_sample
from experiments.score_panel import checkpoint, compound_rows, verify
from src import score_codec as sc
from src import score_vertical as sv
from src.music_corpus import tokenizer
from src.score_sampling import Policy, ScoreSampler

MODES = ("original", "shifted", "restored")
INTERVAL_MODES = (*MODES, "interval", "both")


def eligible(raw):
    for trial in candidates(raw):
        q = trial["query"]
        if (
            q + 1 == len(raw)
            or raw[q + 1, sc.KIND] != sc.NOTE
            or raw[q + 1, sc.A] != raw[q, sc.A]
        ):
            yield trial


def replay(model, codec, seed, policy, raw, queries, *, event=sc.NOTE):
    """Require exact row and RNG replay through every selected query."""
    sampler = ScoreSampler(model, codec, seed, policy, trace=True)
    draw = sampler.draw
    draws = {}

    def record(scores, allowed, *, kind=None, field=0, **kwargs):
        q = len(sampler.state.rows)
        capture = kind == event and field == sc.B and q in queries
        if capture:
            if event == sc.NOTE and list(allowed) != list(range(1, sc.PITCHES + 1)):
                raise ValueError("Expected the first pitched note of a part")
            rng = sampler.rng.get_state().clone()
        result = draw(scores, allowed, kind=kind, field=field, **kwargs)
        if capture:
            draws[q] = rng, sampler.trace[-1][4]
        return result

    sampler.draw = record
    if queries:
        regenerated = sampler.generate(max(queries) + 1)
        if not np.array_equal(
            regenerated, raw[: len(regenerated)]
        ) or draws.keys() != set(queries):
            raise ValueError("Cannot reproduce original generation")
    return draws


@torch.inference_mode()
def intervention(
    model, rows, y, layer, head, temperature, *, prefix=None, compare_interval=False
):
    """Overwrite the chosen attention output only at the last query of row 2."""
    if (
        model.training
        or rows.shape[0] != 2
        or not torch.equal(rows[0, -1], rows[1, -1])
    ):
        raise ValueError("Expected original and edited prefixes sharing their last row")
    if not 1 <= layer <= len(model.backbone.layers):
        raise ValueError("Unknown layer")
    attn = model.backbone.layers[layer - 1].self_attn
    size = attn.head_dim
    if not 1 <= head <= attn.o_proj.in_features // size:
        raise ValueError("Unknown head")
    target = slice((head - 1) * size, head * size)
    seen = []

    def patch(module, args):
        (activations,) = args
        changed = activations.clone()
        seen.append((changed[0, -1, target] - changed[1, -1, target]).norm().item())
        changed[2, -1, target] = changed[0, -1, target]
        return (changed,)

    inputs = torch.cat([rows, rows[1:]])
    handle = attn.o_proj.register_forward_pre_hook(patch)
    try:
        if prefix is None:
            h = model.hidden(inputs)[:, -1]
        else:
            first = torch.where((rows[0] != rows[1]).any(-1))[0]
            if not len(first):
                raise ValueError("Missing intervention on the earlier note")
            h = prefix.replay(model.contextualize(inputs), inputs, int(first[0]))
    finally:
        handle.remove()
    if len(seen) != 1:
        raise ValueError("Unexpected number of attention calls")
    masks = sv.query_context(inputs, y) if model.vertical else None
    if compare_interval:
        if masks is None:
            raise ValueError("An interval comparison requires a vertical checkpoint")
        # Two further interventions restore the clean pitch-class masks on
        # the edited state, with and without the selected head restored.
        h = h[[0, 1, 2, 1, 2]]
        masks = masks[[0, 1, 2, 0, 0]]
    return predict(
        model, h, y, masks=masks, temperature=temperature, prefix=rows[0]
    ), seen[0]


def matched_draw(probs, state):
    rng = torch.Generator()
    return [
        int(torch.multinomial(p, 1, generator=rng.set_state(state))) + 1 for p in probs
    ]


def measure(
    model,
    raw,
    trial,
    delta,
    draw,
    layer,
    head,
    temp,
    *,
    cache=None,
    compare_interval=False,
):
    if delta not in (-1, 1):
        raise ValueError("Expected a semitone shift")
    q = trial["query"]
    prefix = torch.tensor(raw[:q], dtype=torch.long).repeat(2, 1, 1)
    prefix[1, trial["source"], sc.B] += delta
    y = torch.tensor(raw[q], dtype=torch.long)
    p, activation_change = intervention(
        model,
        prefix,
        y,
        layer,
        head,
        temp,
        prefix=cache,
        compare_interval=compare_interval,
    )
    rng, observed = draw
    notes = matched_draw(p, rng)
    error = abs(float(p[0, notes[0] - 1]) - observed)
    if notes[0] != int(y[sc.B]) or not error < 0.0002:
        raise ValueError(
            "Pitch draw or recorded probability disagrees with the sampler"
        )
    return {
        **trial,
        "delta": delta,
        "head_change_l2": activation_change,
        "replay_error": error,
        "sampled_pitch": notes,
        "p_original": p[:, notes[0] - 1].tolist(),
        "p_shifted": p[:, notes[1] - 1].tolist(),
        "variation": ((p - p[:1]).abs().sum(1) / 2).tolist(),
        "source_ticks": int(raw[trial["source"], sc.DURATION]),
        "response_ticks": int(y[sc.DURATION]),
    }


def clips(raw, trial):
    """Prevent any later reuse of the edited notes by ending at the bar line."""
    q = trial["query"]
    end = next((i for i in range(q, len(raw)) if raw[i, sc.KIND] == sc.BAR), len(raw))
    for ix, pitch in enumerate(trial["sampled_pitch"]):
        take = raw[:end].copy()
        if ix:
            take[trial["source"], sc.B] += trial["delta"]
        take[q, sc.B] = pitch
        yield take


def isolate_pair(rows, codec, trial):
    pair = [codec.programs[trial[k]] for k in ("source_program", "target_program")]
    return rows[(rows[:, 0] != codec.note) | np.isin(rows[:, 2], pair)]


def export(path, seed, raw, codec, trial, references, *, isolate=False):
    tok = tokenizer()
    if codec.vocab != tok.vocab:
        raise ValueError("Incompatible tokenizer")
    path.mkdir(parents=True, exist_ok=True)
    modes = (
        INTERVAL_MODES if len(trial["sampled_pitch"]) == len(INTERVAL_MODES) else MODES
    )
    for mode, take in zip(modes, clips(raw, trial), strict=True):
        verify(take, codec, references)
        rows = compound_rows(take, codec)
        if isolate:
            rows = isolate_pair(rows, codec, trial)
        save_sample(
            path / mode,
            rows,
            tok,
            seed,
            info={"intervention": mode, "trial": trial, "isolated": isolate},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True, help="sample-N.score.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--head", type=int, required=True)
    parser.add_argument(
        "--compare-interval",
        action="store_true",
        help="Also restore the pitch-class input alone and together with the head",
    )
    parser.add_argument("--queries", type=int, nargs="+")
    parser.add_argument("--export", type=int, nargs="+", default=[])
    parser.add_argument(
        "--isolate", action="store_true", help="Export just the two instruments"
    )
    parser.add_argument(
        "--shifts", type=int, nargs="+", default=[-1, 1], choices=[-1, 1]
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    manifest = json.loads((args.sample.parent / "panel.json").read_text())
    seed = int(args.sample.name.split(".")[0].removeprefix("sample-"))
    digest = sha(args.weights)
    if digest != manifest["weights_sha256"] or seed not in manifest["seeds"]:
        raise ValueError("Wrong checkpoint or seed")
    model, codec, _, step = checkpoint(args.weights)
    if args.compare_interval and not model.vertical:
        parser.error("Choose a model with a vertical head")
    raw = np.load(args.sample)["score"]
    policy = Policy(**manifest["policy"])
    trials = {t["query"]: t for t in eligible(raw)}
    queries = sorted(set(args.queries) if args.queries else trials.keys())
    if (
        not queries
        or not set(queries) <= trials.keys()
        or not set(args.export) <= set(queries)
    ):
        raise ValueError("Select eligible response positions")
    draws = replay(model, codec, seed, policy, raw, queries)
    with torch.inference_mode():
        rows = torch.as_tensor(raw[: max(queries)], dtype=torch.long)[None]
        cache = SharedPrefix(model, model.contextualize(rows), rows)
    results = []
    for i, q in enumerate(queries):
        for delta in args.shifts:
            result = measure(
                model,
                raw,
                trials[q],
                delta,
                draws[q],
                args.layer,
                args.head,
                policy.note_temperature or policy.temperature,
                cache=cache,
                compare_interval=args.compare_interval,
            )
            results.append(result)
            if q in args.export:
                root = args.out / f"q{q}_{delta:+d}"
                register(
                    root,
                    {
                        "seeds": [seed],
                        "weights_sha256": digest,
                        "step": step,
                        "source": sha(args.sample),
                        "query": q,
                        "delta": delta,
                        "layer": args.layer,
                        "head": args.head,
                        "intervention": "single_pitch",
                        "isolated": args.isolate,
                        "compare_interval": args.compare_interval,
                    },
                )
                export(
                    root,
                    seed,
                    raw,
                    codec,
                    result,
                    policy.references,
                    isolate=args.isolate,
                )
        if (i + 1) % 8 == 0:
            print(i + 1, "of", len(queries), flush=True)
    values = np.asarray([test["sampled_pitch"] for test in results])
    moved = values[:, 0] != values[:, 1]
    restored = values[:, 0] == values[:, 2]
    summary = {
        "trials": len(results),
        "changed": int(moved.sum()),
        "recovered": int((moved & restored).sum()),
        "new_changes": int((~moved & ~restored).sum()),
        "max_error": max(r["replay_error"] for r in results),
    }
    if args.compare_interval:
        for i, method in enumerate(INTERVAL_MODES[3:], 3):
            recovered = values[:, 0] == values[:, i]
            summary[method] = {
                "recovered": int((moved & recovered).sum()),
                "new_changes": int((~moved & ~recovered).sum()),
            }
    names = {i: k for k, i in codec.vocab.items()}
    write(
        args.out / "duet.json",
        {
            "weights": digest,
            "step": step,
            "seed": seed,
            "source": sha(args.sample),
            "layer": args.layer,
            "head": args.head,
            "modes": INTERVAL_MODES if args.compare_interval else MODES,
            "summary": summary,
            "pitches": [None]
            + [int(names[i].split("_")[1]) for i in codec.pitches[1:]],
            "results": results,
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
