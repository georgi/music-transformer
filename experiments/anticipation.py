"""Identify the source of a drum return before any instrument gives a cue.

Both pieces in a pair are at the same bar. Both can name either distance,
but their recorded choices are opposite. A fixed preference for an offset
cancels in the mean signed log odds. No model is fitted to the examples.
"""

import argparse
import hashlib
import itertools
import math
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from experiments.arranger_panel import load_arranger
from experiments.colab import sha
from experiments.compare import read, write
from experiments.part_cue import songs
from experiments.score_panel import checkpoint
from src import score_arranger as sa
from src import score_codec as sc
from src.score_sampling import latest_lags

VERSION = 1
MODES = ("full", "no_distant", "no_recent", "no_music", "no_source", "no_other")
FIELDS = ("bits", "correct", "pair_p", "source", "other", "far", "new")


def returns(raw):
    history = {}
    previous = -100
    for i, r in enumerate(raw.tolist()):
        k, pg, b = r[:3]
        t = r[sc.MEASURE]
        if k == sc.BAR:
            if t > 64:
                break
            meter = pg
            first = i + 1
        if k != sc.TRACK:
            continue
        lag = b - sc.NEW
        if i == first and pg == sc.DRUM and lag >= 8 and t - previous > 4:
            names = latest_lags(history, t, pg, meter)
            legal = tuple(j for j, k0 in enumerate(names) if k0 == j)
            if lag not in legal:
                raise ValueError("Noncanonical recorded drum reference")
            if any(j >= 8 and j != lag and (lag - j) % 4 == 0 for j in legal):
                yield t, meter, lag, legal
        if lag >= 8:
            previous = t
        history[t, pg, meter] = r[sc.LINK] or i


def match(pieces):
    by_bar = defaultdict(list)
    for sid, raw in pieces:
        for t, meter, lag, legal in returns(raw):
            by_bar[t, meter, lag % 4].append((int(sid), lag, legal))
    choices = {}
    for (bar, meter, _), items in sorted(by_bar.items()):
        for (i, a, left), (j, b, right) in itertools.combinations(sorted(items), 2):
            if i == j or a == b or b not in left or a not in right:
                continue
            choices.setdefault(
                (i, j),
                {
                    "bar": bar,
                    "meter": meter,
                    "songs": [str(i), str(j)],
                    "lags": [a, b],
                    "legal": [list(left), list(right)],
                },
            )
    # Distinct powers of two give every possible matching a different score.
    # The number of independent pairs takes precedence over this tie breaker.
    graph = nx.Graph()
    for index, key in enumerate(sorted(choices, reverse=True)):
        graph.add_edge(*key, weight=1 << index)
    selected = nx.max_weight_matching(graph, maxcardinality=True)
    pairs = [choices[p] for p in sorted(tuple(sorted(e)) for e in selected)]
    return {"eligible": len(choices), "pairs": pairs}


def masks(x, bar, lag, alt):
    """Keep earlier context except the nominated events, never the query."""
    earlier = x[:-1]
    drums = (earlier[:, sc.KIND] == sc.TRACK) & (earlier[:, sc.A] == sc.DRUM)
    music = (earlier[:, sc.KIND] == sc.BAR).cumsum(0) > 0
    age = bar - earlier[:, sc.MEASURE]
    targets = [drums & (age == k) for k in (lag, alt)]
    if any(int(mask.sum()) != 1 for mask in targets) or (age[music] < 1).any():
        raise ValueError("Unexpected drum choices or bar boundary")
    return {
        "full": torch.ones_like(music),
        "no_distant": ~(music & (age >= 8)),
        "no_recent": ~(music & (age < 8)),
        "no_music": ~music,
        "no_source": ~targets[0],
        "no_other": ~targets[1],
    }


def replay(model, embeddings, cache, keep):
    past = DynamicCache()
    ids = torch.where(keep)[0]
    for i, layer in enumerate(cache.layers):
        past.update(
            layer.keys.index_select(2, ids), layer.values.index_select(2, ids), i
        )
    return model.backbone(
        inputs_embeds=embeddings[:, -1:],
        position_ids=ids.new_tensor([[len(keep)]]),
        past_key_values=past,
        use_cache=True,
    ).last_hidden_state[0, -1]


def choices(model, states, legal, lag, alt):
    k = torch.full((len(states),), sc.TRACK, dtype=torch.long, device=states.device)
    head, _ = model.attribute_step(model.project(states), 0, k)
    _, logits = model.attribute_step(head, 1, torch.full_like(k, model.pg + sc.DRUM))
    p = logits[:, legal].double().log_softmax(-1)
    i, j = legal.index(lag), legal.index(alt)
    diff = p[:, i] - p[:, j]
    probs = p.exp()
    return torch.stack(
        (
            diff / math.log(2),
            (diff > 0).double() + 0.5 * (diff == 0).double(),
            diff.sigmoid(),
            probs[:, i],
            probs[:, j],
            probs[:, np.array(legal) >= 8].sum(-1),
            probs[:, 0],
        ),
        1,
    )


@torch.inference_mode()
def trial(model, raw, pair, side, arranger=False):
    bar = pair["bar"]
    lag, alt = pair["lags"][side], pair["lags"][1 - side]
    legal = pair["legal"][side]
    i = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[bar - 1]
    # Condition on the instrument only. No current drum header or suffix.
    rows = raw[: i + 1]
    if arranger:
        rows = sa.headers(rows)
    x = torch.as_tensor(rows, device=model.a_start.device, dtype=torch.long)
    if (
        x[-1, sc.KIND] != sc.BAR
        or x[-1, sc.A] != pair["meter"]
        or x[-1, sc.MEASURE] != bar
    ):
        raise ValueError("Unexpected final meter token")
    selected = masks(x, bar, lag, alt)
    embeds = model.contextualize(x[None])
    out = model.backbone(inputs_embeds=embeds, use_cache=True)
    full = out.last_hidden_state[0, -1]
    h = torch.stack(
        [replay(model, embeds, out.past_key_values, selected[k]) for k in MODES]
    )
    error = float((h[0] - full).abs().max())
    if not math.isfinite(error) or error > 2e-4:
        raise ValueError("The intact cache did not replay")
    h[0] = full
    values = choices(model, h, legal, lag, alt)
    return {
        "prefix": hashlib.sha256(raw[: i + 1].tobytes()).hexdigest(),
        "tokens": len(x),
        "max_error": error,
        "values": {
            k: dict(zip(FIELDS, v, strict=True))
            for k, v in zip(MODES, values.tolist(), strict=True)
        },
    }


def summarize(pairs, results):
    ids = [k for pair in pairs for k in pair["songs"]]
    if not pairs or len(set(ids)) != len(ids) or set(ids) != results.keys():
        raise ValueError("Need one independent query per matched song")
    n = len(pairs)
    w = np.random.default_rng(349016).multinomial(n, np.full(n, 1 / n), size=5000)

    def interval(x):
        lo, hi = np.quantile(w @ x / n, [0.025, 0.975])
        return {"mean": float(np.mean(x)), "low": float(lo), "high": float(hi)}

    data = {
        m: {
            f: np.array([results[k]["values"][m][f] for k in ids]).reshape(n, 2).mean(1)
            for f in FIELDS
        }
        for m in MODES
    }
    out = {m: {k: interval(v) for k, v in row.items()} for m, row in data.items()}
    for m in MODES[1:]:
        out[m]["change"] = interval(data[m]["bits"] - data["full"]["bits"])
    out["source_vs_other"] = interval(
        data["no_source"]["bits"] - data["no_other"]["bits"]
    )
    out["pairs"] = n
    out["max_error"] = max(r["max_error"] for r in results.values())
    return out


def main():
    root = Path("data/research")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--arranger", action="store_true")
    parser.add_argument("--against", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    if args.arranger:
        model, codec, run, step, _ = load_arranger(args.weights)
    else:
        model, codec, run, step = checkpoint(args.weights)
    if (
        model.rotary != "token"
        or model.profile
        or model.outline
        or model.pointer
        or model.onsets
        or model.vertical
        or not run["references"]
        or sha(args.weights) != digest
    ):
        parser.error("Use a stable plain or arranger checkpoint")
    pieces = dict(songs(args.cache, args.overlap, codec, model.context))
    design = match(pieces.items())
    if args.against:
        base = read(args.against)
        if (
            base["design"] != design
            or base["step"] != step
            or base["version"] != VERSION
        ):
            parser.error("Different trials or weights")
    print("Pairs", len(design["pairs"]), "from", design["eligible"], flush=True)
    results = {}
    for pair in design["pairs"]:
        for j, sid in enumerate(pair["songs"]):
            r = trial(model, pieces[sid], pair, j, args.arranger)
            if args.against and r["prefix"] != base["songs"][sid]["prefix"]:
                raise ValueError("Different context")
            results[sid] = r
        if len(results) % 16 == 0:
            print(len(results), flush=True)
    output = {
        "version": VERSION,
        "weights": digest,
        "step": step,
        "arranger": args.arranger,
        "design": design,
        "songs": results,
        "summary": summarize(design["pairs"], results),
    }
    if args.against:
        contrast = {}
        for k, r in results.items():
            earlier = base["songs"][k]["values"]
            contrast[k] = {
                "max_error": 0,
                "values": {
                    m: {f: v - earlier[m][f] for f, v in fields.items()}
                    for m, fields in r["values"].items()
                },
            }
        output["against"] = {
            "weights": base["weights"],
            "difference": summarize(design["pairs"], contrast),
        }
    write(args.out, output)
    print(output["summary"]["full"]["bits"])


if __name__ == "__main__":
    main()
