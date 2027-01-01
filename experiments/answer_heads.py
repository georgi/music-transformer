"""Choose one more source-value head on a composed example and test on music.

The original head was chosen on same-instrument phrases. The additional
head is chosen only on the previously composed guitar and saxophone prompt.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from experiments.answer_demo import performance
from experiments.answer_entry import align
from experiments.answer_middle import replay
from experiments.colab import sha
from experiments.compare import read, write
from experiments.countdown import hidden_pair
from experiments.ensemble import predict
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src.score_augment import Augment


@torch.inference_mode()
def distributions(model, raw, s, t, delta, first, second=None):
    """Reconstruct a single query with selected old values in a new KV cache."""
    x = torch.tensor(raw[: t + 1], dtype=torch.long, device=model.a_start.device)
    if (
        not 0 <= s < t - 1
        or not t < len(x)
        or delta not in (-1, 1)
        or int(x[t, sc.KIND]) != sc.NOTE
        or int(x[s, sc.KIND]) != sc.NOTE
        or not 1 <= int(x[s, sc.B]) + delta <= sc.PITCHES
        or model.training
        or model.rotary != "token"
    ):
        raise ValueError("Invalid source or prediction")
    rows = x[:t].repeat(2, 1, 1)
    rows[1, s, sc.B] += delta
    result, _, states = hidden_pair(model, rows)
    layers = result.past_key_values.layers
    loc = {
        f"{i + 1}.{j + 1}": (i, j)
        for i, kv in enumerate(layers)
        for j in range(kv.values.size(1))
    }
    if (
        first not in loc
        or second is not None
        and (second == first or second not in loc)
    ):
        raise ValueError("Need distinct heads in the current model")

    def patch(names):
        past = DynamicCache()
        edits = [loc[h] for h in names]
        for i, kv in enumerate(layers):
            keys = kv.keys[1:, :, :-1]
            values = kv.values[1:, :, :-1]
            heads = [j for layer, j in edits if i == layer]
            if heads:
                values = values.clone()
                values[0, heads, s] = kv.values[0, heads, s]
            past.update(keys, values, i)
        out = model.backbone(
            inputs_embeds=states[0][1:, None], past_key_values=past, use_cache=True
        )
        return out.last_hidden_state[0, 0].clone()

    original, changed = result.last_hidden_state[:, -1]
    edited = patch([])
    torch.testing.assert_close(edited, changed, atol=2e-4, rtol=2e-4)
    error = float((edited - changed).abs().max())
    names = list(loc) if second is None else [first, second]
    hidden = [original, edited, *[patch([key]) for key in names]]
    if second is not None:
        hidden.append(patch(names))
    probability = predict(model, torch.stack(hidden), x[t])
    return x, rows, layers, states[0], probability, names, error


@torch.inference_mode()
def measure(model, raw, s, t, delta, first, second=None):
    x, _, _, _, probability, names, error = distributions(
        model, raw, s, t, delta, first, second
    )
    old = probability[:, int(x[s, sc.B]) - 1].tolist()
    scores = {
        "intact": old[0],
        "edited": old[1],
        "head": dict(zip(names, old[2 : 2 + len(names)], strict=True)),
        "max_error": error,
    }
    if second is not None:
        scores.update(
            {
                "first": old[2] - old[1],
                "second": old[3] - old[1],
                "pair": old[4] - old[1],
                "added": old[4] - old[2],
                "first_added": old[4] - old[3],
            }
        )
    return scores


def select(root):
    path = root / "answer-sounds/trace.json"
    output = root / "answer-head-selection.json"
    if output.exists():
        raise FileExistsError("Head selection already exists")
    demo = read(path)
    model, codec, _, _ = checkpoint(root / "best.pt")
    if demo["weights"] != sha(root / "best.pt"):
        raise ValueError("Different demonstration model")
    ((base, section),) = codec.sections(performance(codec))
    raw, _ = Augment(codec, ["answers"]).variant(base, section, 8192, 37)
    first = demo["head"]
    a = measure(model, raw, 40, 243, -1, first)
    np.testing.assert_allclose(
        [a["intact"], a["edited"], a["head"][first]],
        [demo["p_old"][k] for k in (15, 0, 1)],
        atol=2e-4,
        rtol=2e-4,
    )
    second = max((key for key in a["head"] if key != first), key=a["head"].get)
    write(
        output,
        {
            "demo": sha(path),
            "weights": demo["weights"],
            "first": first,
            "second": second,
            "scores": a,
        },
    )
    print(first, second, sorted(a["head"].items(), key=lambda x: -x[1])[:5])


def analyze(model, raw, item, trial, head, *, selection):
    pairs = align(raw, item)
    if (
        pairs is None
        or selection["first"] != head
        or trial["digest"] != item["digest"]
        or pairs != [(r["source"], r["query"]) for r in trial["path"]]
    ):
        raise ValueError("Different head, query or source")
    t = trial["path"][-1]
    a = measure(model, raw, *pairs[-1], trial["delta"], head, selection["second"])
    np.testing.assert_allclose(
        [a["intact"], a["edited"], a["first"]],
        [t["original"], t["edited"], t["gain"]],
        atol=2e-4,
        rtol=2e-4,
    )
    return a


def evaluate(root):
    path = root / "answer-head-selection.json"
    frozen = read(path)
    if frozen["demo"] != sha(root / "answer-sounds/trace.json") or frozen[
        "weights"
    ] != sha(root / "best.pt"):
        raise ValueError("The selection is from another experiment")
    first, second = frozen["first"], frozen["second"]
    scores = frozen["scores"]["head"]
    if second != max((k for k in scores if k != first), key=scores.get):
        raise ValueError("Changed head selection")
    parent, prior, trials = replay(root, partial(analyze, selection=frozen))
    fields = ("first", "second", "pair", "added", "first_added")
    zero = {k: dict.fromkeys(fields, 0) for k in trials}
    summary = {k: bootstrap_delta(zero, trials, k) for k in fields}
    result = {
        "version": 1,
        "weights": prior["weights"],
        "selection": sha(path),
        "prior": sha(parent),
        "first": first,
        "second": second,
        "max_error": max(x["max_error"] for x in trials.values()),
        "trials": trials,
        "summary": summary,
    }
    if result["max_error"] > 2e-4:
        raise ValueError("Last step did not replay")
    write(root / "answer-heads.json", result)
    for k in fields:
        print(k, summary[k], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--select", action="store_true", help="Freeze using the authored phrase only"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    (select if args.select else evaluate)(args.root)
