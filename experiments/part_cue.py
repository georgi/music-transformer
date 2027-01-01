"""When one instrument returns, does it tell another instrument where to look?

Use consecutive pitched TRACK headers. The first is a distant replay. Both
instruments can legally play either of two distinct earlier bars by their
canonical distances. We intervene on the first and give the second program,
never the second replay decision. Indices of rows are zero-based.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src.score_sampling import latest_lags

VERSION = 1


def candidates(raw, stop=64):
    past = {}
    last_far = -100
    meter = None
    first = False
    rows = raw.tolist()
    for i, row in enumerate(rows[:-1]):
        k, pg, ref = row[:3]
        if k == sc.BAR:
            meter = row[sc.A]
            first = True
        if k != sc.TRACK or pg == sc.DRUM:
            continue
        bar = row[sc.MEASURE]
        if bar > stop:
            return
        lag = ref - sc.NEW
        follower = rows[i + 1]
        other = follower[sc.A]
        if lag >= 8 and follower[sc.KIND] == sc.TRACK and other > pg:
            a = latest_lags(past, bar, pg, meter)
            b = latest_lags(past, bar, other, meter)
            if a[lag] != lag:
                raise ValueError("Noncanonical cue in recorded music")
            common = [j for j in range(8, len(a)) if a[j] == b[j] == j and j != lag]
            if b[lag] == lag and common:
                alt = min(common, key=lambda j: ((j - lag) % 4 != 0, abs(j - lag), j))
                yield {
                    "source": i,
                    "bar": bar,
                    "leader": pg,
                    "follower": other,
                    "lag": lag,
                    "alternative": alt,
                    "root": past[bar - alt, pg, meter],
                    "legal": [j for j, k0 in enumerate(b) if j == k0],
                    "first": first,
                    "gap": bar - last_far > 4,
                }
        past[bar, pg, meter] = row[sc.LINK] or i
        first = False
        if lag >= 8:
            last_far = bar


def songs(cache, overlap, codec, context):
    with np.load(cache, allow_pickle=False) as d:
        if codec.vocab != json.loads(str(d["vocab"])):
            raise ValueError("Different vocabulary in validation data")
        pieces = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    excluded = {
        int(k) for k, v in read(overlap)["8"]["records"].items() if v["matches"]
    }
    for i in np.random.default_rng(413175).permutation(len(pieces)):
        if i not in excluded:
            yield str(i), next(codec.windows(pieces[i], context))


def examples(cache, overlap, codec, context, count):
    if count <= 0 or count % 4:
        raise ValueError("Use a positive multiple of four songs")
    used = [0, 0]
    for sid, raw in songs(cache, overlap, codec, context):
        trial = next((x for x in candidates(raw) if x["gap"] and x["first"]), None)
        if trial is None:
            continue
        nearer = int(trial["alternative"] < trial["lag"])
        if used[nearer] < count // 2:
            trial["held"] = used[nearer] >= count // 4
            used[nearer] += 1
            yield sid, raw, trial
        if sum(used) == count:
            return
    raise ValueError("Not enough matched cues for both directions")


def histories(raw, trial, arranger=False):
    """No follower outcome is available in any returned history."""
    from src.score_arranger import headers

    prefix = raw[: trial["source"] + 1]
    four = np.stack([prefix] * 4)
    root = trial["root"]
    if (
        prefix[root, sc.KIND] != sc.TRACK
        or prefix[root, sc.A] != trial["leader"]
        or prefix[root, sc.B] != sc.NEW
    ):
        raise ValueError("Invalid replacement root")
    notes = (prefix[:, sc.KIND] == sc.NOTE) & (prefix[:, sc.LINK] == root)
    if not notes.any():
        raise ValueError("Empty source part")
    four[[1, 2], -1, sc.B] = sc.NEW + trial["alternative"]
    four[[1, 3], -1, sc.LINK] = root
    four[[1, 3], -1, sc.COUNT] = int(notes.sum())
    if arranger:
        four = np.stack([headers(x) for x in four])
    return four


def names(layers):
    return [
        f"{block}_{layer + 1}"
        for layer in range(layers)
        for block in ("attention", "mlp")
    ]


@torch.inference_mode()
def interventions(model, rows):
    """Exchange activations at the last token. The entire past is shared."""
    from experiments.countdown import hidden_pair
    from experiments.pitch_trace import final_attention

    if model.training or model.rotary != "token" or rows.shape[0] != 4:
        raise ValueError("Use four evaluated histories with token positions")
    if not torch.equal(rows[:, :-1], rows[:1, :-1].expand_as(rows[:, :-1])):
        raise ValueError("Only the last header may change")
    result, pos, states = hidden_pair(model, rows[:2])
    bb = model.backbone
    patches = names(len(bb.layers))
    n = len(patches)
    x = model.contextualize(rows[2:])[:, -1]
    inputs = torch.cat((states[0], x))
    h = torch.cat([inputs, inputs[1].expand(n, -1), inputs[0].expand(n, -1)])
    maximum = 0.0
    for i, layer in enumerate(bb.layers):
        maximum = max(maximum, float((h[:2] - states[i]).abs().max()))
        h = torch.cat((states[i], h[2:]))
        heads = final_attention(layer, h, result.past_key_values.layers[i], pos)[0]
        attention = layer.self_attn.o_proj(heads.flatten(1))
        j = 4 + 2 * i
        attention[j] = attention[0]
        attention[j + n] = attention[1]
        r = h + attention
        mlp = layer.mlp(layer.post_attention_layernorm(r))
        mlp[j + 1] = mlp[0]
        mlp[j + 1 + n] = mlp[1]
        h = r + mlp
    # Keep every computed update in the edited path. Add the difference
    # at the input, without letting attention or the MLP react to the edit.
    bypass = h[1] + (inputs[0] - inputs[1])
    output = bb.norm(torch.cat([h, bypass[None]]))
    maximum = max(
        maximum, float((output[:2] - result.last_hidden_state[:, -1]).abs().max())
    )
    if maximum > 2e-4:
        raise ValueError(f"Cue replay error {maximum}")
    keys = (
        ["original", "redirect", "lag_only", "content_only"]
        + ["restore_" + k for k in patches]
        + ["insert_" + k for k in patches]
        + ["bypass"]
    )
    return keys, output, maximum


@torch.inference_mode()
def readout(model, states, trial, *, temperature=1.0):
    k = torch.full((len(states),), sc.TRACK, device=states.device)
    s, _ = model.attribute_step(model.project(states), 0, k)
    _, b = model.attribute_step(s, 1, torch.full_like(k, model.pg + trial["follower"]))
    return (b[:, trial["legal"]].float() / temperature).softmax(-1)


@torch.inference_mode()
def measure(model, raw, trial, arranger=False):
    four = histories(raw, trial, arranger)
    x = torch.tensor(four, dtype=torch.long, device=model.a_start.device)
    modes, states, error = interventions(model, x)
    probs = readout(model, states, trial)
    lag = trial["legal"].index(trial["lag"])
    alt = trial["legal"].index(trial["alternative"])
    observed = int(raw[trial["source"] + 1, sc.B]) - sc.NEW
    choices = {}
    for mode, row in zip(modes, probs.tolist(), strict=True):
        choices[mode] = {"lag": row[lag], "alt": row[alt], "new": row[0]}
    return {"trial": trial, "observed": observed, "error": error, "choices": choices}


def summarize(data, selected=None, *, fields=("lag", "alt", "new")):
    discovery = {k: t["choices"] for k, t in data.items() if not t["trial"]["held"]}
    held = {k: t["choices"] for k, t in data.items() if t["trial"]["held"]}
    if not discovery or len(discovery) != len(held):
        raise ValueError("Unbalanced cue split")
    changes = {
        mode.removeprefix("restore_"): float(
            np.mean([d[mode]["lag"] - d["redirect"]["lag"] for d in discovery.values()])
        )
        for mode in next(iter(discovery.values()))
        if mode.startswith("restore_")
    }
    selected = selected or max(changes, key=changes.get)

    def series(mode):
        return {k: d[mode] for k, d in held.items()}

    def delta(a, b):
        return {f: bootstrap_delta(series(a), series(b), f) for f in fields}

    restore = "restore_" + selected
    insert = "insert_" + selected
    variants = [
        "original",
        "redirect",
        "lag_only",
        "content_only",
        restore,
        insert,
        "bypass",
    ]
    return {
        "discovery": len(discovery),
        "held": len(held),
        "trials_nearer": sum(
            data[k]["trial"]["alternative"] < data[k]["trial"]["lag"] for k in held
        ),
        "observed_lag": sum(
            data[k]["observed"] == data[k]["trial"]["lag"] for k in held
        ),
        "observed_alt": sum(
            data[k]["observed"] == data[k]["trial"]["alternative"] for k in held
        ),
        "mean_lag": float(np.mean([data[k]["trial"]["lag"] for k in held])),
        "selected": selected,
        "screen": changes,
        "max_error": max(d["error"] for d in data.values()),
        "means": {
            m: {f: float(np.mean([v[f] for v in series(m).values()])) for f in fields}
            for m in variants
        },
        "effects": {
            "change": delta("original", "redirect"),
            "lag": delta("original", "lag_only"),
            "content": delta("original", "content_only"),
            "restore": delta("redirect", restore),
            "insert": delta("original", insert),
            "bypass": delta("redirect", "bypass"),
        },
    }


def compare(old, new):
    def contrast(report):
        records = {}
        for k, r in report["songs"].items():
            if r["trial"]["held"]:
                a, b = (r["choices"][m] for m in ("original", "redirect"))
                records[k] = {
                    "lost": a["lag"] - b["lag"],
                    "gained": b["alt"] - a["alt"],
                }
        return records

    def design(report):
        return {k: (r["trial"], r["observed"]) for k, r in report["songs"].items()}

    if design(new) != design(old) or old["version"] != new["version"]:
        raise ValueError("Different intervention trials")
    return {
        f: bootstrap_delta(contrast(old), contrast(new), f) for f in ("lost", "gained")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--arranger", action="store_true")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    if args.arranger:
        from experiments.arranger_panel import load_arranger

        model, codec, run, step, _ = load_arranger(args.weights)
    else:
        model, codec, run, step = checkpoint(args.weights)
    if (
        not run["references"]
        or model.vertical
        or model.pointer
        or model.outline
        or model.profile
        or sha(args.weights) != digest
    ):
        parser.error("Use a stable plain Score or arranger checkpoint")
    records = {}
    for sid, raw, trial in examples(
        args.cache, args.overlap, codec, model.context, args.count
    ):
        records[sid] = measure(model, raw, trial, args.arranger)
        if len(records) % 16 == 0:
            print(len(records), sid, flush=True)
    summary = summarize(records)
    result = {
        "version": VERSION,
        "weights": digest,
        "step": step,
        "arranger": args.arranger,
        "summary": summary,
        "songs": records,
    }
    if args.against:
        result["comparison"] = compare(read(args.against), result)
    write(args.out, result)
    print(summary["selected"], summary["means"], flush=True)


if __name__ == "__main__":
    main()
