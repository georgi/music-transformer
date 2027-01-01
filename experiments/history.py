"""Measure the predictive contribution of earlier musical context on fixed targets.

The target is always bars 65-68 in the same validation song. Prefixes all end
on bar 64. Cropped prefixes begin with the training continuation token.
Shuffling older bars preserves token count, the last 16 bars, and bar phase.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.metrics import bootstrap_delta
from src.compound_codec import model_rows
from src.event_data import VIEWS, normalize

FIELDS = ["event", "position", "program", "pitch", "velocity", "duration"]


def prefixes(song, vocab, seed):
    starts = np.nonzero(song[:, 0] == vocab["Bar_None"])[0]
    if len(starts) < 69 or starts[0] != 0:
        return
    target = song[starts[64] : starts[68]]
    if np.count_nonzero(target[:, 0] == vocab["MASK_None"]) < 24:
        return
    for keep in (64, 32, 16, 8, 2):
        marker = vocab["BOS_None"] if keep == 64 else len(vocab)
        prefix = song[starts[64 - keep] : starts[64]]
        rows = np.vstack(([marker] + [vocab["PAD_None"]] * 5, prefix, target))
        yield str(keep), rows, len(target)
        if keep == 64:
            yield "no_memory", rows, len(target)
            old = np.split(song[: starts[48]], starts[1:48])
            order = np.random.default_rng(seed).permutation(48)
            altered = rows.copy()
            altered[1 : 1 + starts[48]] = np.concatenate([old[i] for i in order])
            yield "permuted", altered, len(target)


@torch.inference_mode()
def score(model, rows, n_target, *, memory=True):
    """Teacher-forced, unmasked bits per note. The target starts at a bar boundary."""
    device = model.labels.device
    x = torch.as_tensor(rows, device=device, dtype=torch.long)[None]
    inputs, target = x[:, :-1], x[:, -n_target:]
    emb = model._embed(inputs)
    if memory and model.form:
        emb = model.form(emb, inputs[..., 0])
    hidden = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state[
        :, -n_target:
    ]
    logits = (model.event_head(hidden), *model._note_logits(hidden, target))
    count = int((target[..., 0] == model.note).sum())
    losses = {
        field: float(
            F.cross_entropy(y[0], model.labels[i, target[0, :, i]], reduction="sum")
        )
        / count
        / math.log(2)
        for i, (field, y) in enumerate(zip(FIELDS, logits))
    }
    return {"notes": count, "total": sum(losses.values()), **losses}


def cases(cache, vocab, limit, context, view):
    with np.load(cache, allow_pickle=False) as data:
        if json.loads(str(data["vocab"])) != vocab:
            raise ValueError("Cache and model vocabularies differ")
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    selected = 0
    for idx in np.random.default_rng(413387).permutation(len(songs)):
        song = songs[idx]
        raw = song[model_rows(song, vocab)]
        starts = np.flatnonzero(raw[:, 0] == vocab["Bar_None"])
        if len(starts) < 69 or starts[68] + 1 > context:
            continue
        # The eligibility check uses the unmodified events for all models.
        clean = normalize(raw, vocab, "unique")
        clean_bars = (clean[:, 0] == vocab["Bar_None"]).cumsum()
        inside = (clean_bars >= 65) & (clean_bars <= 68)
        if np.count_nonzero(inside & (clean[:, 0] == vocab["MASK_None"])) < 24:
            continue
        seq = normalize(raw, vocab, view)
        yield int(idx), prefixes(seq, vocab, 8080 + int(idx))
        selected += 1
        if selected == limit:
            break


def summarize(results):
    baseline = {k: v["64"] for k, v in results.items()}
    stats = {}
    for mode in next(iter(results.values())):
        records = {k: v[mode] for k, v in results.items()}
        stats[mode] = {
            "mean": float(np.mean([r["total"] for r in records.values()])),
            **{
                key: bootstrap_delta(baseline, records, key)
                for key in ["total", *FIELDS]
            },
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", choices=VIEWS, default="original")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    info = {"sha256": sha(args.weights), "view": args.view, "count": args.count}
    previous = json.loads(args.out.read_text()) if args.out.exists() else {}
    if previous.get("info", info) != info:
        raise ValueError("Existing probe uses a different configuration")
    results = previous.get("results", {})
    for idx, trials in cases(args.cache, vocab, args.count, model.context, args.view):
        if str(idx) in results:
            continue
        res = {
            key: score(model, rows, n, memory=key != "no_memory")
            for key, rows, n in trials
        }
        results[str(idx)] = res
        print(
            len(results),
            idx,
            {k: round(v["total"], 2) for k, v in res.items()},
            flush=True,
        )
        args.out.write_text(json.dumps({"info": info, "results": results}))
    stats = summarize(results)
    for k, r in stats.items():
        print(
            f"{k:12s} {r['mean']:.3f} bpn, difference {r['total']['mean_change']:+.3f} [{r['total']['low']:+.3f}, {r['total']['high']:+.3f}]"
        )
    args.out.write_text(
        json.dumps({"info": info, "results": results, "stats": stats}, indent=2)
    )


if __name__ == "__main__":
    main()
