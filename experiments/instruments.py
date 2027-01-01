"""Audit where instruments enter. Measure probability mass before program sampling.

The program head is conditioned on a realized note position. Novelty is defined
solely by earlier notes. Temperature sweeps here keep the observed prefix fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.inspect_compound import load_validation, nucleus
from src.event_data import normalize

POLICIES = [(1.0, 1.0), (0.95, 1.0), (0.8, 1.0), (0.7, 1.0), (0.95, 0.97)]


@torch.inference_mode()
def instrument_probe(model, x, cached=None):
    target = x[1:]
    notes = target[:, 0] == model.note
    target = target[notes]
    if not len(target):
        return {}
    if cached is None:
        emb = model._embed(x[None, :-1])
        if model.form:
            emb = model.form(emb, x[None, :-1, 0])
        hidden = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
    else:
        hidden = cached
    h = hidden[notes]
    state = model.updates[0](model.project(h), model.attribute(target[:, 1]))
    logits = model.heads[1](state)
    idx = model.labels[2, target[:, 2]]
    onehot = torch.zeros_like(logits).scatter_(1, idx[:, None], 1)
    first = (onehot.cumsum(0) - onehot) == 0
    novel = first.gather(1, idx[:, None])[:, 0]
    bars = (x[1:, 0] == model.bar).cumsum(0)[notes]
    result = {}
    regimes = {
        "intro": bars <= 8,
        "late": bars > 8,
        "established": (bars > 8) & ((~first).sum(-1) >= 5),
    }
    for label, valid in regimes.items():
        n = int(valid.sum())
        if not n:
            continue
        row = {"notes": n, "entries": int(novel[valid].sum())}
        for temp, p in POLICIES:
            pr = nucleus(logits[valid], top_p=p, temperature=temp)
            new = (pr * first[valid]).sum(-1)
            key = f"{temp},{p}"
            row[key] = {
                "expected": float(new.sum()),
                "tail": float(new[new < 0.05].sum()),
                "nll": float(
                    -pr.gather(1, idx[valid, None]).clamp_min(1e-30).log2().sum()
                ),
            }
        result[label] = row
    return result


def pooled(data, regime):
    records = [r[regime] for r in data.values() if regime in r]
    if not records:
        return None
    notes = sum(r["notes"] for r in records)
    metrics = {
        "songs": len(records),
        "notes": notes,
        "entries_per_1000": 1000 * sum(r["entries"] for r in records) / notes,
    }
    for t, p in POLICIES:
        key = f"{t},{p}"
        metrics[key] = {
            field: sum(r[key][field] for r in records)
            / notes
            * (1 if field == "nll" else 1000)
            for field in ("expected", "tail", "nll")
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--view", default="original", choices=["original", "unique", "ordered"]
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model, vocab = checkpoint(args.weights)
    output = {"generated": {}, "validation": {}}
    for path in sorted(args.panel.glob("sample-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            x = torch.tensor(data["rows"][: args.limit], dtype=torch.long)
        output["generated"][path.stem] = instrument_probe(model, x)
    for name, x in load_validation(args.cache, vocab, args.count, args.limit):
        x = torch.tensor(normalize(x.numpy(), vocab, args.view), dtype=torch.long)
        output["validation"][name] = instrument_probe(model, x)
    summary = {}
    for group, records in output.items():
        summary[group] = {}
        for regime in ("intro", "late", "established"):
            row = pooled(records, regime)
            summary[group][regime] = row
            if row:
                print(
                    group,
                    regime,
                    row["notes"],
                    round(row["entries_per_1000"], 2),
                    [
                        (
                            k,
                            round(row[k]["expected"], 2),
                            round(row[k]["tail"], 2),
                            round(row[k]["nll"], 3),
                        )
                        for k in row
                        if "," in k
                    ],
                    flush=True,
                )
    args.out.write_text(
        json.dumps({"summary": summary, "raw": output}, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
