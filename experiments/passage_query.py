"""Predict four-bar returns from a closed prefix at preselected bar lines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.line_overlap import training
from experiments.metrics import bootstrap_delta
from experiments.rollout import exclusions
from experiments.score_panel import checkpoint
from src import score_binding as sb
from src import score_codec as sc

VERSION = 1
# Zero-based indices of the first bar to be predicted.
POSITIONS = (16, 32, 48, 64)
PSEUDOCOUNT = 20


def all_choices(rows, codec):
    """Best source lag at each start, including starts inside a labelled cue."""
    bars = np.flatnonzero(rows[:, 0] == codec.bar)[: max(POSITIONS) + sb.SPAN]
    bound = max(POSITIONS) + sb.SPAN
    meter = rows[bars + 1, 0]
    index = np.cumsum(rows[:, 0] == codec.bar) - 1
    mask = (
        (rows[:, 0] == codec.note)
        & (rows[:, 2] != codec.vocab["Program_-1"])
        & (index < bound)
    )
    a, b, c = rows[mask, 1:4].T.astype(np.int64)
    radix = len(codec.vocab) + 1
    unique, key = np.unique((a * radix + b) * radix + c, return_inverse=True)
    bits = np.zeros((len(bars), len(unique)), np.float32)
    bits[index[mask], key] = 1
    n = bits.sum(1)
    common = bits @ bits.T
    overlap = common / np.maximum(1, n[:, None] + n[None, :] - common)
    same = meter[:, None] == meter[None, :]
    starts = len(bars) - sb.SPAN + 1
    choices = np.zeros(len(bars), int)
    if starts <= sb.MIN_LAG:
        return choices
    eligible = overlap[:starts, :starts] >= sb.MIN_OVERLAP
    values = np.zeros((starts, starts), np.float32)
    for k in range(sb.SPAN):
        sl = slice(k, k + starts)
        eligible &= same[sl, sl]
        values += overlap[sl, sl]
    values[~eligible] = 0
    values /= sb.SPAN
    for j in (*POSITIONS, *(i - sb.SPAN for i in POSITIONS)):
        if j >= starts:
            continue
        candidates = values[j, max(0, j - sc.MAX_LAG) : j - sb.SPAN + 1][::-1]
        i = int(candidates.argmax())
        lag = i + sb.SPAN
        if lag >= sb.MIN_LAG and candidates[i] >= sb.MIN_OVERLAP:
            choices[j] = lag
    return choices


def closed_prefix(raw, query):
    """No cue whose four bars extend beyond the supplied music is observable."""
    length = int(raw[1, sc.A])
    bars = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[: query + 1]
    if not sb.MIN_LAG <= query <= length - sb.SPAN or len(bars) != query + 1:
        raise ValueError("Missing complete source or destination")
    state = sb.Passage()
    prefix = raw[: bars[query]].copy()
    for j, i in enumerate(bars[:query]):
        meter = int(prefix[i, sc.A])
        options = state.options(length, meter)
        if j + sb.SPAN > query:
            prefix[i, sc.B] = options[0]
        choice = int(prefix[i, sc.B])
        if choice not in options:
            raise ValueError("Invalid closed plan")
        state.start_bar(meter, choice)
    current = int(raw[bars[query], sc.A])
    lags = np.array(state.options(length, current)) - sc.NEW
    if lags[0] != 0:
        raise ValueError("A previous cue leaked into this question")
    return prefix, current, lags


def questions(raw, rows, codec):
    if raw[-1, sc.KIND] != sc.EOS or raw[0, sc.KIND] != sc.BOS:
        return
    bars = raw[raw[:, sc.KIND] == sc.BAR]
    choices = all_choices(rows, codec)
    for j in POSITIONS:
        if j + sb.SPAN > len(bars):
            continue
        for i in (j - sb.SPAN, j):
            label = bars[i, sc.B]
            if label and label != sc.NEW + choices[i]:
                raise ValueError("Reconstructed cue disagrees with training")
        yield j, int(choices[j - sb.SPAN]), int(choices[j])


def prior(codec, songs):
    total = 0
    counts = defaultdict(lambda: np.zeros(sc.MAX_LAG + 1, int))
    for i, song in enumerate(songs, 1):
        raw, rows = next(codec.sections(song, 8192))
        for j, previous, current in questions(raw, rows, codec):
            counts[str(j)][current] += 1
            counts[f"{j}.{previous}"][current] += 1
            total += 1
        if i % 2000 == 0:
            print(i, total, flush=True)
    return {key: counts[key].tolist() for key in sorted(counts)}


def priors(counts, j, previous, legal):
    """Back off a rare previous lag to the training frequency at this bar."""
    pooled = np.asarray(counts[str(j)], float)[legal] + 0.5
    pooled /= pooled.sum()
    conditional = counts.get(f"{j}.{previous}")
    if conditional is None:
        return pooled, pooled
    smoothed = np.asarray(conditional, float)[legal] + PSEUDOCOUNT * pooled
    return pooled, smoothed / smoothed.sum()


@torch.inference_mode()
def predict(model, prefix, meter, legal):
    h = model.hidden(torch.tensor(prefix[None], dtype=torch.long))[0, -1]
    x, _ = model.attribute_step(model.project(h), 0, torch.tensor(sc.BAR))
    _, logits = model.attribute_step(x, 1, model.a_start[sc.BAR] + meter)
    return logits[legal].double().softmax(-1).cpu().numpy()


def scores(prob, legal, actual):
    if prob.shape != legal.shape or not np.isclose(prob.sum(), 1) or legal[0]:
        raise ValueError("Incompatible predictions")
    pos = np.flatnonzero(legal == actual)
    if len(pos) != 1:
        raise ValueError("Illegal recorded choice")
    mass = float(prob[1:].sum())
    return {
        "predicted": mass,
        "observed": int(actual > 0),
        "brier": (mass - int(actual > 0)) ** 2,
        "bits": -float(np.log2(max(1e-30, prob[pos[0]]))),
        "lag_top": int(legal[1 + prob[1:].argmax()] == actual) if actual else None,
        "lag_given_return": float(prob[pos[0]] / mass) if actual else None,
        "lag_probability": float(prob[pos[0]]) if actual else None,
    }


def summary(items):
    groups = {}
    for method in ("bar", "history", "model"):
        rows = {}
        for song, cases in items.items():
            records = [case[method] for case in cases]
            rows[song] = {}
            for name in records[0]:
                values = [r[name] for r in records if r[name] is not None]
                rows[song][name] = float(np.mean(values)) if values else None
        groups[method] = rows
    result = {}
    for method, rows in groups.items():
        result[method] = {
            f: float(np.mean([r[f] for r in rows.values() if r[f] is not None]))
            for f in next(iter(rows.values()))
        }
    result["model_minus_history"] = {
        key: bootstrap_delta(groups["history"], groups["model"], key)
        for key in ("bits", "brier", "lag_top", "lag_given_return")
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    p.add_argument("--prior", action="store_true")
    p.add_argument("--cache", type=Path, default=root / "compound.npz")
    p.add_argument("--screen", type=Path, default=root / "augmentation-overlap.json")
    p.add_argument("--weights", type=Path, default=root / "passage/best.pt")
    p.add_argument("--reference", type=Path, default=root / "passage-prior.json")
    p.add_argument("--out", type=Path, default=root / "passage/questions.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    with np.load(args.cache, allow_pickle=False) as d:
        fixed = {
            "version": VERSION,
            "positions": list(POSITIONS),
            "pseudocount": PSEUDOCOUNT,
            "passage": sb.PASSAGE_VERSION,
            "source": str(d["source_sha256"]),
        }
        codec = sb.PassageCodec(json.loads(str(d["vocab"])))
        if args.prior:
            counts = prior(codec, training(args.cache, d["train_lengths"]))
            write(args.reference, {"config": fixed, "counts": counts})
            return
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    saved = read(args.reference)
    weights = sha(args.weights)
    model, used, _, step = checkpoint(args.weights)
    if (
        not model.passage
        or used.vocab != codec.vocab
        or saved["config"] != fixed
        or weights != sha(args.weights)
    ):
        p.error("Use a stable passage checkpoint and the matched training prior")
    excluded = exclusions(args.cache, None, None, args.screen)
    results = {}
    for sid, song in enumerate(songs):
        if str(sid) in excluded:
            continue
        raw, rows = next(codec.sections(song, model.context))
        for j, previous, actual in questions(raw, rows, codec):
            prefix, meter, legal = closed_prefix(raw, j)
            bar, previous_prior = priors(saved["counts"], j, previous, legal)
            probs = predict(model, prefix, meter, legal)
            record = {
                "start_bar": j + 1,
                "lag": actual,
                "previous": previous,
                "bar": scores(bar, legal, actual),
                "history": scores(previous_prior, legal, actual),
                "model": scores(probs, legal, actual),
            }
            results.setdefault(str(sid), []).append(record)
        if sid % 32 == 0:
            print(sid, len(results), flush=True)
    stats = summary(results)
    write(
        args.out,
        {
            "config": fixed,
            "screen": sha(args.screen),
            "prior": sha(args.reference),
            "weights": weights,
            "step": step,
            "songs": results,
            "summary": stats,
        },
    )
    print(len(results), stats)


if __name__ == "__main__":
    main()
