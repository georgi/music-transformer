"""Predict a return before the first pitched track of a bar.

The program is unknown. Marginalize it out, including every legal pitched
program in the palette. The condition is that a pitched track starts next.
Any drums already played in this bar remain in the history. No future-derived
outline or rate label is allowed. All indices inside this file are zero-based
except the bar numbers in the serialized output.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.arranger_panel import load_arranger
from experiments.colab import sha
from experiments.compare import read, write
from experiments.form import triples
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from song_structure import similarity
from src import score_arranger as sa
from src import score_codec as sc

VERSION = 1


def structure(rows):
    """Reconstruct note sets and root IDs for the first 64 bars, including copies."""
    kind = rows[:, sc.KIND]
    n = min(64, int((kind == sc.BAR).sum()))
    meters = rows[kind == sc.BAR, sc.A][:n]
    palette = rows[(kind == sc.DECLARE) & (rows[:, sc.A] > sc.DRUM), sc.A]
    index = {pg: j for j, pg in enumerate(palette.tolist())}
    seq = [set() for _ in range(n)]
    roots = np.zeros((n, len(palette)), dtype=np.int32)
    attacks = {}
    for i, row in enumerate(rows.tolist()):
        t = row[sc.MEASURE] - 1
        if t >= n:
            break
        pg = row[sc.PROGRAM]
        if pg <= sc.DRUM:
            continue
        if row[sc.KIND] == sc.TRACK:
            root = row[sc.LINK] or i
            roots[t, index[pg]] = root
            if root == i:
                attacks[i] = set()
            else:
                seq[t].update(attacks[root])
        elif row[sc.KIND] == sc.NOTE:
            item = row[sc.A], pg - 2, row[sc.B]
            attacks[row[sc.LINK]].add(item)
            seq[t].add(item)
    return meters, palette, seq, roots


def matched(seq, meters):
    """Choose one section onset and one same-phase control, without model scores."""
    scores = similarity(seq)
    for a, b, t in triples(seq, scores):
        if meters[t] != meters[a] or scores[a, t] < 0.5:
            continue
        if a and scores[a - 1, t - 1] >= 0.5:
            continue
        options = []
        for u in range(a + 8, len(seq) - 3):
            if u == t or (u - t) % 4 or meters[u] != meters[t] or not seq[u]:
                continue
            if (
                scores[a, u] <= 0.35
                and np.trace(scores[a : a + 4, u : u + 4]) / 4 <= 0.35
            ):
                options.append((abs(u - t), u))
        if options:
            return a, b, t, min(options)[1]
    return None


def entrances(rows):
    """First pitched track per active bar and the history-only gap flag."""
    track = (rows[:, sc.KIND] == sc.TRACK) & (rows[:, sc.A] > sc.DRUM)
    ids = np.flatnonzero(track & (rows[:, sc.MEASURE] <= 64))
    bars = rows[ids, sc.MEASURE] - 1
    before = np.zeros(64, dtype=bool)
    before[bars[rows[ids, sc.B] >= sc.NEW + 8]] = True
    start, ix = np.unique(bars, return_index=True)
    keep = start >= 8
    return (
        start[keep],
        ids[ix[keep]],
        np.array([not before[t - 4 : t].any() for t in start[keep]], dtype=bool),
    )


def choices(bars, meters, roots, source=None):
    """Resolve the latest legal name using *only* roots strictly before the query."""
    size = len(bars), roots.shape[1], sc.MAX_LAG + 1
    legal = np.zeros(size, dtype=bool)
    named = np.zeros_like(legal)
    legal[:, :, 0] = True
    for i, t in enumerate(bars.tolist()):
        for p in range(roots.shape[1]):
            seen = set()
            for u in range(t - 1, max(-1, t - sc.MAX_LAG - 1), -1):
                r = roots[u, p]
                if r == 0 or r in seen or meters[u] != meters[t]:
                    continue
                legal[i, p, t - u] = True
                seen.add(r)
                if source is not None and source < t and roots[source, p] == r:
                    named[i, p, t - u] = True
    return legal, named


@torch.inference_mode()
def distribution(model, rows, queries, palette, legal):
    """P(program, lag | history, next is pitched), with no true program supplied."""
    if model.training or model.pointer or model.outline or model.profile:
        raise ValueError(
            "Requires an evaluation model without future labels or a pointer"
        )
    device = model.a_start.device
    x = torch.as_tensor(rows[: int(queries.max())], dtype=torch.long, device=device)
    q = torch.as_tensor(queries - 1, dtype=torch.long, device=device)
    pg = torch.as_tensor(palette, dtype=torch.long, device=device)
    mask = torch.as_tensor(legal, device=device)
    hidden = model.hidden(x[None])[0].index_select(0, q)
    state, a = model.attribute_step(
        model.project(hidden), 0, torch.full_like(q, sc.TRACK)
    )
    log_pg = a[:, pg - 1].float().log_softmax(-1)
    h = state[:, None].expand(-1, len(pg), -1)
    tokens = (pg + model.a_start[sc.TRACK])[None].expand(len(q), -1)
    _, b = model.attribute_step(h, 1, tokens)
    b = b[..., : sc.MAX_LAG + 1].float().masked_fill(~mask, -torch.inf)
    return (log_pg[..., None] + b.log_softmax(-1)).cpu().numpy()


def describe(probs, truth, bits, mask):
    if not mask.any():
        return None
    p, y = probs[mask], truth[mask]
    return {
        "n": int(mask.sum()),
        "observed": float(y.mean()),
        "predicted": float(p.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "joint_bits": float(bits[mask].mean()),
    }


def measure(model, raw, info, pair, *, arranger=False):
    meters, palette, _, roots = info
    rows = sa.headers(raw) if arranger else raw
    bars, q, gap = entrances(rows)
    legal, named = choices(bars, meters, roots, None if pair is None else pair[0])
    log_joint = distribution(model, rows, q, palette, legal)
    joint = np.exp(log_joint.astype(np.float64))
    p = joint[:, :, 8:].sum((1, 2))
    pg = np.searchsorted(palette, rows[q, sc.A])
    lag = rows[q, sc.B] - sc.NEW
    index = np.arange(len(q)), pg, lag
    bits = -log_joint[index] / np.log(2)
    if (
        not np.all(np.isfinite(bits))
        or not np.allclose(joint.sum((1, 2)), 1, atol=1e-6, rtol=0)
        or not np.array_equal(palette[pg], rows[q, sc.A])
    ):
        raise ValueError("Missing or illegal realized track")
    result = {
        "rows_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "all": describe(p, lag >= 8, bits, np.ones_like(gap)),
        "gap": describe(p, lag >= 8, bits, gap),
        "bars": (bars + 1).tolist(),
        "probabilities": np.round(p, 7).tolist(),
        "labels": (lag >= 8).tolist(),
        "after_gap": gap.tolist(),
    }
    if pair:
        a, b, t, u = pair
        i, j = np.searchsorted(bars, [t, u])
        if not (bars[i] == t and bars[j] == u and named[i].any() and named[j].any()):
            raise ValueError("Expected two active bars with a reachable source")
        route = (joint * named).sum((1, 2))
        actual = named[index]
        result["contrast"] = {
            "source": a + 1,
            "middle": b + 1,
            "return": t + 1,
            "control": u + 1,
            "p_return": float(route[i]),
            "p_control": float(route[j]),
            "y_return": bool(actual[i]),
            "y_control": bool(actual[j]),
            "difference": float(route[i] - route[j]),
            "win": bool(route[i] > route[j]),
        }
    return result


def samples(cache, codec, overlap, context, count):
    """Keep the two cohorts independent of every model's predictions."""
    with np.load(cache, allow_pickle=False) as d:
        if codec.vocab != json.loads(str(d["vocab"])):
            raise ValueError("Vocabulary mismatch")
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    exclude = {int(k) for k, v in read(overlap)["8"]["records"].items() if v["matches"]}
    ordinary = selected = 0
    for i in np.random.default_rng(90753).permutation(len(songs)):
        if i in exclude:
            continue
        raw = next(codec.windows(songs[i], context))
        if raw[1, sc.A] < 32 or not len(entrances(raw)[0]):
            continue
        info = structure(raw)
        pair = None if selected >= count else matched(info[2], info[0])
        first = ordinary < count
        if first or pair:
            yield str(i), raw, info, pair, first
            ordinary += int(first)
            selected += int(bool(pair))
        if ordinary == selected == count:
            return
    raise ValueError(f"Only {ordinary} ordinary and {selected} matched songs")


def cohort(songs, key):
    return {
        i: d[key]
        for i, d in songs.items()
        if d.get(key) and (key == "contrast" or d["ordinary"])
    }


def measures(group):
    return (
        ("p_return", "p_control", "y_return", "y_control", "difference", "win")
        if group == "contrast"
        else ("observed", "predicted", "brier", "joint_bits")
    )


def summarize(songs):
    summary = {}
    for key in ("gap", "all", "contrast"):
        data = cohort(songs, key)
        if not data:
            raise ValueError(f"No data for {key}")
        stats = {
            "songs": len(data),
            "events": sum(v.get("n", 1) for v in data.values()),
        }
        for field in measures(key):
            stats[field] = float(np.mean([d[field] for d in data.values()]))
        if key == "contrast":
            stats["interval"] = bootstrap_delta(
                {i: {"p": d["p_control"]} for i, d in data.items()},
                {i: {"p": d["p_return"]} for i, d in data.items()},
                "p",
            )
        summary[key] = stats
    return summary


def design(songs):
    """The measured decisions, group membership and outcomes must match."""
    return {
        i: (
            d["rows_sha256"],
            d["ordinary"],
            d["bars"],
            d["labels"],
            d["after_gap"],
            [
                d.get("contrast", {}).get(k)
                for k in (
                    "source",
                    "middle",
                    "return",
                    "control",
                    "y_return",
                    "y_control",
                )
            ],
        )
        for i, d in songs.items()
    }


def compare(old, new):
    if (
        old["version"] != new["version"]
        or old["device"] != new["device"]
        or design(old["songs"]) != design(new["songs"])
    ):
        raise ValueError("Incompatible entrance trials")
    out = {}
    for key in ("gap", "all", "contrast"):
        a = cohort(old["songs"], key)
        b = cohort(new["songs"], key)
        out[key] = {
            field: bootstrap_delta(a, b, field)
            for field in measures(key)
            if field not in ("observed", "y_return", "y_control")
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--arranger", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    if args.arranger:
        model, codec, run, step, _ = load_arranger(args.weights)
    else:
        model, codec, run, step = checkpoint(args.weights)
    if (
        model.profile
        or model.outline
        or model.pointer
        or not run["references"]
        or sha(args.weights) != digest
        or args.count < 1
    ):
        parser.error("Use a stable checkpoint with references and no future labels")
    model.to(args.device)
    songs = {}
    for key, raw, info, pair, first in samples(
        args.cache, codec, args.overlap, model.context, args.count
    ):
        result = measure(model, raw, info, pair, arranger=args.arranger)
        songs[key] = dict(result, ordinary=first)
        if len(songs) % 16 == 0:
            print(len(songs), key, flush=True)
    report = {
        "version": VERSION,
        "step": step,
        "device": args.device,
        "weights": digest,
        "arranger": args.arranger,
        "songs": songs,
        "summary": summarize(songs),
    }
    if args.against:
        old = read(args.against)
        report["baseline_sha256"] = old["weights"]
        report["paired"] = compare(old, report)
    write(args.out, report)
    for k, v in report["summary"].items():
        print(k, v)


if __name__ == "__main__":
    main()
