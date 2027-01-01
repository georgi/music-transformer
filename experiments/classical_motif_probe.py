"""Read out the timing and source of recurring phrases from a frozen player.

First run python -m experiments.classical_states for the selected checkpoint.
Then run python -m experiments.classical_motif_probe. No player parameters change.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.classical_motifs import panel
from experiments.classical_states import CACHE, ROOT, TARGET

SEED = 21173


def interval(x, groups):
    """Mean over measurements, with a paired work-group percentile bootstrap."""
    x = np.asarray(x, float)
    labels, idx = np.unique(groups, return_inverse=True)
    total = np.bincount(idx, weights=x)
    count = np.bincount(idx)
    picks = np.random.default_rng(SEED).integers(len(labels), size=(10000, len(labels)))
    means = total[picks].sum(1) / count[picks].sum(1)
    return [float(x.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def ranking(y, scores):
    """Tie-aware ROC AUC and non-interpolated average precision."""
    y = np.asarray(y, dtype=bool)
    pos = int(y.sum())
    neg = len(y) - pos
    if not pos or not neg:
        raise ValueError("Both classes required")
    _, inv = np.unique(scores, return_inverse=True)
    p = np.bincount(inv[y], minlength=inv.max() + 1)
    n = np.bincount(inv[~y], minlength=len(p))
    auc = (p * (np.cumsum(n) - 0.5 * n)).sum() / (pos * neg)
    tp = p[::-1].cumsum()
    ap = (p[::-1] * tp / (p + n)[::-1].cumsum()).sum() / pos
    return float(auc), float(ap)


def standardize(a, b):
    x = torch.as_tensor(a, dtype=torch.float32)
    y = torch.as_tensor(b, dtype=torch.float32)
    scale, mean = torch.std_mean(x, dim=0, correction=0)
    scale = scale.clamp_min(1e-4)
    return ((x - mean) / scale).clamp(-8, 8), ((y - mean) / scale).clamp(-8, 8)


def linear_scores(train, valid, y):
    """Regularized logistic readout with intercept, fitted only on training bars."""
    x, z = standardize(train, valid)
    y = torch.as_tensor(y, dtype=torch.float32)
    w = torch.zeros(x.shape[1], y.shape[1], requires_grad=True)
    intercept = y.mean(0).logit().requires_grad_()
    opt = torch.optim.LBFGS([w, intercept], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(x @ w + intercept, y, reduction="sum")
            / len(x)
            + 0.005 * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return (z @ w + intercept).detach().numpy()


def binary(train, valid):
    t, v = train.eligible, valid.eligible
    y = np.stack([train.onset[t], train.shifted[t]], 1)
    truth = np.stack([valid.onset[v], valid.shifted[v]], 1)
    views = [
        "metadata",
        "metadata+history",
        "metadata+history+before",
        "input",
        "middle",
        "before",
        "metadata+before",
        "after",
        "pooled",
    ]
    scores = {}
    for name in views:
        if not all(k in train.features for k in name.split("+")):
            continue

        def features(data, mask, view=name):
            return np.hstack([data.features[k][mask] for k in view.split("+")])

        scores[name] = linear_scores(features(train, t), features(valid, v), y)
    out = {}
    all_bars = np.ones(len(truth), bool)
    start = ~valid.following[v]
    for i, task, mask in (
        (0, "onset", all_bars),
        (1, "shifted", all_bars),
        (0, "no_recent_return", start),
        (1, "shifted_no_recent_return", start),
    ):
        target = truth[mask, i]
        digest_ids = valid.digest[v][mask]
        group_ids = valid.group[v][mask]
        pieces = []
        for digest in np.unique(digest_ids):
            ix = np.flatnonzero(digest_ids == digest)
            if 0 < target[ix].sum() < len(ix):
                pieces.append(ix)
        groups = [group_ids[ix[0]] for ix in pieces]
        values = {}
        methods = {}
        for name, logits in scores.items():
            z = logits[mask, i].astype(float)
            a, ap = ranking(target, z)
            auc = np.asarray([ranking(target[ix], z[ix])[0] for ix in pieces])
            values[name] = auc
            methods[name] = {
                "movement_auc": interval(auc, groups),
                "gain_over_metadata": interval(auc - values["metadata"], groups),
                "pooled_auc": a,
                "average_precision": ap,
                "bits": float(
                    np.logaddexp(0.0, np.where(target, -z, z)).mean() / np.log(2.0)
                ),
            }
        for name, value in values.items():
            methods[name]["gain_over_history"] = interval(
                value - values["metadata+history"], groups
            )
        out[task] = {
            "eligible": len(target),
            "positives": int(target.sum()),
            "movements": len(pieces),
            "groups": len(set(groups)),
            "methods": methods,
        }
    return out


def describe(p):
    return {
        "bars": len(p.digest),
        "movements": len(np.unique(p.digest)),
        "groups": len(np.unique(p.group)),
        "eligible": int(p.eligible.sum()),
        "onsets": int(p.onset.sum()),
        "shifted": int(p.shifted.sum()),
        "queries": len(p.query),
        "median_candidates": float(np.median((p.keys >= 0).sum(1))),
    }


def lag_prior(train):
    """Smoothed chance of a match at a distance among available source bars."""
    ok = train.keys >= 0
    lag = train.query[:, None] - train.keys
    seen = np.bincount(lag[ok], minlength=257)
    correct = np.bincount(lag[train.targets], minlength=257)
    # Pseudocounts correspond to 50 extra candidates at the training match rate.
    return np.log((correct + 50 * correct.sum() / seen.sum()) / (seen + 50))


def prior_scores(p, prior):
    return prior[np.where(p.keys >= 0, p.query[:, None] - p.keys, 0)]


def contrastive_loss(logits, allowed, matched):
    """A query can retrieve any valid earlier occurrence, with no future negatives."""
    den = logits.masked_fill(~allowed, -torch.inf).logsumexp(1)
    num = logits.masked_fill(~matched, -torch.inf).logsumexp(1)
    return (den - num).mean()


def projected(train, valid, view, *, epochs=8, seed=SEED, fit_scores=False):
    """A small in-piece multi-positive contrastive probe on fixed bar states."""
    q, qv = standardize(
        train.features[view][train.query], valid.features[view][valid.query]
    )
    k, kv = standardize(train.features["pooled"], valid.features["pooled"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        query = torch.nn.Linear(q.shape[1], 32, bias=False)
        key = torch.nn.Linear(k.shape[1], 32, bias=False)
    opt = torch.optim.AdamW([*query.parameters(), *key.parameters()], lr=0.001)
    rng = np.random.default_rng(seed)

    def similarities(x, z, candidates):
        a = F.normalize(query(x))
        b = F.normalize(key(z))
        return torch.bmm(b[candidates], a.unsqueeze(2)).squeeze(2) / 0.15

    # Contiguous chunks keep repeated source bars local in each minibatch.
    ids = np.arange(len(train.query))
    batches = np.array_split(ids, max(1, len(ids) // 256))
    for _ in range(epochs):
        for j in rng.permutation(len(batches)):
            indices = batches[j]
            cand = train.keys[indices]
            usable, remap = np.unique(cand, return_inverse=True)
            sims = similarities(
                q[indices], k[usable.clip(min=0)], remap.reshape(cand.shape)
            )
            loss = contrastive_loss(
                sims,
                torch.as_tensor(cand >= 0),
                torch.as_tensor(train.targets[indices]),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        scores = similarities(qv, kv, valid.keys.clip(min=0)).numpy()
        if fit_scores:
            return scores, similarities(q, k, train.keys.clip(min=0)).numpy()
        return scores


def top_credit(scores, allowed, targets):
    """Expected top-one credit under uniform tie breaking, even for flat baselines."""
    masked = np.where(allowed, scores, -np.inf)
    winners = masked == masked.max(1, keepdims=True)
    return (winners & targets).sum(1) / winners.sum(1)


def similarity(features, valid, *, shift=False):
    """Within-window similarity between a query bar and the legal keys."""
    x = features.astype("f")
    x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-8)
    q = x[valid.query]
    result = np.empty(valid.keys.shape, np.float32)
    for i in range(0, len(q), 32):
        sl = slice(i, i + 32)
        keys = x[valid.keys[sl].clip(min=0)]
        result[sl] = np.maximum.reduce(
            [
                np.einsum(
                    "nd,nkd->nk",
                    np.roll(q[sl], j, axis=-1),
                    keys,
                )
                for j in range(12 if shift else 1)
            ]
        )
    return np.round(result, decimals=6)


def retrieval(train, valid):
    allowed = valid.keys >= 0
    prior = prior_scores(valid, lag_prior(train))
    methods = {
        "uniform": np.zeros_like(prior),
        "lag": prior,
        "previous_two_chroma": valid.previous_scores,
        "chroma": similarity(valid.features["chroma"], valid),
        "chroma_max_over_shifts": similarity(
            valid.features["chroma"], valid, shift=True
        ),
    }
    if "pooled" in valid.features:
        methods["before_similarity"] = similarity(valid.features["before"], valid)
        methods["pooled_similarity"] = similarity(valid.features["pooled"], valid)
    if "pooled" in train.features:
        for view in ("before", "pooled"):
            scores = projected(train, valid, view)
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite projection")
            methods[view + "_contrastive"] = scores
            methods[view + "_with_lag"] = scores + prior
    results = {}
    follows = valid.following[valid.query]
    for task, targets, subset in (
        ("any", valid.targets, True),
        ("shifted", valid.shifted_targets, True),
        ("no_recent_return", valid.targets, ~follows),
        ("following", valid.targets, follows),
        ("shifted_no_recent_return", valid.shifted_targets, ~follows),
    ):
        mask = targets.any(1) & subset
        if not mask.any():
            continue
        group = valid.group[valid.query[mask]]
        baseline = top_credit(prior, allowed, targets)[mask]
        previous = top_credit(valid.previous_scores, allowed, targets)[mask]
        rows = {}
        for name, scores in methods.items():
            credit = top_credit(scores, allowed, targets)[mask]
            rows[name] = {
                "top1": interval(credit, group),
                "gain_over_lag": interval(credit - baseline, group),
                "gain_over_previous": interval(credit - previous, group),
            }
        results[task] = {
            "n": int(mask.sum()),
            "groups": len(np.unique(group)),
            "movements": len(np.unique(valid.digest[valid.query[mask]])),
            "median_options": float(np.median(allowed[mask].sum(1))),
            "methods": rows,
        }
    return results


def sensitivity(train, valid):
    """Assess overfitting and seed sensitivity of the prospective readout."""
    prior = prior_scores(valid, lag_prior(train))
    records = []
    for seed in range(SEED, SEED + 5):
        test, fit = projected(train, valid, "before", seed=seed, fit_scores=True)
        paired = top_credit(test + prior, valid.keys >= 0, valid.targets)
        records.append(
            {
                "seed": seed,
                "training": float(
                    top_credit(fit, train.keys >= 0, train.targets).mean()
                ),
                "validation": float(
                    top_credit(test, valid.keys >= 0, valid.targets).mean()
                ),
                "validation_with_lag": float(paired.mean()),
                "no_recent_return_with_lag": float(
                    paired[~valid.following[valid.query]].mean()
                ),
            }
        )
    return records


def run(cache, *, labels_only=False):
    train, valid = [
        panel(TARGET, cache, split, labels_only=labels_only)
        for split in ("train", "validation")
    ]
    if set(train.group) & set(valid.group) or set(train.digest) & set(valid.digest):
        raise ValueError("Overlapping train/validation groups")
    out = {
        "spec": json.loads((cache / "spec.json").read_text()),
        "seed": SEED,
        "train": describe(train),
        "validation": describe(valid),
    }
    print(out["train"], out["validation"], flush=True)
    out["timing"] = binary(train, valid)
    print("Timing complete", flush=True)
    out["retrieval"] = retrieval(train, valid)
    if not labels_only:
        out["sensitivity"] = sensitivity(train, valid)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--labels-only", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    report = run(args.cache, labels_only=args.labels_only)
    name = "motif-controls.json" if args.labels_only else "motif-probe.json"
    dest = args.output or ROOT / name
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(dest)
