"""Derive theme-return labels and legal source bars independently of model states."""

import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from experiments.classical_diagnostics import (
    codec,
    expected_events,
    sha,
)
from experiments.classical_states import VERSION, VIEWS, windows
from src import classical as cl
from src import score_codec as sc
from src.score_motif import matches


def recent_return(completed, block):
    """Was a distant repeat completed or explicitly copied in the previous two bars?"""
    n = len(completed)
    tracks = block[block[:, sc.KIND] == sc.TRACK]
    copied = tracks[tracks[:, sc.B] - sc.NEW >= 8, sc.MEASURE] - 1
    seen = completed.copy()
    seen[copied] = True
    flags = np.pad(seen, (2, 0))
    return flags[:n] | flags[1 : n + 1]


def previous_features(chroma, allowed, completed, block):
    """Measure evidence of recurrence in the preceding two bars, including rests."""
    n = len(chroma)
    following = recent_return(completed, block)
    history = np.pad(chroma, ((2, 0), (0, 0)))
    x = np.stack([history[:n], history[1 : n + 1]], axis=1)
    x /= np.linalg.norm(x, axis=2, keepdims=True).clip(min=1e-8)
    x /= np.linalg.norm(x, axis=(1, 2), keepdims=True).clip(min=1e-8)
    best = np.zeros((n, n), dtype="f")
    for j in range(12):
        dots = np.einsum("ihp,jhp->ij", np.roll(x, j, axis=-1), x)
        np.maximum(best, dots, out=best)
    best = np.where(allowed, np.round(best, 6), 0.0)
    quality = np.column_stack(
        [best.max(1), (best > 0.90).sum(1) / allowed.sum(1).clip(min=1), following]
    )
    return best, quality.astype("f"), following


def metadata(block, possible):
    """Current meter, plan, phase, candidate count and strictly earlier activity."""
    n = len(possible)
    t = np.arange(n)
    meter = block[block[:, sc.KIND] == sc.BAR, sc.A].astype(int) - 1
    if len(meter) != n or int(block[1, sc.A]) != n:
        raise ValueError("Expected complete score window")
    tracks = block[block[:, sc.KIND] == sc.TRACK]
    lag = tracks[:, sc.B] - sc.NEW
    activity = np.stack(
        [
            np.bincount(
                block[:, sc.MEASURE], weights=block[:, sc.COUNT], minlength=n + 1
            )[1:],
            *(
                np.bincount(tracks[:, sc.MEASURE], weights=w, minlength=n + 1)[1:]
                for w in (np.ones(len(lag)), lag > 0, lag >= 8)
            ),
        ],
        axis=1,
    )
    cumulative = np.vstack([np.zeros((1, activity.shape[1])), activity.cumsum(0)])
    x = [
        np.eye(len(cl.METERS))[meter],
        np.eye(16)[t % 16],
        np.log1p(t),
        np.log(n - t),
        t / n,
        np.log1p(possible.sum(1)),
        np.full(n, np.log1p((block[:, sc.KIND] == sc.DECLARE).sum())),
    ]
    for width in (1, 4, 16):
        lo = (t - width).clip(min=0)
        x.append(
            np.log1p((cumulative[t] - cumulative[lo]) / np.maximum(1, t - lo)[:, None])
        )
    return np.column_stack(x).astype("f")


@dataclass
class Panel:
    digest: np.ndarray
    group: np.ndarray
    features: dict
    eligible: np.ndarray
    onset: np.ndarray
    shifted: np.ndarray
    following: np.ndarray
    query: np.ndarray
    keys: np.ndarray
    targets: np.ndarray
    shifted_targets: np.ndarray
    previous_scores: np.ndarray


def panel(root, cache, split, *, labels_only=False):
    spec = json.loads((cache / "spec.json").read_text())
    info = json.loads((root / "summary.json").read_text())
    if (
        spec["version"] != VERSION
        or spec["views"] != list(VIEWS)
        or spec["corpus"] != info["sha256"]
        or sha(root / "classical.npz") != spec["corpus"]
        or sha(root / "manifest.jsonl") != info["manifest_sha256"]
    ):
        raise ValueError("Mismatched cache or dataset")
    c = codec()
    idx = {}
    groups = {}
    digests = []
    group_id = []
    fields = defaultdict(list)
    possible_rows = []
    onset = []
    shifted = []
    following = []
    pairs = []
    for row, i, block, section in windows(root, c, spec["context"], split):
        idx.setdefault(row["digest"], len(idx))
        groups.setdefault(row["group"], len(groups))
        events = expected_events(section, c)[0]
        bars = (section[:, 0] == c.bar).cumsum()[section[:, 0] == c.note] - 1
        n = int((section[:, 0] == c.bar).sum())
        allowed, pos, mod, completed = matches(events, bars, n)
        offset = len(digests)
        digests.extend([idx[row["digest"]]] * n)
        group_id.extend([groups[row["group"]]] * n)
        possible_rows.append(allowed.any(1))
        onset.append(pos.any(1))
        shifted.append(mod.any(1))
        fields["metadata"].append(metadata(block, allowed))
        pitches = events[:, 2] % 12
        chroma = np.bincount(bars * 12 + pitches, minlength=n * 12).reshape(n, 12)
        chroma = chroma.astype("f")
        fields["chroma"].append(chroma)
        previous, quality, follows = previous_features(
            chroma, allowed, completed, block
        )
        fields["history"].append(quality)
        following.append(follows)
        for t in np.flatnonzero(pos.any(1) & (allowed & ~pos).any(1)):
            keys = np.flatnonzero(allowed[t])
            pairs.append(
                (
                    offset + t,
                    offset + keys,
                    pos[t, keys],
                    mod[t, keys],
                    previous[t, keys],
                )
            )
        if not labels_only:
            a = np.load(cache / f"{row['digest']}-{i}.npy", allow_pickle=False)
            if a.shape[:2] != (len(VIEWS), n) or not np.isfinite(a).all():
                raise ValueError("Invalid activation cache")
            for name, view in zip(VIEWS, a, strict=True):
                fields[name].append(view)
    size = max(len(r[1]) for r in pairs)
    query = np.empty(len(pairs), int)
    keys = np.full((len(pairs), size), -1)
    targets = np.zeros(keys.shape, bool)
    shifted_targets = np.zeros_like(targets)
    past = np.zeros(keys.shape, dtype="f")
    for j, (at, src, y, z, scores) in enumerate(pairs):
        query[j] = at
        keys[j, : len(src)] = src
        targets[j, : len(y)] = y
        shifted_targets[j, : len(z)] = z
        past[j, : len(src)] = scores
    ids = np.asarray(list(idx))[digests]
    works = np.asarray(list(groups))[group_id]
    return Panel(
        ids,
        works,
        {key: np.concatenate(rows) for key, rows in fields.items()},
        np.concatenate(possible_rows),
        np.concatenate(onset),
        np.concatenate(shifted),
        np.concatenate(following),
        query,
        keys,
        targets,
        shifted_targets,
        past,
    )
