"""Pair raw classical generations from a Score control and an alternative player.

Usage with the staged sample folders in data/research/classical:
    python -m experiments.classical_trial
No rolled note, release adjustment or rendering is used in the measurements.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from experiments.classical_build import codec
from experiments.classical_dataset import TARGET
from experiments.classical_diagnostics import features
from experiments.classical_evaluate import generate, load, sample_index, songs
from experiments.classical_motifs import recent_return
from experiments.openscore import sha
from src import classical as cl
from src import score_codec as sc
from src.score_motif import expected_events, matches

ROOT = Path("data/research/classical")
PANELS = {48: (101, 64, 8), 160: (201, 8, 4)}
REPLICATION = {48: (301, 64, 8)}
ARMS = {"baseline": ("final", "score-v1"), "motif": ("motif", "motif-v1")}
PLAYERS = {**ARMS, "qwen3": ("qwen3", "qwen3-v1")}


def sample(root, arm, lengths, threads=3, *, panels=PANELS):
    """Resume by complete batches, retaining identical decoder shapes and seeds."""
    prefix, run = PLAYERS[arm]
    torch.set_num_threads(threads)
    model, c, meta = load(root / run / "best.pt", TARGET)
    index = None
    for length in lengths:
        start, n, size = panels[length]
        for i in range(0, n, size):
            folder = root / f"{prefix}-panel-{length}-{1 + i // size}"
            dest = folder / "samples.json"
            seeds = list(range(start + i, start + i + size))
            if dest.is_file():
                saved = json.loads(dest.read_text())
                if (
                    saved["weights"] != meta["weights"]
                    or saved["corpus"] != meta["corpus"]
                ):
                    raise ValueError(f"Different experiment in {folder}")
                continue
            print(f"Sampling {arm} {length} bars from seed {seeds[0]}", flush=True)
            if index is None:
                index = sample_index(TARGET, c)
            folder.mkdir(parents=True, exist_ok=True)
            result = generate(
                model, c, TARGET, folder, seeds, length, 0.95, "cpu", None, index=index
            )
            tmp = dest.with_suffix(".partial")
            tmp.write_text(
                json.dumps({**meta, **result}, indent=2, allow_nan=False) + "\n"
            )
            tmp.replace(dest)
        generations(
            root, prefix, meta["weights"], meta["corpus"], length, n, c, panels=panels
        )


def loops(signatures):
    """Mark bars belonging to at least three repeats of a one-to-four bar unit."""
    marked = np.zeros(len(signatures), bool)
    for size in range(1, 5):
        for i in range(len(signatures) - 3 * size + 1):
            unit = signatures[i : i + size]
            if any(unit) and signatures[i : i + 3 * size] == unit * 3:
                marked[i : i + 3 * size] = True
    return int(marked.sum())


def replays(signatures):
    """Find non-overlapping exact returns of consecutive sounding bars.

    Record the later bars that participate in a run of two or more bars, plus
    the longest complete replay. Rests interrupt the run.
    """
    later = np.zeros(len(signatures), dtype=bool)
    longest = 0
    for lag in range(8, len(signatures)):
        run = 0
        for i in range(lag, len(signatures)):
            if signatures[i] and signatures[i] == signatures[i - lag]:
                run += 1
                longest = max(longest, min(run, lag))
                if run >= 2:
                    later[i - 1 : i + 1] = True
            else:
                run = 0
    return longest, later


def piano_dynamics(events, positions, bars, parts):
    """Count sudden changes in the loudest attack of each piano chord.

    Compare adjacent onsets in one player's line, at most two quarter notes
    apart. A 36-unit rise spans three or more dynamics bins on this grid.
    """
    metrics = dict.fromkeys(
        (
            "pairs",
            "rises",
            "falls",
            "downbeats",
            "downbeat_rises",
            "reused",
            "reuse_rises",
        ),
        0,
    )
    for slot in np.unique(events[:, 1]):
        if cl.SLOTS[slot][0] != 0:
            continue
        indices = np.flatnonzero(events[:, 1] == slot)
        t = events[indices, 0]
        start = np.r_[0, np.flatnonzero(np.diff(t)) + 1]
        strength = np.maximum.reduceat(events[indices, 4], start)
        adjacent = np.diff(t[start]) <= 2 * cl.TPQ
        jump = np.diff(strength.astype(int))
        rises = (jump >= 36) & adjacent
        target = indices[start[1:]]
        line = (positions[target] == 0) & adjacent
        copied = parts[(parts[:, sc.PROGRAM] == slot + 2) & (parts[:, sc.B] > sc.NEW)]
        reused = np.isin(bars[target], copied[:, sc.MEASURE] - 1) & adjacent
        for key, mask in (
            ("pairs", adjacent),
            ("rises", rises),
            ("falls", (jump <= -36) & adjacent),
            ("downbeats", line),
            ("downbeat_rises", line & rises),
            ("reused", reused),
            ("reuse_rises", reused & rises),
        ):
            metrics[key] += int(mask.sum())
    return metrics


def describe(packed, c, raw):
    """Use complete, expanded attacks and also count explicit reference decisions."""
    starts = np.flatnonzero(packed[:, 0] == c.bar)
    n = len(starts)
    parts = raw[raw[:, sc.KIND] == sc.TRACK]
    distant = parts[:, sc.B] >= sc.NEW + 8
    block_signatures = (
        [
            rows.tobytes() if (rows[:, 0] == c.note).any() else None
            for rows in np.split(packed, starts[1:])
        ]
        if n
        else []
    )
    positions = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    if len(positions):
        events, offsets, _ = expected_events(packed, c)
        f = features(events, positions)[0]
        possible, match, shift, completed = matches(events, positions, n)
        prior = recent_return(completed, raw)
        onset = match.any(1)
        changes = shift.any(1)
        eligible = possible.any(1)
    else:
        events, offsets = np.empty((0, 5), dtype=int), np.empty(0, dtype=int)
        f = dict.fromkeys(
            (
                "notes",
                "diatonic",
                "leaps",
                "pairs",
                "returns",
                "motifs",
                "retriggers",
                "runs",
            ),
            0,
        )
        prior = onset = changes = eligible = np.zeros(n, bool)
    longest, replay = replays(block_signatures)
    # A piece can contain piano without its return coming from the piano.
    # Recheck the parts separately because several can answer in the same bar.
    answering = []
    if onset.any():
        for slot in np.unique(events[:, 1]):
            present = events[:, 1] == slot
            if matches(events[present], positions[present], n)[1].any():
                answering.append(cl.SLOTS[slot])
    f.update(
        piano=piano_dynamics(events, offsets, positions, parts),
        bars=n,
        active=sum(x is not None for x in block_signatures),
        parts=len(parts),
        distant=int(distant.sum()),
        copied=int(parts[:, sc.COUNT].sum()),
        loop_bars=loops(block_signatures),
        longest_replay=longest,
        replay_onsets=int((onset & replay).sum()),
        adjacent=sum(
            bool(a) and a == b for a, b in itertools.pairwise(block_signatures)
        ),
        boundaries=max(0, n - 1),
        eligible_bars=int(eligible.sum()),
        return_bars=int(onset.sum()),
        fresh_bars=int((eligible & ~prior).sum()),
        fresh_returns=int((onset & ~prior).sum()),
        shifted_bars=int(changes.sum()),
        any_return=int(onset.any()),
        return_parts=[name for _, name in answering],
        any_non_piano=int(any(patch != 0 for patch, _ in answering)),
        any_fresh=int((onset & ~prior).any()),
        any_shift=int(changes.any()),
        return_at=(np.flatnonzero(onset) + 1).tolist(),
        shifted_at=(np.flatnonzero(changes) + 1).tolist(),
    )
    return f


def references(length, c):
    out = []
    for r, packed in songs(TARGET, c, "validation"):
        if r["bars"] < length:
            continue
        starts = np.flatnonzero(packed[:, 0] == c.bar)
        if len(starts) > length:
            packed = packed[: starts[length]]
        # Measure these reference openings as continuous pieces, even when
        # their densest scores would need an extra training window.
        (raw,) = c.windows(packed, 32767)
        stats = describe(packed, c, raw)
        if stats["bars"] != length:
            raise ValueError("Reference opening has the wrong length")
        out.append(
            {"id": r["digest"], "group": r["group"], "end": "reference", **stats}
        )
    return out


def generations(study, prefix, weights, digest, length, count, c, *, panels=PANELS):
    start, _, size = panels[length]
    out = []
    for i in range(0, count, size):
        folder = study / f"{prefix}-panel-{length}-{1 + i // size}"
        meta = json.loads((folder / "samples.json").read_text())
        if (
            meta["length"] != length
            or meta["corpus"] != digest
            or meta["weights"] != weights
            or meta["temperature"] != 0.95
            or meta.get("part_limits")
            or meta.get("meter_mass")
            or [e["seed"] for e in meta["outputs"]]
            != list(range(start + i, start + i + size))
        ):
            raise ValueError(f"Unmatched panel or sampler in {folder}")
        for e in meta["outputs"]:
            key = e["seed"]
            file = folder / f"sample-{key}.npz"
            with np.load(file, allow_pickle=False) as data:
                raw = data["score"]
            if int(raw[1, sc.A]) != length or len(raw) != e["rows"]:
                raise ValueError("Raw sample does not match the run")
            s = describe(c.decode(raw, partial=True), c, raw)
            if s["notes"] != e.get("notes", 0) or s["notes"] != raw[:, sc.COUNT].sum():
                raise ValueError("Incorrect note count")
            if s["bars"] > length or (
                s["bars"] < length and e["end"] != "context_limit"
            ):
                raise ValueError("Truncated or overlong sample")
            out.append(
                {
                    "id": key,
                    "end": e["end"],
                    "file": str(file.relative_to(study)),
                    "sha256": sha(file),
                    "train_matches": e.get("exact_training_phrases", 0),
                    **s,
                }
            )
    return out


RATIOS = {
    "piece_return": ("any_return", None),
    "piece_fresh": ("any_fresh", None),
    "piece_transposed": ("any_shift", None),
    "onset_rate": ("return_bars", "eligible_bars"),
    "fresh_rate": ("fresh_returns", "fresh_bars"),
    "transposed_rate": ("shifted_bars", "eligible_bars"),
    "overlapping_run_rate": ("returns", "motifs"),
    "distant_part_rate": ("distant", "parts"),
    "copy_rate": ("copied", "notes"),
    "adjacent_rate": ("adjacent", "boundaries"),
    "loop_rate": ("loop_bars", "bars"),
    "notes_per_bar": ("notes", "bars"),
    "leaps": ("leaps", "pairs"),
    "scale_fit": ("diatonic", "notes"),
    "retrigger_rate": ("retriggers", "notes"),
}


def ratio(rows, field, indices=None):
    a, b = RATIOS[field]
    num = np.array([r[a] for r in rows], float)
    den = np.array([r[b] if b else 1 for r in rows], float)
    if indices is not None:
        num, den = num[indices], den[indices]
    total = den.sum(-1)
    return np.divide(
        num.sum(-1), total, out=np.full_like(total, np.nan), where=total > 0
    )


def summary(rows):
    rates = {
        k: float(ratio(rows, k)) if np.isfinite(ratio(rows, k)) else None
        for k in RATIOS
    }
    fields = [
        "notes",
        "bars",
        "eligible_bars",
        "return_bars",
        "shifted_bars",
        "fresh_returns",
        "any_return",
        "any_fresh",
        "any_shift",
        "motifs",
        "returns",
        "loop_bars",
        "replay_onsets",
        "runs",
        "adjacent",
    ]
    if "train_matches" in rows[0]:
        fields.append("train_matches")
    if "any_non_piano" in rows[0]:
        fields.append("any_non_piano")
    piano = {k: sum(r["piano"][k] for r in rows) for k in rows[0]["piano"]}
    piano["pieces"] = sum(r["piano"]["pairs"] > 0 for r in rows)
    piano["pieces_with_rises"] = sum(r["piano"]["rises"] > 0 for r in rows)
    for field in ("any_return", "any_shift"):
        piano[field] = sum(r[field] for r in rows if r["piano"]["pairs"])
    return {
        "piano": piano,
        "pieces": len(rows),
        "endings": {
            s: sum(r["end"] == s for r in rows)
            for s in sorted({r["end"] for r in rows})
        },
        "totals": {k: sum(r[k] for r in rows) for k in fields},
        "rates": rates,
        "max_returns_from_one_piece": max(r["returns"] for r in rows),
        "pieces_with_loops": sum(r["loop_bars"] > 0 for r in rows),
        "pieces_with_four_bar_replay": sum(r["longest_replay"] >= 4 for r in rows),
        "longest_replay": max(r["longest_replay"] for r in rows),
    }


def paired(a, b, *, candidate="motif"):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Pairs must have matching generation seeds")
    idx = np.random.default_rng(21173).integers(len(a), size=(20000, len(a)))
    delta = {}
    for k in RATIOS:
        d = ratio(b, k, idx) - ratio(a, k, idx)
        if np.isfinite(d).any():
            delta[k] = [
                float(ratio(b, k) - ratio(a, k)),
                *np.nanquantile(d, [0.025, 0.975]).tolist(),
            ]
    return {
        "difference": delta,
        "both": sum(
            x["any_return"] and y["any_return"] for x, y in zip(a, b, strict=True)
        ),
        "baseline_only": sum(
            x["any_return"] and not y["any_return"] for x, y in zip(a, b, strict=True)
        ),
        f"{candidate}_only": sum(
            y["any_return"] and not x["any_return"] for x, y in zip(a, b, strict=True)
        ),
    }


def study(root=ROOT, *, baseline_only=False, panels=PANELS, candidate="motif"):
    digest = sha(TARGET / "classical.npz")
    arms = {"baseline": PLAYERS["baseline"]}
    if not baseline_only:
        arms[candidate] = PLAYERS[candidate]
    hashes = {arm: sha(root / folder / "best.pt") for arm, (_, folder) in arms.items()}
    c = codec()
    result = {"corpus": digest, "weights": hashes, "panels": {}}
    for length, (start, count, _) in panels.items():
        by = {"validation": references(length, c)}
        for arm, (prefix, _) in arms.items():
            by[arm] = generations(
                root, prefix, hashes[arm], digest, length, count, c, panels=panels
            )
        page = {
            "summary": {name: summary(rows) for name, rows in by.items()},
            "pieces": by,
        }
        if not baseline_only:
            page["paired"] = paired(by["baseline"], by[candidate], candidate=candidate)
            if length == 48 and start == 101:
                page["first16"] = {k: summary(by[k][:16]) for k in arms}
        result["panels"][str(length)] = page
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--baseline-only", action="store_true")
    mode.add_argument("--generate", choices=list(PLAYERS))
    mode.add_argument(
        "--qwen3", action="store_true", help="Compare Qwen3 to the control"
    )
    p.add_argument("--lengths", nargs="+", type=int, choices=list(PANELS))
    p.add_argument(
        "--replication", action="store_true", help="Use the new 48-bar seeds 301–364"
    )
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    panels = REPLICATION if args.replication else PANELS
    if args.lengths and (not args.generate or not set(args.lengths) <= panels.keys()):
        p.error("--lengths must belong to the requested generation panel")
    if args.generate:
        sample(
            args.root,
            args.generate,
            args.lengths or panels.keys(),
            args.threads,
            panels=panels,
        )
        raise SystemExit
    candidate = "qwen3" if args.qwen3 else "motif"
    output = study(
        args.root, baseline_only=args.baseline_only, panels=panels, candidate=candidate
    )
    name = "motif-baseline.json" if args.baseline_only else f"{candidate}-trial.json"
    (args.root / name).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for length, page in output["panels"].items():
        print(
            length,
            {
                k: (v["totals"]["any_return"], v["pieces"])
                for k, v in page["summary"].items()
            },
        )
