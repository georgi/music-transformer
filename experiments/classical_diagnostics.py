"""Compare raw classical generations with equally long openings from validation."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.classical_audit import expected_events
from experiments.classical_build import codec
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import songs
from experiments.openscore import sha
from src.score_motif import lines, sequences

DIATONIC = np.stack(
    [np.roll(np.isin(np.arange(12), [0, 2, 4, 5, 7, 9, 11]), i) for i in range(12)]
)


def features(events, bars):
    """All fractions use the raw predictions, before note releases are trimmed."""
    t, part, pitch, dur, _ = events.T
    hist = np.bincount(
        (bars // 4) * 12 + pitch % 12, minlength=(bars[-1] // 4 + 1) * 12
    )
    fitted = (hist.reshape(-1, 12) @ DIATONIC.T).max(axis=1).sum()
    order = np.lexsort((t, pitch, part))
    i, j = order[:-1], order[1:]
    held = (part[i] == part[j]) & (pitch[i] == pitch[j]) & (t[i] + dur[i] > t[j])
    jumps = pairs = returns = motifs = 0
    phrases = set()
    for line in lines(events, bars):
        _, p, _, valid = line
        pairs += int(valid.sum())
        jumps += int((abs(np.diff(p)[valid]) > 7).sum())
        first = {}
        for at, key in sequences(line, 8):
            returns += at - first.setdefault(key, at) >= 8
            motifs += 1
        phrases.update(key for _, key in sequences(line, 16))
    return {
        "notes": len(events),
        "diatonic": int(fitted),
        "retriggers": int(held.sum()),
        "leaps": jumps,
        "pairs": pairs,
        "returns": returns,
        "motifs": motifs,
        "runs": len(phrases),
    }, phrases


def profile(packed, length):
    c = codec()
    starts = np.flatnonzero(packed[:, 0] == c.bar)
    if len(starts) > length:
        packed = packed[: starts[length]]
    bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    events = expected_events(packed, c)[0]
    return features(events, bars)


def summarize(rows):
    def ratio(a, b):
        denom = sum(r[b] for r in rows)
        return sum(r[a] for r in rows) / denom if denom else None

    return {
        "pieces": len(rows),
        "end_of_score": sum(r["end"] == "complete" for r in rows),
        "continuation": sum(r["end"] == "continuation" for r in rows),
        "context_limit": sum(r["end"] == "context_limit" for r in rows),
        "notes": sum(r["notes"] for r in rows),
        "in_local_scale": ratio("diatonic", "notes"),
        "retrigger_rate": ratio("retriggers", "notes"),
        "leaps_over_fifth": ratio("leaps", "pairs"),
        "distant_return_8": ratio("returns", "motifs"),
        "train_match_16": ratio("matches", "runs"),
        "matched_pieces": sum(r["matches"] > 0 for r in rows),
    }


def study(root, folders):
    digest = sha(root / "classical.npz")
    pools = defaultdict(list)
    requested = set()
    lengths = set()
    weights = {}
    c = codec()
    for folder in folders:
        meta = json.loads((folder / "samples.json").read_text())
        length, step = meta["length"], meta["step"]
        if (
            not length
            or meta["corpus"] != digest
            or weights.setdefault(step, meta["weights"]) != meta["weights"]
        ):
            raise ValueError("Use fixed lengths and one checkpoint per step")
        lengths.add(length)
        for record in meta["outputs"]:
            raw = np.load(folder / f"sample-{record['seed']}.npz")["score"]
            values, keys = profile(c.decode(raw, partial=True), length)
            if (
                values["notes"] != record["notes"]
                or values["retriggers"] != record["release_trims"]
            ):
                raise ValueError("Sample and note release log disagree")
            values.update(id=record["seed"], end=record["end"], parts=record["parts"])
            pools[f"{length}/step-{step}"].append((values, keys))
            requested.update(keys)
    for r, packed in songs(root, c, "validation"):
        for length in sorted(lengths):
            if r["bars"] >= length:
                values, keys = profile(packed, length)
                values.update(id=r["digest"], end="reference", source=r["source"])
                pools[f"{length}/validation"].append((values, keys))
                requested.update(keys)
    # Look up only the candidate 16-note fragments. No test music is searched.
    seen = set()
    for r, packed in songs(root, c, "train"):
        events = expected_events(packed, c)[0]
        bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
        for line in lines(events, bars):
            seen.update(key for _, key in sequences(line, 16) if key in requested)
    report = {"corpus": digest, "weights": weights, "groups": {}}
    for name, items in sorted(pools.items()):
        rows = [dict(values, matches=len(keys & seen)) for values, keys in items]
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate seed or validation opening")
        report["groups"][name] = {"summary": summarize(rows), "pieces": rows}
        print(name, summarize(rows), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=TARGET)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("panels", type=Path, nargs="+")
    args = p.parse_args()
    result = study(args.data, args.panels)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
