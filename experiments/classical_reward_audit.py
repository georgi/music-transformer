"""Stress-test proposed structural rewards on matched 48-bar validation excerpts."""

import json

import numpy as np

from experiments.classical_build import codec
from experiments.classical_similarity import chroma, examples, similarity
from experiments.classical_trial import ROOT, loops, replays
from experiments.openscore import sha
from src.score_motif import expected_events, matches


def variants(packed, c):
    boundaries = np.flatnonzero(packed[:, 0] == c.bar)
    if len(boundaries) != 48 or boundaries[0] != 0:
        raise ValueError("Expected 48 complete bars")
    blocks = np.split(packed, boundaries[8::8])
    yield "original", packed
    yield "loop8", np.concatenate(blocks[:1] * 6)
    yield "loop16", np.concatenate(blocks[:2] * 3)
    # Swap blocks 2 and 4, preserving the opening, ending and all notes.
    yield "swap", np.concatenate([blocks[i] for i in (0, 3, 2, 1, 4, 5)])


def measure(packed, c):
    starts = np.flatnonzero(packed[:, 0] == c.bar)
    events, _, _ = expected_events(packed, c)
    bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    _, hit, shifted, _ = matches(events, bars, len(starts))
    sig = [
        b.tobytes() if (b[:, 0] == c.note).any() else None
        for b in np.split(packed, starts[1:])
    ]
    score = similarity(chroma(packed, c))
    return {
        "notes": len(events),
        "return_bars": int(hit.any(1).sum()),
        "any_return": int(hit.any()),
        "any_shift": int(shifted.any()),
        "loop_bars": loops(sig),
        "longest_replay": replays(sig)[0],
        "gain": score["gain"] if score is not None else None,
    }


def audit(root):
    panel = root / "qwen3-trial.json"
    baseline = json.loads(panel.read_text())["panels"]["48"]["pieces"]["validation"]
    by_id = {r["id"]: r for r in baseline}
    c = codec()
    rows = []
    for _, key, packed in examples({"pieces": {}}, 48, root, c):
        ref = by_id[key]
        result = {k: measure(v, c) for k, v in variants(packed, c)}
        if any(ref[k] != v for k, v in result["original"].items() if k != "gain"):
            raise ValueError(f"Original measurements differ on {key}")
        if result["swap"]["notes"] != ref["notes"]:
            raise ValueError("Swap lost notes")
        rows.append({"piece": key, "work": ref["group"], **result})
    if {r["piece"] for r in rows} != by_id.keys() or len(rows) != len(baseline):
        raise ValueError("Different validation panel")
    totals = {}
    for kind in ("original", "loop8", "loop16", "swap"):
        items = [r[kind] for r in rows]
        gains = [r["gain"] for r in items if r["gain"] is not None]
        totals[kind] = {
            "returns": sum(r["any_return"] for r in items),
            "transposed": sum(r["any_shift"] for r in items),
            "short_loops": sum(r["loop_bars"] > 0 for r in items),
            "replay_4": sum(r["longest_replay"] >= 4 for r in items),
            "return_bars": sum(r["return_bars"] for r in items),
            "gain_n": len(gains),
            "mean_gain": float(np.mean(gains)) if gains else None,
            "higher_gain_than_original": sum(
                row[kind]["gain"] > row["original"]["gain"] + 1e-10
                for row in rows
                if row[kind]["gain"] is not None and row["original"]["gain"] is not None
            ),
        }
    return {
        "panel_sha256": sha(panel),
        "movements": len(rows),
        "works": len({r["work"] for r in rows}),
        "summary": totals,
        "pieces": rows,
    }


if __name__ == "__main__":
    report = audit(ROOT)
    dest = ROOT / "structure-reward-audit.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["movements"], report["works"], report["summary"])
