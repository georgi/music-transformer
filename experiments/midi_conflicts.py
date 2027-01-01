"""Audit exactly what the first-note policy keeps when note keys collide."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from experiments.midi_audit import DATA, OUTPUT, SOURCES, song_stream, vocabulary
from experiments.midi_distributions import DOCS, save_csv
from src import compound_codec as cc
from src.event_data import note_keys
from src.score_codec import DRUM, ScoreCodec


def conflicts(ids, codec):
    x = cc.encode(ids, codec.vocab)
    x = x[cc.model_rows(x, codec.vocab)]
    idx, keys = note_keys(x, codec.vocab)
    _, first, owner = np.unique(keys, return_index=True, return_inverse=True)
    lost = np.flatnonzero(first[owner] != np.arange(len(keys)))
    if not len(lost):
        return {}
    rep = owner[lost]
    kept = x[idx[first[rep]]]
    other = x[idx[lost]]
    dv = codec.velocity[other[:, 4]] - codec.velocity[kept[:, 4]]
    other_dur = codec.duration[other[:, 5]]
    kept_dur = codec.duration[kept[:, 5]]
    dd = other_dur - kept_dur
    pg = codec.program[kept[:, 2]]
    result = {}
    for role, which in [
        ("pitched", (pg >= 2) & (pg < 122)),
        ("drums", pg == DRUM),
        ("effects", pg >= 122),
    ]:
        if not which.any():
            continue
        v, t, g = dv[which], dd[which], rep[which]
        affected = (v != 0) | (t != 0)
        result[role] = {
            "discarded": len(g),
            "identical": int((~affected).sum()),
            "velocity_only": int(((v != 0) & (t == 0)).sum()),
            "duration_only": int(((v == 0) & (t != 0)).sum()),
            "both": int(((v != 0) & (t != 0)).sum()),
            "discarded_louder": int((v > 0).sum()),
            "discarded_quieter": int((v < 0).sum()),
            "discarded_longer": int((t > 0).sum()),
            "discarded_shorter": int((t < 0).sum()),
            "keys_with_conflict": len(np.unique(g[affected])),
            "keys_louder_available": len(np.unique(g[v > 0])),
            "keys_3_bins_louder": len(np.unique(g[v >= 3])),
            "keys_longer_available": len(np.unique(g[t > 0])),
            "keys_4x_longer": len(
                np.unique(g[other_dur[which] >= 4 * kept_dur[which]])
            ),
            "keys_louder_then_longer": len(
                np.unique(g[(v > 0) | ((v == 0) & (t > 0))])
            ),
        }
    return result


def summarize(data, root, docs):
    with (root / "scores.csv").open(newline="") as f:
        expected = {
            r["digest"]: (int(r["collapsed"]), int(r["conflicts"]))
            for r in csv.DictReader(f)
        }
    codec = ScoreCodec(vocabulary(data))
    totals = {
        (source, role): Counter()
        for source in ("all", *SOURCES)
        for role in ("all", "pitched", "drums", "effects")
    }
    start = monotonic()
    temp = root / "conflicts.csv.part"
    with temp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "digest",
                "keys_with_conflict",
                "keys_louder_available",
                "keys_3_bins_louder",
                "keys_longer_available",
                "keys_4x_longer",
                "keys_louder_then_longer",
            ]
        )
        for i, (src, h, ids) in enumerate(song_stream(data, codec.vocab), 1):
            stats = Counter()
            for role, m in conflicts(ids, codec).items():
                stats.update(m)
                totals[src, role].update(m)
                totals["all", role].update(m)
            totals[src, "all"].update(stats)
            totals["all", "all"].update(stats)
            if (
                stats["discarded"],
                stats["discarded"] - stats["identical"],
            ) != expected.pop(h):
                raise ValueError(f"Different conflict counts for {h}")
            writer.writerow(
                [
                    h,
                    stats["keys_with_conflict"],
                    stats["keys_louder_available"],
                    stats["keys_3_bins_louder"],
                    stats["keys_longer_available"],
                    stats["keys_4x_longer"],
                    stats["keys_louder_then_longer"],
                ]
            )
            if i % 20000 == 0:
                print(i, "songs", round(monotonic() - start, 1), "seconds", flush=True)
    if expected:
        raise ValueError("Missing scored songs")
    temp.replace(root / "conflicts.csv")
    docs.mkdir(parents=True, exist_ok=True)
    fields = list(totals["all", "all"])
    save_csv(
        docs / "conflicts.csv",
        (
            {"source": s, "role": r, **{k: c[k] for k in fields}}
            for (s, r), c in totals.items()
        ),
    )
    print(i, "songs", round(monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    args = parser.parse_args()
    summarize(args.data, args.root, args.docs)
