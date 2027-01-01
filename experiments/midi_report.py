"""Summarize measured exposure, paired replays and a review-only queue."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.midi_audit import OUTPUT, SOURCES
from experiments.midi_distributions import DOCS, category_counts, save_csv
from experiments.midi_explorer import build_explorer
from experiments.midi_grid import STEPS
from experiments.midi_replay import GRIDS


def review_masks(d):
    # These are explicit inspection budgets, not trained quality thresholds.
    transport = {
        "unreadable_events": d["status"] != "ok",
        "unmatched_attacks": d["unpaired_share"] >= 0.10,
        "pitch_loss": d["oob_share"] >= 0.10,
        "zero_volume": d["muted_share"] >= 0.25,
    }
    encoding = {
        "rapid_patch_spread": (d["played_changes"] >= 64)
        & (d["changes_per_1k"] >= 20)
        & (d["family_changes"] >= 32)
        & ((d["small_programs"] >= 5) | (d["programs"] >= 17)),
        "timing_mergers": d["grid_share"] >= 0.2,
        "attribute_conflicts": d["conflict_share"] >= 0.2,
        "unsupported_meter": d["unsupported_meter"] > 0,
        "long_gap": d["empty_run"] >= 32,
        "no_pitched_notes": d["pitched"] == 0,
    }
    return transport, encoding


def flags(d):
    transport, encoding = review_masks(d)
    top = np.logical_or.reduce(list(transport.values()))
    review = np.logical_or.reduce(list(encoding.values()))
    return {
        **transport,
        **encoding,
        "import_review": top,
        "encoding_only": review & ~top,
        "any_review": top | review,
    }


def exposure(d):
    pg, sw = d["program_events"], d["played_changes"]
    groups = {
        "training": np.ones(len(pg), bool),
        **{s: d["source"] == s for s in SOURCES},
        "100_messages": pg >= 100,
        "100_messages_no_switch": (pg >= 100) & (sw == 0),
        "100_switches": sw >= 100,
        "17_programs": d["programs"] >= 17,
        "high_existing_duplicates": d["preexisting_share"] >= 0.25,
        "multiple_windows": d["windows"] > 1,
        "high_cost": d["targets_per_note"] >= 1.5,
        "single_velocity_bin": d["velocity_bins"] == 1,
        "at_least_half_drums": d["drum_share"] >= 0.5,
        "frequent_pitch_bend": d["bend_share"] >= 0.50,
        "frequent_pedal": d["pedal_share"] >= 0.50,
        **flags(d),
    }
    for k in ("targets", "grid_added", "conflicts", "parsed_oob", "played_changes"):
        select = np.zeros(len(pg), bool)
        n = int(np.ceil(len(pg) / 100))
        select[np.argsort(-d[k].astype(float), kind="stable")[:n]] = True
        groups["top_1pct_" + k] = select
    for name, z in groups.items():
        yield {"group": name, **category_counts(d, z)}


def review(d):
    labels = flags(d)
    keys = list(labels)[:-3]
    fields = [
        "source",
        "digest",
        "filename",
        "status",
        "notes",
        "targets",
        "bars",
        "parsed_notes",
        "parsed_oob",
        "program_events",
        "played_changes",
        "changes_per_1k",
        "family_changes",
        "programs",
        "small_programs",
        "unpaired_share",
        "muted_share",
        "oob_share",
        "grid_share",
        "conflict_share",
        "collapsed",
        "parsed_duplicates",
        "grid_added",
        "conflicts",
        "unsupported_meter",
        "empty_run",
        "targets_per_note",
    ]
    for stage in ("import_review", "encoding_only"):
        indices = np.flatnonzero(labels[stage])
        for i in indices[np.argsort(-d["targets"][indices], kind="stable")]:
            row = {"queue": stage, "reasons": "|".join(k for k in keys if labels[k][i])}
            for k in fields:
                v = d[k][i].item()
                if isinstance(v, float):
                    v = round(v, 7) if np.isfinite(v) else ""
                if k == "filename" and v.startswith(("=", "+", "-", "@", "\t", "\r")):
                    v = "'" + v
                row[k] = v
            yield row


def grid_summary(root, d):
    ix = {h: i for i, h in enumerate(d["digest"])}
    seen = set()
    all_rows = []
    for src in SOURCES:
        with (root / (src + "-grid.csv")).open(newline="") as f:
            rows = csv.reader(f)
            fields = next(rows)[1:]
            values = []
            for h, *cells in rows:
                if h in seen or d["source"][ix[h]] != src:
                    raise ValueError(f"Inconsistent grid identity {h}")
                seen.add(h)
                values.append(list(map(int, cells)))
                metrics = dict(zip(fields, values[-1], strict=True))
                if metrics["same_tick"] != d["parsed_duplicates"][ix[h]]:
                    raise ValueError("Exact duplicate mismatch")
                if metrics["matched"] and metrics["lost_4"] != d["grid_added"][ix[h]]:
                    raise ValueError("Grid loss mismatch")
        a = np.array(values, dtype=np.int64)
        all_rows.append(a)
    for src, arr in zip(
        ["all", *SOURCES], [np.concatenate(all_rows), *all_rows], strict=True
    ):
        accepted = arr[:, 0] == 1
        data = dict(zip(fields, arr[accepted].T, strict=True))
        row = {
            "source": src,
            "other_meters": int(
                (len(ix) if src == "all" else (d["source"] == src).sum()) - len(arr)
            ),
            "unmatched": int((~accepted).sum()),
            **{k: int(v.sum()) for k, v in data.items()},
        }
        for s in STEPS[1:]:
            delta = data["lost_4"] - data[f"lost_{s}"]
            row[f"improved_{s}"] = int((delta > 0).sum())
            row[f"worse_{s}"] = int((delta < 0).sum())
            row[f"net_recovered_{s}"] = int(delta.sum())
        yield row


def bootstrap_delta(before, after, draws=2000):
    """Song-paired bootstrap interval for change in the sum, in percent."""
    rng = np.random.default_rng(20261215)
    changes = []
    for offset in range(0, draws, 100):
        subset = rng.integers(len(before), size=(min(100, draws - offset), len(before)))
        changes.extend(
            100 * (after[subset].sum(axis=1) / before[subset].sum(axis=1) - 1)
        )
    return np.percentile(changes, [2.5, 97.5]).round(4).tolist()


def replay_summary(root, d):
    ix = {h: i for i, h in enumerate(d["digest"])}
    with (root / "replay.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    k = np.array([ix[r["digest"]] for r in rows])
    if len(set(k)) != len(k):
        raise ValueError("Duplicate replay")
    x = {
        key: np.array([int(r[key]) for r in rows])
        for key in rows[0]
        if key not in ("digest", "source")
    }
    for field in ("notes", "targets", "windows", "copied", "conflicts"):
        if not np.array_equal(d[field][k], x[field + "_4"]):
            raise ValueError("Wrong baseline for " + field)
    if set(k[x["tail"] == 1]) != set(np.flatnonzero(d["grid_share"] >= 0.20)):
        raise ValueError("Incomplete high-merger replay")
    for group in ("sample", "tail"):
        pick = x[group] == 1
        for steps in GRIDS:

            def values(name, step=steps, mask=pick):
                return x[f"{name}_{step}"][mask]

            result = {"cohort": group, "steps": steps, "songs": int(pick.sum())}
            for field in (
                "notes",
                "targets",
                "windows",
                "copied",
                "direct",
                "conflicts",
                "collapsed",
                "tracks",
            ):
                result[field] = int(values(field).sum())
            for field in ("notes", "targets"):
                before, after = values(field, 4), values(field)
                result[field + "_delta_pct"] = round(
                    100 * (float(after.sum()) / float(before.sum()) - 1), 4
                )
                low, high = (
                    bootstrap_delta(before, after) if group == "sample" else ("", "")
                )
                result[field + "_lo95"] = low
                result[field + "_hi95"] = high
            result["copy_pct"] = round(100 * result["copied"] / result["notes"], 4)
            result["split_songs"] = int((values("windows") > 1).sum())
            result["new_splits"] = int(
                ((values("windows", 4) == 1) & (values("windows") > 1)).sum()
            )
            yield result


def program_counts(d):
    """Report the raw-to-played mapping in disjoint message bands."""
    cuts = [0, 1, 16, 32, 64, 100, 256, 1000]
    for src in ("all", *SOURCES):
        ok = np.isfinite(d["program_events"])
        if src != "all":
            ok &= d["source"] == src
        for lo, hi in zip(cuts, [*cuts[1:], np.inf], strict=True):
            z = ok & (d["program_events"] >= lo) & (d["program_events"] < hi)
            n = int(z.sum())
            changes = d["played_changes"][z]
            pitch = d["programs"][z]
            yield {
                "source": src,
                "from_inclusive": lo,
                "to_exclusive": "" if np.isinf(hi) else int(hi),
                "songs": n,
                "no_switch": int((changes == 0).sum()),
                "median_switches": float(np.median(changes)) if n else "",
                "median_programs": float(np.median(pitch)) if n else "",
                "at_least_17_programs": int((pitch >= 17).sum()),
                "targets": int(d["targets"][z].sum()),
            }


def make_report(root, docs, *, with_replay=True):
    with np.load(root / "train_metrics.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z}
    docs.mkdir(exist_ok=True, parents=True)
    save_csv(docs / "exposure.csv", exposure(d))
    save_csv(docs / "review.csv", review(d))
    save_csv(docs / "programs.csv", program_counts(d))
    if with_replay:
        save_csv(docs / "grid.csv", grid_summary(root, d))
        save_csv(docs / "replay.csv", replay_summary(root, d))
    scope = {s: json.loads((root / (s + ".json")).read_text()) for s in SOURCES}
    scope["score"] = {
        k: v
        for k, v in json.loads((root / "scores.json").read_text()).items()
        if k != "histograms"
    }
    (docs / "coverage.json").write_text(json.dumps(scope, indent=2) + "\n")
    build_explorer(d, docs / "explore.html", with_replay=with_replay)
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    args = parser.parse_args()
    make_report(args.root, args.docs)
