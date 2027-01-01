"""Measure whether a trained motif head's probabilities transfer to its own scores.

Held-out rows are predicted from a real score prefix. Generated rows use the
same player on a saved, unedited output with all of its own previous choices.
No predictions are used during sampling.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.classical_evaluate import TARGET, load, measure
from experiments.classical_intervention import Intervention
from experiments.classical_motif_probe import interval, ranking
from experiments.classical_motifs import recent_return
from experiments.openscore import sha
from src import score_codec as sc
from src.score_motif import expected_events, matches


def timing(model, c, section, window, states, *, probe=None, group=None):
    """Gather the meter state before the player sees instruments or notes."""
    bar = np.flatnonzero(window[:, sc.KIND] == sc.BAR)
    events = expected_events(section, c)[0]
    bars = (section[:, 0] == c.bar).cumsum()[section[:, 0] == c.note] - 1
    allowed, pos, shift, completed = matches(events, bars, len(bar))
    recent = recent_return(completed, window)
    mask = allowed.any(1)
    if not mask.any():
        return np.empty((0, 4))
    if probe is not None:
        probe.observe(group, c, window, states, mask, pos.any(1), recent)
    t = torch.as_tensor(bar[mask], dtype=torch.long, device=states.device)[None]
    logit = model.motif(states, t)[0].cpu().double().numpy()
    return np.column_stack((logit, pos.any(1)[mask], shift.any(1)[mask], recent[mask]))


def diagnostics(pieces, groups):
    summary = {}
    for task, col, first in (
        ("onset", 1, False),
        ("no_recent_return", 1, True),
        ("shifted", 2, False),
    ):
        by = []
        auc = []
        cluster = []
        for key, rows in pieces.items():
            a = np.concatenate(rows)
            if first:
                a = a[a[:, 3] == 0]
            y = a[:, col].astype(bool)
            if y.any() and (~y).any():
                auc.append(ranking(y, a[:, 0])[0])
                cluster.append(groups[key])
            by.append(a)
        all_rows = np.concatenate(by)
        if not len(all_rows):
            continue
        z = all_rows[:, 0]
        y = all_rows[:, col].astype(bool)
        rate = 1 / (1 + np.exp(-z))
        item = {
            "eligible": len(y),
            "returns": int(y.sum()),
            "actual": float(y.mean()),
            "movement_count": len(auc),
            "movement_auc": interval(auc, cluster) if auc else None,
        }
        if y.any() and (~y).any():
            item["pooled_auc"], item["average_precision"] = ranking(y, z)
        if col == 1:
            item["expected"] = float(rate.mean())
            item["bits"] = float(
                np.logaddexp(0.0, np.where(y, -z, z)).mean() / np.log(2)
            )
            item["brier"] = float(((rate - y) ** 2).mean())
            p = 21079 / 197310
            item["constant_bits"] = float(
                -np.where(y, np.log2(p), np.log2(1 - p)).mean()
            )
            item["quintiles"] = [
                {
                    "n": len(index),
                    "expected": float(rate[index].mean()),
                    "actual": float(y[index].mean()),
                }
                for index in np.array_split(rate.argsort(), 5)
                if len(index)
            ]
        summary[task] = item
    return summary


def score(folder, split, model, c, meta, device, out, *, intervene=False, recall=False):
    movements = {}
    predictions = {}
    probe = (
        Intervention(model.to(device)) if intervene and split == "validation" else None
    )
    tracker = None
    if recall and split == "validation":
        from experiments.classical_recall import Recall

        tracker = Recall(model)

    def collect(row, section, block, states, bits):
        key = row["digest"]
        entry = movements.setdefault(
            key,
            {
                "group": row["group"],
                "source": row["source"],
                "notes": row["notes"],
                "bits": 0.0,
            },
        )
        entry["bits"] += float(bits.sum())
        if tracker is not None:
            tracker.collect(c, row["group"], section, block, states)
        if model.motif is not None:
            predictions.setdefault(key, []).append(
                timing(
                    model, c, section, block, states, probe=probe, group=row["group"]
                )
            )

    results = measure(model, c, TARGET, split, device, collect=collect)
    bpn = sum(v["bits"] for v in movements.values()) / sum(
        v["notes"] for v in movements.values()
    )
    if abs(bpn - results["all"]["bits_per_note"]) > 1e-6:
        raise ValueError("Movement totals do not reconcile")
    report = {**meta, "results": results}
    reference = folder / "evaluation" / (split + ".json")
    if reference.is_file():
        saved = json.loads(reference.read_text())
        if (
            saved["weights"] != meta["weights"]
            or abs(saved["results"]["all"]["bits_per_note"] - bpn) > 2e-5
        ):
            raise ValueError("Earlier score or weights differ")
    else:
        reference.parent.mkdir(parents=True, exist_ok=True)
        reference.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    details = {**meta, "movements": movements}
    if tracker is not None:
        recall_data = {**meta, **tracker.report(results["all"])}
        (out / "recall.json").write_text(
            json.dumps(recall_data, indent=2, allow_nan=False) + "\n"
        )
    if predictions:
        details["timing"] = diagnostics(
            predictions, {k: v["group"] for k, v in movements.items()}
        )
    if probe is not None:
        details["intervention"] = probe.report()
    dest = out / (split + "-details.json")
    dest.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
    print(
        split,
        bpn,
        details.get("timing", {}).get("onset", {}).get("movement_auc"),
        flush=True,
    )


def paired_bits(base, other):
    """Recompute the note-weighted effect on each paired resample of work groups."""
    if (
        base["corpus"] != other["corpus"]
        or base["movements"].keys() != other["movements"].keys()
    ):
        raise ValueError("Held-out split mismatch")
    work = {}
    for key, a in base["movements"].items():
        b = other["movements"][key]
        if (a["notes"], a["group"]) != (b["notes"], b["group"]):
            raise ValueError("Movement misalignment")
        values = work.setdefault(a["group"], np.zeros(2))
        values += np.array([b["bits"] - a["bits"], a["notes"]])
    items = np.stack(list(work.values()))
    rng = np.random.default_rng(21173)
    picks = rng.integers(len(items), size=(20000, len(items)))
    samples = items[picks].sum(1)
    estimate = float(items[:, 0].sum() / items[:, 1].sum())
    return {
        "groups": len(work),
        "pieces": len(base["movements"]),
        "difference": estimate,
        "interval": np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]).tolist(),
        "groups_improved": int((items[:, 0] < 0).sum()),
    }


@torch.inference_mode()
def generated(folder, model, c, meta, device, trial, *, intervene=False):
    if (
        model.motif is None
        or trial["weights"]["motif"] != meta["weights"]
        or trial["corpus"] != meta["corpus"]
    ):
        raise ValueError("Use the matching motif checkpoint and panel")
    model = model.to(device)
    stats = {}
    for length, panel in trial["panels"].items():
        probe = Intervention(model) if intervene else None
        by = {}
        for sample in panel["pieces"]["motif"]:
            path = folder.parent / sample["file"]
            if sha(path) != sample["sha256"]:
                raise ValueError("Modified sample")
            with np.load(path, allow_pickle=False) as data:
                window = data["score"]
            section = c.decode(window, partial=True)
            block = torch.as_tensor(window, dtype=torch.long, device=device)[None]
            states = model.hidden(block)
            by[sample["id"]] = [
                timing(
                    model, c, section, window, states, probe=probe, group=sample["id"]
                )
            ]
        stats[length] = diagnostics(by, {key: key for key in by})
        if probe is not None:
            stats[length]["intervention"] = probe.report()
        if (
            stats[length]["onset"]["returns"]
            != panel["summary"]["motif"]["totals"]["return_bars"]
        ):
            raise ValueError("Generated motif count differs")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--split", nargs="*", choices=["validation", "test"], default=[])
    p.add_argument("--trial", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--recall", action="store_true", help="Audit reference decisions on validation"
    )
    p.add_argument(
        "--intervene",
        action="store_true",
        help="Probe validation and generated prefixes only",
    )
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    model, c, meta = load(args.folder / "best.pt", TARGET)
    if args.intervene and model.motif is None:
        p.error("--intervene requires a motif readout")
    out = args.folder / "evaluation"
    out.mkdir(exist_ok=True, parents=True)
    for split in args.split:
        score(
            args.folder,
            split,
            model,
            c,
            meta,
            args.device,
            out,
            intervene=args.intervene,
            recall=args.recall,
        )
    if args.trial:
        result = generated(
            args.folder,
            model,
            c,
            meta,
            args.device,
            json.loads(args.trial.read_text()),
            intervene=args.intervene,
        )
        (out / "free-timing.json").write_text(
            json.dumps({**meta, "groups": result}, indent=2, allow_nan=False) + "\n"
        )
