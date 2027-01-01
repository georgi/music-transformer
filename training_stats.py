"""Export append-only training metrics into restart-aware loss curves."""

import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

FIELDS = [
    "run",
    "context",
    "step",
    "epoch",
    "train_loss",
    "train_mean_10",
    "quick_validation_loss",
    "full_validation_loss",
    "validation_chunks",
    "perplexity",
    "lr",
    "grad_norm",
    "tokens_per_second",
    "peak_vram_mb",
    "test_loss",
    "test_chunks",
    "best_step",
    "notes",
    "validation_notes",
    "test_notes",
    "forecast_loss",
    "motif_loss",
    "motif_bars",
    "validation_motif_loss",
    "validation_motif_bars",
    "validation_motif_returns",
    "validation_motif_rate",
    "objective",
]


def events(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if not line.startswith('{"step"'):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # A log writer can still be appending the last line.
        if any(isinstance(v, float) and not math.isfinite(v) for v in event.values()):
            raise ValueError(f"Nonfinite metric at step {event['step']}")
        yield event


def history(records):
    rows = {}
    last = 0
    for entry in records:
        step = entry["step"]
        if "train_loss" in entry and step <= last:
            # Drop the abandoned tail after restoring an earlier checkpoint.
            rows = {i: r for i, r in rows.items() if i < step}
        row = rows.setdefault(step, {"step": step})
        row.update({k: v for k, v in entry.items() if k in FIELDS})
        if "validation_loss" in entry:
            key = "full_validation_loss" if entry["full"] else "quick_validation_loss"
            row[key] = entry["validation_loss"]
        last = step
    losses = []
    for step, row in sorted(rows.items()):
        if "train_loss" in row:
            losses.append(row["train_loss"])
            if len(losses) >= 10:
                row["train_mean_10"] = sum(losses[-10:]) / 10
        yield row


def export(folder, live=None):
    rows = []
    compound = (folder / "compound.jsonl").exists()
    receipt = folder / "run.json"
    classical = (
        compound
        and receipt.is_file()
        and "classical" in json.loads(receipt.read_text())
    )
    runs = (
        [("compound", 8192)]
        if compound
        else [("lakh-8192-v1", 8192), ("lakh-v1", 2048)]
    )
    for run, context in runs:
        records = list(events(folder / f"{run}.jsonl"))
        if live and context == 8192:
            stream = list(events(live))
            if stream and (not records or stream[-1]["step"] >= records[-1]["step"]):
                records = [r for r in records if r["step"] < stream[0]["step"]] + stream
        name = "classical" if classical else run
        rows.extend({"run": name, "context": context, **r} for r in history(records))
    if not rows:
        raise ValueError("No metrics found")
    test = folder / "evaluation" / "test.json"
    if classical and test.is_file():
        report = json.loads(test.read_text())
        with (folder / "best.pt").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        best = min(
            (r for r in rows if "full_validation_loss" in r),
            key=lambda r: r["full_validation_loss"],
        )
        if (
            report["corpus"] != json.loads(receipt.read_text())["corpus"]
            or report["weights"] != digest
            or report["step"] != best["step"]
        ):
            raise ValueError("Test result does not match the selected checkpoint")
        totals = report["results"]["all"]
        best.update(
            best_step=best["step"],
            test_notes=totals["notes"],
            test_chunks=totals["windows"],
            test_loss=totals["bits_per_note"],
        )
    temp = folder / "loss.tmp"
    with temp.open("w", newline="") as f:
        # Preserve the old schema for runs without note or auxiliary metrics.
        optional = {
            "notes",
            "validation_notes",
            "test_notes",
            "forecast_loss",
            "motif_loss",
            "motif_bars",
            "validation_motif_loss",
            "validation_motif_bars",
            "validation_motif_returns",
            "validation_motif_rate",
            "objective",
        }
        fields = [k for k in FIELDS if k not in optional or any(k in r for r in rows)]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(folder / "loss.csv")
    page = Path(__file__).with_name("loss_curves.html").read_text()
    if compound:
        page = (
            page.replace(
                "nats per target token",
                "bits per note, including bar, meter and end events",
            )
            .replace("256 fixed", "128 fixed")
            .replace(
                " Context length changes chunk boundaries, so the two runs are separate.",
                "",
            )
            .replace("+' tokens'", "+' compound steps'")
        )
    if classical:
        page = (
            page.replace("Lakh MIDI", "OpenScore classical")
            .replace("LAKH MIDI", "OPENSCORE CLASSICAL")
            .replace("compound steps", "score events")
        )
        if not any("quick_validation_loss" in r for r in rows):
            page = page.replace(
                '<span style="color:#aa530e">● Quick validation</span>', ""
            ).replace("Quick validation uses up to 128 fixed chunks. ", "")
    temp.write_text(
        page.replace("__ROWS__", json.dumps(rows, allow_nan=False)).replace(
            "__TIME__", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
        )
    )
    temp.replace(folder / "loss.html")
    print(
        f"{len(rows)} rows through step {max(r['step'] for r in rows if r['context'] == rows[0]['context'])}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        sources = [*args.folder.glob("*.jsonl")]
        sources.append(args.folder / "evaluation" / "test.json")
        if args.live:
            sources.append(args.live)
        stamp = [p.stat().st_mtime_ns for p in sources if p.exists()]
        if stamp != previous:
            export(args.folder, args.live)
            previous = stamp
        if not args.watch or (args.live and "Trainer exit " in args.live.read_text()):
            break
        time.sleep(20)
