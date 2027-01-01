"""Compare the forecast readout with historical frequencies and persistence."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.line_overlap import training
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src import score_forecast as sf
from src.music_corpus import LAKH_SHA, tokenizer

SEED = 3593
VERSION = 1


@torch.inference_mode()
def average(codec, songs, context=8192):
    """Measure priors on unedited training bars. No validation or test songs."""
    counts = [torch.zeros(n, dtype=torch.float64) for n in sf.SIZES]
    n = windows = notes = pitched = 0
    for i, song in enumerate(songs):
        if i % 1000 == 0:
            print(i, windows, n, flush=True)
        for raw in codec.windows(song, context):
            total = raw[:, sc.COUNT].sum()
            if not total:
                continue
            x = torch.tensor(raw, dtype=torch.long)[None]
            take = sf.bars(x) > 0
            fields = sf.labels(x)
            for dest, vals in zip(counts, fields, strict=True):
                dest += vals[take].double().sum(0)
            windows += 1
            n += int(take.sum())
            notes += int(total)
            pitched += int(raw[raw[:, sc.PROGRAM] > sc.DRUM, sc.COUNT].sum())
    if not n:
        raise ValueError("Empty training corpus")
    return {
        "windows": windows,
        "bars": n,
        "sounding_notes": notes,
        "pitched_notes": pitched,
        "mean": {k: (v / n).tolist() for k, v in zip(sf.FIELDS, counts, strict=True)},
    }


@torch.inference_mode()
def measure(model, forecast, raw, prior):
    x = torch.tensor(raw, dtype=torch.long)[None]
    index = sf.bars(x)
    n = int((index != 0).sum())
    if n < max(sf.OFFSETS) + 2:
        raise ValueError("Need a previous bar and all horizons")
    h = model.hidden(x[:, :-1])
    outputs = forecast.readout(h, index)
    labels = sf.labels(x)
    result = {}
    for k, scores, target in zip(sf.FIELDS, outputs, labels, strict=True):
        baseline = torch.tensor(prior[k], dtype=torch.float32)
        for j, offset in enumerate(sf.OFFSETS):
            end = n - offset
            # Start on bar two so the previous-bar baseline is defined.
            actual = target[0, 1 + offset : n]
            for method, p in (
                ("forecast", scores[0, 1:end, j].softmax(-1)),
                ("average", baseline),
                ("previous", target[0, : end - 1]),
            ):
                key = f"{method}_{k}_{offset}"
                result[key] = float((p - actual).square().sum(-1).mean())
    return result


def summarize(trials):
    result = {}
    for field in sf.FIELDS:
        for offset in sf.OFFSETS:
            key = f"{field}_{offset}"
            values = {
                k: {i: {"error": t[f"{k}_{key}"]} for i, t in trials.items()}
                for k in ("forecast", "average", "previous")
            }
            row = {
                k: float(np.mean([d["error"] for d in v.values()]))
                for k, v in values.items()
            }
            for k in ("average", "previous"):
                row["against_" + k] = bootstrap_delta(
                    values[k], values["forecast"], "error"
                )
            result[key] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/research"))
    p.add_argument("--name", default="forecast")
    p.add_argument("--prior", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.root
    cache = root / "compound.npz"
    codec = sc.ScoreCodec(tokenizer().vocab)
    prior = root / "forecast-prior.json"
    with np.load(cache, allow_pickle=False) as data:
        corpus = str(data["source_sha256"])
        if (
            str(data["source"]) != LAKH_SHA
            or json.loads(str(data["vocab"])) != codec.vocab
        ):
            raise ValueError("Expected the Lakh Score corpus")
        if args.prior:
            totals = average(codec, training(cache, data["train_lengths"]))
            write(prior, dict(totals, corpus=corpus, version=sf.VERSION))
            print(totals["bars"], totals["pitched_notes"])
            return
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    freq = read(prior)
    audit = read(root / "augmentation-overlap.json")
    if (
        freq["version"] != sf.VERSION
        or freq["corpus"] != corpus
        or audit["corpus"] != corpus
        or audit["split"] != "validation"
        or audit["songs"] != len(songs)
    ):
        raise ValueError("Incompatible baseline or validation split")
    weights = root / args.name / "best.pt"
    model, decoder, run, step = checkpoint(weights)
    if (
        decoder.vocab != codec.vocab
        or run["digest"] != corpus
        or not run.get("forecast")
    ):
        raise ValueError("Need a forecast model and the corresponding corpus")
    ids = sorted(set(range(len(songs))) - set(audit["potential_songs"]))
    random.Random(SEED).shuffle(ids)
    trials = {}
    for i in ids:
        raw = next(iter(codec.windows(songs[i], model.context)))
        if np.count_nonzero(raw[:, sc.KIND] == sc.BAR) < max(sf.OFFSETS) + 2:
            continue
        trials[str(i)] = measure(model, model.forecast, raw, freq["mean"])
        if len(trials) % 16 == 0:
            print(len(trials), flush=True)
        if len(trials) == 128:
            break
    if len(trials) != 128:
        raise ValueError("Incomplete panel")
    write(
        weights.parent / "forecast-probe.json",
        {
            "version": VERSION,
            "weights": sha(weights),
            "step": step,
            "seed": SEED,
            "prior": sha(prior),
            "corpus": corpus,
            "summary": summarize(trials),
            "trials": trials,
        },
    )


if __name__ == "__main__":
    main()
