"""Measure four-bar cue frequency and exact following before and after training."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compare import read, write
from experiments.line_overlap import training
from src import score_binding as sb
from src import score_codec as sc


def describe(raw):
    """Resolve each named source, including aliases, using only prior parts."""
    plan = sb.Passage()
    stats = Counter()
    lag_by_bar = np.zeros(sc.MAX_BARS + 1, dtype=int)
    starts = []
    length = int(raw[1, sc.A])
    for k, row in enumerate(raw[raw[:, sc.KIND] == sc.BAR].tolist(), 1):
        meter, choice = row[sc.A : sc.B + 1]
        if choice not in plan.options(length, meter):
            raise ValueError(f"Unreachable cue in bar {k}")
        plan.start_bar(meter, choice)
        if choice > sc.NEW:
            starts.append((k, plan.lag))
        lag_by_bar[k] = plan.lag
        stats.update(
            bars=1,
            eligible=int(choice != 0),
            cues=int(choice > sc.NEW),
            active=int(plan.lag > 0),
        )
    # Root is nonzero only for a part actually played in that bar.
    where = np.flatnonzero((raw[:, sc.KIND] == sc.TRACK) & (raw[:, sc.A] > sc.DRUM))
    header = raw[where]
    root = np.where(header[:, sc.LINK] > 0, header[:, sc.LINK], where)
    bar, program = header[:, sc.MEASURE], header[:, sc.A]
    table = np.zeros((sc.MAX_BARS + 1, sc.PROGRAMS + 1), dtype=int)
    table[bar, program] = root
    lag = lag_by_bar[bar]
    source = table[bar - lag, program]
    # A sampled passage can change meter after the first bar. The sampler
    # cannot offer that source on the affected bars, even for the same part.
    meters = np.asarray([0, *plan.meters])
    offered = (lag > 0) & (source > 0) & (meters[bar] == meters[bar - lag])
    followed = offered & (root == source)
    stats.update(
        pitched=len(header),
        under_cue=int((lag > 0).sum()),
        offered=int(offered.sum()),
        followed=int(followed.sum()),
        alias=int((followed & (header[:, sc.B] - sc.NEW != lag)).sum()),
    )
    return stats, starts


def corpus(codec, songs):
    stats, digest = Counter(), hashlib.sha256()
    for i, song in enumerate(songs):
        stats["songs"] += 1
        selected = False
        for raw, rows in codec.sections(song):
            # Decoding consumes just the first five columns. On all songs
            # the label and the part dictionary must preserve the music.
            if not np.array_equal(codec.decode(raw[:, :5]), rows):
                raise ValueError(f"Music changed in song {i}")
            labels = raw[raw[:, sc.KIND] == sc.BAR, sc.B]
            digest.update(np.asarray([len(labels), *labels], dtype="<i2").tobytes())
            item, _ = describe(raw)
            stats.update(item)
            stats.update(windows=1, notes=int(raw[:, sc.COUNT].sum()))
            selected |= item["cues"] > 0
        stats["songs_with_cues"] += int(selected)
        if (i + 1) % 1000 == 0:
            print(i + 1, stats["cues"], flush=True)
    return {"stats": dict(stats), "labels_sha256": digest.hexdigest()}


def panel(folder):
    cfg = read(folder / "panel.json")
    songs = {}
    stats = Counter()
    for seed in cfg["seeds"]:
        prefix = folder / f"sample-{seed}"
        path = prefix.with_suffix(".score.npz")
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != read(prefix.with_suffix(".json"))["score_sha256"]
        ):
            raise ValueError("Generated score changed")
        with np.load(path, allow_pickle=False) as data:
            raw = data["score"]
        counts, starts = describe(raw)
        stats.update(counts)
        stats.update(songs=1, songs_with_cues=int(bool(starts)))
        songs[seed] = {"stats": dict(counts), "starts": starts}
    return {"stats": dict(stats), "songs": songs, "weights": cfg["weights_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/research/compound.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", action="store_true")
    p.add_argument("folders", nargs="*", type=Path)
    args = p.parse_args()
    records = {}
    with np.load(args.cache, allow_pickle=False) as data:
        source = str(data["source_sha256"])
        if args.reference:
            codec = sb.PassageCodec(json.loads(str(data["vocab"])))
            records["validation"] = corpus(
                codec,
                np.split(data["validation"], data["validation_lengths"].cumsum()[:-1]),
            )
            print("validation", records["validation"], flush=True)
            records["train"] = corpus(
                codec, training(args.cache, data["train_lengths"])
            )
            print("train", records["train"], flush=True)
    for folder in args.folders:
        records[str(folder)] = panel(folder)
        print(folder, records[str(folder)]["stats"], flush=True)
    if not records:
        p.error("Supply --reference or at least one folder")
    write(
        args.out, {"version": sb.PASSAGE_VERSION, "source": source, "panels": records}
    )


if __name__ == "__main__":
    main()
