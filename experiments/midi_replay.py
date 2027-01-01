"""Paired offline grid experiment using actual REMI tokenization and Score windows."""

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
from symusic import Score

from experiments.midi_audit import DATA, OUTPUT, SOURCES, score_metrics
from experiments.midi_raw import archive_path, midi_members
from src import score_codec as sc

GRIDS = (4, 8, 12)
FIELDS = (
    "notes",
    "targets",
    "windows",
    "direct",
    "copied",
    "conflicts",
    "collapsed",
    "tracks",
    "bars",
)


class ProbeCodec(sc.ScoreCodec):
    """Encoding only. Lift the fixed 48 position and duration limits for this probe."""

    def __init__(self, vocab, steps):
        self.vocab = vocab
        self.profile = False
        self.bar, self.note = vocab["Bar_None"], vocab["MASK_None"]
        self.meter, self.meters = sc._tables(vocab, "TimeSig")
        self.program, self.programs = sc._tables(vocab, "Program", sc.PROGRAMS)
        self.position, self.positions = sc._tables(vocab, "Position", 12 * steps)
        self.pitch, self.pitches = sc._tables(vocab, "Pitch", sc.PITCHES)
        drum, self.drums = sc._tables(vocab, "PitchDrum", sc.DRUMS)
        self.pitch += drum
        self.velocity, self.velocities = sc._tables(vocab, "Velocity", sc.DYNAMICS)
        self.duration, self.durations = sc._tables(vocab, "Duration", 12 * steps)


@cache
def configuration(steps):
    from miditok import REMI

    from src.music_corpus import tokenizer

    if steps == 4:
        tok = tokenizer()
        return tok, sc.ScoreCodec(tok.vocab)
    config = deepcopy(tokenizer().config)
    config.beat_res = {(0, 12): steps}
    tok = REMI(config)
    return tok, ProbeCodec(tok.vocab, steps)


def sample(root, size, context):
    if json.loads((root / "scores.json").read_text())["context"] != context:
        raise ValueError("Use the audited window size")
    with np.load(root / "train_metrics.npz", allow_pickle=False) as z:
        ids = z["digest"]
        if not 0 < size <= len(ids):
            raise ValueError("Invalid sample size")
        # A digest-ordered sample is independent of archive order, instrument and title.
        random = np.zeros(len(ids), bool)
        random[np.argsort(ids)[:size]] = True
        severe = z["grid_share"] >= 0.20
        selected = {src: {} for src in SOURCES}
        sources, files = z["source"], z["filename"]
        base = {f: z[f] for f in FIELDS}
        for i in np.flatnonzero(random | severe):
            selected[sources[i]][files[i]] = (
                str(ids[i]),
                bool(random[i]),
                bool(severe[i]),
                {k: int(v[i]) for k, v in base.items()},
            )
    return selected


def inputs(data, selected, context):
    for source, pending in selected.items():
        for name, _, blob in midi_members(archive_path(data, source), source, pending):
            yield source, *pending.pop(name), blob, context
            if not pending:
                break
        if pending:
            raise ValueError("Missing selected MIDI files")


def measure(item):
    source, h, random, tail, base, blob, context = item
    row = {"source": source, "digest": h, "sample": int(random), "tail": int(tail)}
    for steps in GRIDS:
        tok, codec = configuration(steps)
        ids = np.asarray(tok(Score.from_midi(blob)).ids, dtype="<u2")
        if steps == 4 and hashlib.sha256(ids).hexdigest() != h:
            raise ValueError(f"Baseline REMI digest differs for {h}")
        metrics, _ = score_metrics(ids, codec, context)
        if steps == 4 and any(metrics[k] != base[k] for k in FIELDS):
            raise ValueError(f"Baseline Score replay differs for {h}")
        row.update({f"{k}_{steps}": metrics[k] for k in FIELDS})
    return row


def replay(data, root, size, context, workers):
    selected = sample(root, size, context)
    count = sum(map(len, selected.values()))
    temp = root / "replay.csv.part"
    start = monotonic()
    with temp.open("w", newline="") as f, get_context("spawn").Pool(workers) as pool:
        for i, row in enumerate(
            pool.imap(measure, inputs(data, selected, context), chunksize=4), 1
        ):
            if i == 1:
                out = csv.DictWriter(f, fieldnames=row)
                out.writeheader()
            out.writerow(row)
            if i % 500 == 0 or i == count:
                print(
                    f"{i}/{count} paired scores | {monotonic() - start:.1f}s",
                    flush=True,
                )
    if i != count:
        raise ValueError("Replay incomplete")
    temp.replace(root / "replay.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--sample", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--context", type=int, default=8192)
    replay_args = parser.parse_args()
    replay(
        replay_args.data,
        replay_args.root,
        replay_args.sample,
        replay_args.context,
        replay_args.workers,
    )
