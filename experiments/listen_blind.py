"""Prepare matched, anonymized excerpts from free continuations of real openings.

Each set contains one held-out performance and two sampled continuations
after the same 16-bar prompt. Source labels and paths only appear in the key.
The key freezes the assignment before MIDI decoding or rendering.
"""

import argparse
import hashlib
import itertools
import random
import subprocess
from pathlib import Path

import numpy as np

from experiments.colab import sha
from experiments.compare import read, write
from experiments.score_panel import verify
from src import compound_codec
from src import score_codec as sc
from src.music_corpus import tokenizer

TAKES = ("a", "b", "c")
VERSIONS = ("original", "control", "candidate")


def register(left, right, path, seed, count, rng):
    a, b = [read(folder / "result.json") for folder in (left, right)]
    if set(a["songs"]) != set(b["songs"]) or not 1 <= count <= len(a["songs"]):
        raise ValueError("Use the same validation openings and a valid sample size")
    for data in (a, b):
        run = data["manifest"]
        if (
            run["start"] != 17
            or run["horizon"] != 32
            or run.get("recorded_outline")
            or run.get("recorded_profile")
        ):
            raise ValueError("Use a 32-bar continuation without a supplied future plan")
    ids = random.Random(seed).sample(sorted(a["songs"], key=int), count)
    info = {
        "version": 1,
        "selection_seed": seed,
        "sources": [sha(f / "result.json") for f in (left, right)],
        "songs": ids,
    }
    if path.exists():
        key = read(path)
        if any(key[k] != v for k, v in info.items()):
            raise ValueError("Keep the original conditions for this listening panel")
        return key
    permutations = list(itertools.permutations(VERSIONS))
    orders = []
    while len(orders) < count:
        rng.shuffle(permutations)
        orders.extend(permutations)
    key = {**info, "orders": orders[:count]}
    write(path, key)
    return key


def load(folder, sid):
    saved = read(folder / "result.json")["songs"][sid]
    path = folder / (sid + ".npz")
    if sha(path) != saved["sha"] or saved["seed"] != 193040 + int(sid):
        raise ValueError("Changed opening, generation, or seed")
    with np.load(path, allow_pickle=False) as packed:
        return packed["recorded"], packed["free"]


def parts(raw, codec):
    # Compare performed music so the same opening can be represented with
    # different numbers of headers and different references.
    decoded = codec.decode(raw[:, :5], partial=True)
    bars = np.flatnonzero(decoded[:, 0] == codec.bar)
    if len(bars) < 17:
        raise ValueError("Missing end of prompt")
    return decoded, decoded[: bars[16]]


def seconds(prompt, vocab):
    names = {v: k for k, v in vocab.items()}
    meters = [
        names[i].split("_")[1] for i in prompt[:, 0] if names[i].startswith("TimeSig_")
    ]
    if len(meters) != 16:
        raise ValueError("Require one meter per prompt bar")
    # At 120 bpm a whole note lasts two seconds.
    return sum(
        2 * int(top) / int(bottom) for top, bottom in (m.split("/") for m in meters)
    )


def prepare(left, right, out, renderer, *, seed=1491, count=6):
    key = register(left, right, out / "key.json", seed, count, random.SystemRandom())
    tok = tokenizer()
    codec = sc.ScoreCodec(tok.vocab)
    tests = []
    for i, (sid, order) in enumerate(zip(key["songs"], key["orders"], strict=True), 1):
        if sorted(order) != sorted(VERSIONS):
            raise ValueError("Invalid assignment")
        a, b = load(left, sid), load(right, sid)
        source, prefix = parts(a[0], codec)
        if not np.array_equal(source, parts(b[0], codec)[0]):
            raise ValueError("Different recorded continuation")
        performances = dict(zip(VERSIONS, (a[0], a[1], b[1]), strict=True))
        end = seconds(prefix, tok.vocab)
        lead = min(8.0, end)
        files = []
        for take, arm in zip(TAKES, order, strict=True):
            rows = performances[arm]
            verify(rows, sc.ScoreCodec(tok.vocab, profile=bool(rows[1, sc.B])))
            decoded, heard = parts(rows, codec)
            if not np.array_equal(heard, prefix):
                raise ValueError("The opening differs between conditions")
            midi = tok.decode(compound_codec.decode(decoded, tok.vocab).tolist())
            if midi.note_num() != int((decoded[:, 0] == codec.note).sum()):
                raise ValueError("MIDI decoding changed the number of notes")
            path = out / f"{i:02d}-{take}.mid"
            midi.dump_midi(path)
            files.append(path)
        subprocess.run(
            [
                renderer,
                "experiments/render.py",
                *files,
                "--start",
                str(end - lead),
                "--seconds",
                str(lead + 32),
                "--shared-gain",
            ],
            check=True,
        )
        tests.append(
            {
                "opening_seconds": lead,
                "prompt_sha256": hashlib.sha256(prefix.tobytes()).hexdigest(),
                "audio": {f.stem: sha(f.with_suffix(".mp3")) for f in files},
            }
        )
    write(out / "excerpts.json", {"key_sha256": sha(out / "key.json"), "tests": tests})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--renderer",
        type=Path,
        required=True,
        help="Python with render.py dependencies",
    )
    parser.add_argument("--seed", type=int, default=1491)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    prepare(
        args.control,
        args.candidate,
        args.out,
        args.renderer,
        seed=args.seed,
        count=args.count,
    )


if __name__ == "__main__":
    main()
