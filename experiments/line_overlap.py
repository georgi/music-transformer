"""Screen generated lines against training, including transposed and re-scored parts.

The target signatures contain consecutive onset gaps and signed pitch steps in
a single program's upper envelope. Compare the bytes directly. Store only the
queried patterns and stream the full training split in one pass. No random
hash collisions or dependence on where the bar starts.
"""

import argparse
import hashlib
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

from experiments.motif import Timeline, windows

VERSION = 2
WIDTHS = (16, 24)


def training(cache, lengths):
    """Unpack one MIDI at a time instead of materializing a gigabyte of events."""
    with zipfile.ZipFile(cache) as z, z.open("train.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unexpected event cache header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if fortran or dtype != np.dtype("int16") or shape != (int(lengths.sum()), 6):
            raise ValueError("Incompatible event cache layout")
        for n in lengths:
            data = stream.read(int(n) * 6 * dtype.itemsize)
            yield np.frombuffer(data, dtype=dtype).reshape(int(n), 6)
        if stream.read(1):
            raise ValueError("Trailing event data")


def encode(line):
    # One byte per onset gap, one per signed pitch step. A gap of zero
    # marks an interruption, which never appears in a valid target pattern.
    result = bytearray()
    for (t, _, p), (u, _, q) in itertools.pairwise(line):
        if not (u > t and 0 <= p <= 127 and 0 <= q <= 127):
            raise ValueError("Expected strictly ordered MIDI attacks")
        result.append(u - t if u - t <= 16 else 0)
        result.append(q - p + 128)
    return bytes(result)


def signature(key):
    floor = min(dy for _, dy in key)
    return encode((tick, 0, dy - floor) for tick, dy in key)


def find_matches(songs, grid, need):
    """Count distinct training songs, retaining one witness for each exact match."""
    hits = {}
    for i, raw in enumerate(songs):
        parts, _ = grid.lines(raw, horizon=len(raw), from_cache=True)
        observed = set()
        for p, line in parts.items():
            if len(line) < min(WIDTHS):
                continue
            data = encode(line)
            for width in WIDTHS:
                n = 2 * (width - 1)
                for j in range(0, len(data) - n + 1, 2):
                    key = data[j : j + n]
                    if key not in need or key in observed:
                        continue
                    observed.add(key)
                    if key not in hits:
                        t, bar, y = line[j // 2]
                        hits[key] = [0, i, p, bar + 1, t, y]
                    hits[key][0] += 1
        if (i + 1) % 1000 == 0:
            print("Scanned", i + 1, "songs", len(hits), "matching patterns", flush=True)
    return hits


def score(parts, width, hits):
    eligible = matches = rare = 0
    evidence = None
    covered = set()
    for tick, bar, p, i, root, _, key in windows(parts, width):
        eligible += 1
        hit = hits.get(signature(key))
        if not hit:
            continue
        matches += 1
        n, song, other, old, at, pitch = hit
        rare += int(n == 1)
        covered.update((p, pos) for pos in range(i, i + width))
        if evidence is None or n < evidence["songs"]:
            evidence = {
                "songs": n,
                "train_index": song,
                "programs": [other, p],
                "bars": [old, bar + 1],
                "ticks": [at, tick],
                "transpose": root - pitch,
                "intervals": key,
            }
    return {
        "windows": eligible,
        "matches": matches,
        "one_training_song": rare,
        "coverage": len(covered) / max(1, sum(map(len, parts.values()))),
        "witness": evidence,
    }


def panel(folder):
    for seed in json.loads((folder / "panel.json").read_text())["seeds"]:
        prefix = folder / f"sample-{seed}"
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as d:
            raw = d["rows"]
        meta = json.loads(prefix.with_suffix(".json").read_text())
        if hashlib.sha256(raw.tobytes()).hexdigest() != meta["rows_sha256"]:
            raise ValueError(f"Unverified score {prefix}")
        yield str(seed), raw


def evaluate(grid, readers, songs, horizon, *, cached=()):
    # Two passes over the targets keep the memory requirement independent
    # of the total bytes in generated music. Check the target inputs again.
    need = set()
    identities = {}
    for name, reader in readers.items():
        ids = {}
        for seed, rows in reader():
            parts, _ = grid.lines(rows, horizon, from_cache=name in cached)
            ids[seed] = hashlib.sha256(rows.tobytes()).hexdigest()
            for width in WIDTHS:
                need.update(signature(w[-1]) for w in windows(parts, width))
        identities[name] = ids
    print("Distinct queries", len(need), flush=True)
    hits = find_matches(songs, grid, need)
    del need
    reports = {}
    for name, reader in readers.items():
        records = {}
        for seed, rows in reader():
            digest = hashlib.sha256(rows.tobytes()).hexdigest()
            if digest != identities[name].get(seed):
                raise ValueError("Target changed during training scan")
            parts, _ = grid.lines(rows, horizon, from_cache=name in cached)
            records[seed] = {str(w): score(parts, w, hits) for w in WIDTHS}
            records[seed]["rows_sha256"] = digest
        if not records or records.keys() != identities[name].keys():
            raise ValueError("Incomplete panel")
        stats = {}
        for w in WIDTHS:
            values = [r[str(w)] for r in records.values()]
            stats[str(w)] = {
                "n": len(values),
                "eligible": sum(v["windows"] > 0 for v in values),
                "any": sum(v["matches"] > 0 for v in values),
                "one_training_song": sum(v["one_training_song"] > 0 for v in values),
                "coverage": float(np.mean([v["coverage"] for v in values])),
            }
        reports[name] = {"stats": stats, "songs": records}
        print(name, stats, flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--reference", type=int, default=128)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    if not 1 <= args.horizon <= 256 or args.reference < 0:
        parser.error("Choose a valid measurement horizon and validation count")
    with np.load(args.cache, allow_pickle=False) as data:
        grid = Timeline(json.loads(str(data["vocab"])))
        lengths = data["train_lengths"]
        source = str(data["source_sha256"])
        refs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
    readers = {}
    if args.reference:
        skip = {
            int(k)
            for k, v in json.loads(args.overlap.read_text())["8"]["records"].items()
            if v["matches"]
        }
        ids = sorted(set(range(len(refs))) - skip)
        selected = np.random.default_rng(41119).choice(
            ids, args.reference, replace=False
        )
        readers["validation"] = lambda: ((str(i), refs[i]) for i in selected)
    for folder in args.folders:
        readers[str(folder)] = lambda f=folder: panel(f)
    report = evaluate(
        grid,
        readers,
        training(args.cache, lengths),
        args.horizon,
        cached={"validation"} if args.reference else set(),
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(".json.part")
    tmp.write_text(
        json.dumps(
            {
                "version": VERSION,
                "horizon": args.horizon,
                "training_songs": len(lengths),
                "corpus": source,
                "panels": report,
            },
            allow_nan=False,
            indent=2,
        )
    )
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
