"""Verify and encode supplemental multitrack MIDI without changing Lakh Clean.

Each source has a restartable, training-independent ledger. Membership in
the ledger is not permission to train. Use more_music to screen all splits,
deduplicate across sources, and write a separate pretraining cache.
"""

import argparse
import csv
import hashlib
import json
import sqlite3
import tarfile
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from itertools import islice
from multiprocessing import get_context
from pathlib import Path, PurePosixPath

import numpy as np
from symusic import Score

from experiments.augmentation_overlap import windows
from src import compound_codec as cc
from src import score_codec as sc
from src.music_corpus import tokenizer

VERSION = 1
ROOT = Path("data/sources")
ARCHIVES = {
    "pdmx": {
        "PDMX.csv": "fc2187e7e09185f4b28be57b6478a96a1243a037f8fd13624f17de2d8bfd44bd",
        "mid.tar.gz": "e444f9b466f02c9a054d31478c9886847f39c575a65ec45a0aaa1a5ee088c1d1",
    },
    "lmd-full": {
        "lmd_full.tar.gz": "6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b"
    },
}
PDMX_TAGS = {
    "cc-zero": "https://creativecommons.org/publicdomain/zero/1.0/",
    "publicdomain": "https://creativecommons.org/publicdomain/mark/1.0/",
}
CONTEXT = 8192
KEY_BYTES = 16
SOURCE_FILES = (
    "experiments/extra_midi.py",
    "experiments/augmentation_overlap.py",
    "src/music_corpus.py",
    "src/compound_codec.py",
    "src/event_data.py",
    "src/score_codec.py",
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(folder, source):
    for key, expected in ARCHIVES[source].items():
        if sha(folder / key) != expected:
            raise ValueError(f"Unverified {source} file {key}")


def pdmx_reason(row):
    if (
        row["license"] not in PDMX_TAGS
        or row["license_url"] != PDMX_TAGS[row["license"]]
        or row["subset:no_license_conflict"] != "True"
        or row["license_conflict"] != "False"
    ):
        return "license_metadata"
    if row["subset:deduplicated"] != "True":
        return "other_arrangement"
    if row["subset:all_valid"] != "True" or not row["mid"]:
        return "missing_format"
    if row["is_draft"] == "True":
        return "draft"
    if int(row["n_tracks"]) < 2:
        return "single_track"
    if float(row["song_length.bars"]) < 24 or int(row["n_notes"]) < 128:
        return "short"
    return "candidate"


def pdmx_metadata(path):
    records, reasons = {}, Counter()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            reason = pdmx_reason(row)
            reasons[reason] += 1
            if reason == "candidate":
                key = str(PurePosixPath(row["mid"]))
                if key in records or not key.startswith("mid/"):
                    raise ValueError("Invalid PDMX MIDI path")
                records[key] = {
                    k: row[k]
                    for k in (
                        "license",
                        "license_url",
                        "is_original",
                        "best_path",
                        "title",
                        "artist_name",
                        "composer_name",
                        "song_name",
                        "rating",
                        "n_ratings",
                    )
                }
    return records, reasons


def sources(folder, source, records, resume=0):
    """Read archive members in a fixed order. Never extract paths or links."""
    archive = folder / ("mid.tar.gz" if source == "pdmx" else "lmd_full.tar.gz")
    pending = set(records)
    i = 0
    with tarfile.open(archive, "r|gz") as packed:
        for member in packed:
            if not member.isfile() or not member.name.lower().endswith(
                (".mid", ".midi")
            ):
                continue
            key = str(PurePosixPath(member.name))
            if source == "pdmx":
                if key not in records:
                    continue
                pending.remove(key)
            i += 1
            if i <= resume:
                continue
            if member.size > 4_000_000:
                yield key, None
                continue
            blob = packed.extractfile(member).read()
            if (
                source == "lmd-full"
                and hashlib.md5(blob).hexdigest() != PurePosixPath(key).stem
            ):
                raise ValueError(f"MIDI does not match the archive identifier {key}")
            yield key, blob
    if pending or i < resume or (source == "lmd-full" and i != 178561):
        raise ValueError(
            f"Incomplete {source} archive ({i} members, {len(pending)} missing)"
        )


def fingerprints(prepared, codec):
    return b"".join(
        sorted(
            {
                hashlib.blake2b(key, digest_size=KEY_BYTES).digest()
                for _, key, _ in windows(prepared, codec)
            }
        )
    )


def quality(rows, codec):
    """Check performed events after exactly the cleanup used by Score."""
    bars = rows[:, 0] == codec.bar
    n = int(bars.sum())
    if not 24 <= n <= sc.MAX_BARS:
        return "length", None
    hits = rows[:, 0] == codec.note
    programs = codec.program[rows[hits, 2]] - 2
    if np.any(programs < -1):
        raise ValueError("Unknown program")
    m = bars.cumsum()[hits] - 1
    pos = codec.position[rows[hits, 1]]
    pitched = (programs >= 0) & (programs < 120)
    active = np.bincount(m[pitched], minlength=n)
    if (
        pitched.sum() < max(96, 2 * n)
        or np.count_nonzero(active) * 2 < n
        or len(np.unique(rows[hits, 3][pitched])) < 6
    ):
        return "sparse", None
    if (programs >= 120).sum() * 20 > (programs >= 0).sum():
        return "effect_heavy", None
    if np.any((programs >= 120) & (m < 8)) and not active[:8].any():
        return "effect_intro", None
    pg = programs[pitched].astype(int)
    part = m[pitched] * 128 + pg
    counts = np.bincount(pg, minlength=128)
    busy = np.bincount(np.unique(part) % 128, minlength=128)
    players = int(((counts >= 16) & (busy >= 4)).sum())
    if players < 2:
        return "single_player", None
    _, chords = np.unique(part * 64 + pos[pitched], return_counts=True)
    if chords.max() > 12:
        return "extreme_chord", None
    return "usable", {
        "bars": n,
        "notes": len(programs),
        "pitched": int(pitched.sum()),
        "programs": players,
        "drums": int((programs == -1).sum()),
        "velocities": len(np.unique(rows[hits, 4][pitched])),
    }


@lru_cache
def score_codec():
    return sc.ScoreCodec(tokenizer().vocab)


def encode(blob):
    if blob is None:
        return "oversize", None, None, None
    try:
        score = Score.from_midi(blob)
        if not 128 <= score.note_num() <= 100000:
            return "note_count", None, None, None
        if score.tpq < 1 or score.end() > 8192 * score.tpq:
            return "time_range", None, None, None
        if len({t.program for t in score.tracks if not t.is_drum and len(t.notes)}) < 2:
            return "single_program", None, None, None
        tok = tokenizer()
        if any(
            f"TimeSig_{t.numerator}/{t.denominator}" not in tok.vocab
            for t in score.time_signatures
        ):
            return "meter", None, None, None
        ids = np.asarray(tok(score).ids, dtype="<u2")
        packed = cc.encode(ids, tok.vocab)
        codec = score_codec()
        rows = codec.prepare(packed)
        reason, stats = quality(rows, codec)
        if stats is None:
            return reason, None, None, None
        raw = next(codec.windows(packed, CONTEXT))
        if raw[-1, sc.KIND] != sc.EOS:
            return "over_context", None, None, None
        if int(raw[:, sc.COUNT].sum()) != stats["notes"]:
            raise AssertionError("Changed the performed note count")
        stats.update(
            events=len(raw),
            tokens=len(ids),
            digest=hashlib.sha256(ids.tobytes()).hexdigest(),
        )
        pitches = ids[(ids >= tok["Pitch_21"]) & (ids <= tok["Pitch_108"])]
        if len(pitches) >= 64 and len(np.unique(pitches[:128])) >= 6:
            stats["melody"] = hashlib.sha256(
                np.diff(pitches[:128]).tobytes()
            ).hexdigest()
        keys = fingerprints(rows, codec)
        if not keys:
            return "no_dense_phrase", None, None, None
        return reason, stats, zlib.compress(ids.tobytes(), level=3), keys
    except (
        ValueError,
        RuntimeError,
        IndexError,
        OSError,
        OverflowError,
        KeyError,
        ZeroDivisionError,
        StopIteration,
    ) as error:
        return "parse_" + type(error).__name__, None, None, None


def ledger(folder, source):
    record = {
        "version": VERSION,
        "source": source,
        "hashes": ARCHIVES[source],
        "code": {name: sha(Path(name)) for name in SOURCE_FILES},
        "vocab": tokenizer().vocab,
    }
    db = sqlite3.connect(folder / "index.sqlite")
    db.execute(
        "CREATE TABLE IF NOT EXISTS config (name TEXT PRIMARY KEY, payload TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS songs (name TEXT UNIQUE, status TEXT, meta TEXT, ids BLOB, keys BLOB)"
    )
    db.execute(
        "INSERT OR IGNORE INTO config VALUES ('identity', ?)", (json.dumps(record),)
    )
    if (
        json.loads(
            db.execute("SELECT payload FROM config WHERE name='identity'").fetchone()[0]
        )
        != record
    ):
        raise ValueError("Archive or encoder changed. Use a fresh index.")
    db.commit()
    return db


def build(root, source, workers, limit=None):
    folder = root / source
    verified(folder, source)
    records, reasons = (
        pdmx_metadata(folder / "PDMX.csv") if source == "pdmx" else ({}, {})
    )
    print("Metadata", reasons, flush=True)
    db = ledger(folder, source)
    i = db.execute("SELECT COUNT(*) FROM songs").fetchone()[0]
    stats = Counter(
        dict(db.execute("SELECT status, COUNT(*) FROM songs GROUP BY status"))
    )
    print("Resuming", i, stats, flush=True)
    stream = sources(folder, source, records, i)
    start = i
    t0 = time.monotonic()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as jobs:
        while True:
            n = min(256, limit - i) if limit else 256
            group = list(islice(stream, n))
            if not group:
                break
            output = jobs.map(encode, (v for _, v in group), chunksize=4)
            try:
                with db:
                    for (name, _), (status, meta, ids, keys) in zip(
                        group, output, strict=True
                    ):
                        if meta is not None:
                            meta.update(records.get(name, {}))
                        db.execute(
                            "INSERT INTO songs VALUES (?,?,?,?,?)",
                            (
                                name,
                                status,
                                json.dumps(meta) if meta else None,
                                ids,
                                keys,
                            ),
                        )
                        stats[status] += 1
                        i += 1
            except BrokenProcessPool:
                print("Check the last committed batch before restarting", flush=True)
                raise
            print(
                source,
                i,
                stats["usable"],
                round((i - start) / (time.monotonic() - t0), 2),
                "files/s",
                flush=True,
            )
            if limit and i >= limit:
                break
    result = {"metadata": dict(reasons), "scores": dict(stats), "files": i}
    print(result, flush=True)
    if not limit:
        with db:
            db.execute(
                "INSERT OR REPLACE INTO config VALUES ('summary',?)",
                (json.dumps(result),),
            )
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=ARCHIVES)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        p.error("Use positive limits")
    build(args.root, args.source, args.workers, args.limit)
