"""Build the Lakh Clean REMI corpus on CPU, without extracting archives to disk."""

import hashlib
import json
import re
import tarfile
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from miditok import REMI, TokenizerConfig
from symusic import Score
from tqdm import tqdm

LAKH = "http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz"
LAKH_SHA = "de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5"


@lru_cache
def tokenizer():
    return REMI(
        TokenizerConfig(
            use_programs=True,
            use_time_signatures=True,
            one_token_stream_for_programs=True,
            num_velocities=8,
            beat_res={(0, 12): 4},
        )
    )


def members(folder):
    archive = folder / "clean_midi.tar.gz"
    if not archive.exists():
        temp = archive.with_suffix(".part")
        urlretrieve(LAKH, temp)
        temp.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != LAKH_SHA:
        raise ValueError(
            f"Unexpected Lakh archive checksum. Remove {archive} and retry."
        )
    with tarfile.open(archive, "r|gz") as t:
        for member in t:
            if member.isfile() and member.name.lower().endswith((".mid", ".midi")):
                yield (
                    member.name.removeprefix("clean_midi/"),
                    t.extractfile(member).read(),
                )


def encode(item):
    name, raw = item
    meta = {"file": name}
    try:
        score = Score.from_midi(raw)
        if not 16 <= score.note_num() <= 100000:
            return meta, None
        tok = tokenizer()
        ids = np.asarray(tok(score).ids, dtype="<u2")
        if len(ids) < 64:
            return meta, None
        pitches = ids[(ids >= tok["Pitch_21"]) & (ids <= tok["Pitch_108"])]
        if len(pitches) >= 64 and len(np.unique(pitches[:128])) >= 6:
            meta["melody"] = hashlib.sha256(
                np.diff(pitches[:128]).tobytes()
            ).hexdigest()
        meta["digest"] = hashlib.sha256(ids.tobytes()).hexdigest()
        meta["tokens"] = len(ids)
        return meta, ids
    except (
        ValueError,
        RuntimeError,
        IndexError,
        OSError,
        OverflowError,
        KeyError,
        ZeroDivisionError,
    ):
        return meta, None


def title(row):
    path = Path(row["file"])
    stem = re.sub(
        r"(?:[._ -](?:v(?:er(?:sion)?)?\s*)?\d+|v\d+)$", "", path.stem.lower()
    )
    artist = path.parent.name.lower()
    return artist + "/" + re.sub(r"[^\w]+|_", "", stem)


def assign(rows):
    """Connect arrangements transitively, before splitting songs."""
    parent = list(range(len(rows)))
    owners = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        keys = [title(row), row["digest"]]
        if "melody" in row:
            keys.append(row["melody"])
        for key in keys:
            other = owners.setdefault(key, i)
            parent[find(i)] = find(other)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    for group in groups.values():
        key = min(title(row) for row in group)
        bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
        split = "validation" if bucket < 5 else "test" if bucket < 7 else "train"
        for row in group:
            row.update(split=split, group=key)


def build(folder, workers=2):
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    arrays = {}
    skipped = duplicates = 0
    with get_context("spawn").Pool(workers) as pool:
        for meta, ids in tqdm(
            pool.imap(encode, members(folder), chunksize=8),
            desc="Encoding",
            mininterval=5,
        ):
            if ids is None:
                skipped += 1
                continue
            records.append(meta)
            if meta["digest"] in arrays:
                duplicates += 1
            else:
                arrays[meta["digest"]] = ids
    assign(records)
    unique = {}
    for row in records:
        unique.setdefault(row["digest"], row)
    summary = {"skipped": skipped, "duplicates": duplicates}
    payload = {
        "vocab": json.dumps(tokenizer().vocab, sort_keys=True),
        "source": LAKH_SHA,
    }
    for split in ("train", "validation", "test"):
        songs = [arrays[r["digest"]] for r in unique.values() if r["split"] == split]
        summary[split] = {"songs": len(songs), "tokens": sum(map(len, songs))}
        payload[split] = np.concatenate(songs)
        payload[split + "_lengths"] = np.array(list(map(len, songs)))
    np.savez_compressed(folder / "lakh.tmp.npz", **payload)
    (folder / "manifest.json").write_text(
        json.dumps(list(unique.values()), ensure_ascii=False)
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    (folder / "lakh.tmp.npz").replace(folder / "lakh.npz")
    print(summary)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    build(args.folder, args.workers)
