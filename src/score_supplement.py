"""Stream additional training songs in the same REMI vocabulary as Lakh Clean."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from . import compound_codec

VERSION = 1
FIELDS = {"train", "train_lengths", "vocab", "supplement"}


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def flat_songs(path, lengths, split="train"):
    """Keep the live token buffer bounded by one song for large compressed caches."""
    sizes = np.asarray(lengths)
    if (
        sizes.ndim != 1
        or sizes.dtype.kind not in "ui"
        or not len(sizes)
        or sizes.min() < 1
    ):
        raise ValueError("Invalid song lengths")
    with zipfile.ZipFile(path) as archive, archive.open(split + ".npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Unsupported REMI file header")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if fortran or dtype != np.dtype("<u2") or shape != (int(sizes.sum()),):
            raise ValueError("Incompatible REMI storage")
        for n in sizes:
            ids = np.frombuffer(f.read(2 * int(n)), dtype="<u2")
            if len(ids) != n:
                raise ValueError("Truncated MIDI stream")
            yield ids
        if f.read(1):
            raise ValueError("Trailing MIDI tokens")


def metadata(path, digest, vocab):
    """Bind the supplemental selection to the base cache it was screened against."""
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != FIELDS or len(data.files) != len(FIELDS):
            raise ValueError("Expected a training-only supplement")
        meta = json.loads(str(data["supplement"]))
        lengths = data["train_lengths"]
        if (
            json.loads(str(data["vocab"])) != vocab
            or meta["version"] != VERSION
            or meta["base_sha256"] != digest
            or lengths.ndim != 1
            or not len(lengths)
            or meta["songs"] != len(lengths)
            or meta["tokens"] != int(lengths.sum())
            or meta["songs"] != sum(meta["sources"].values())
            or len(meta["payload_sha256"]) != 64
        ):
            raise ValueError("Supplement does not match the screened base")
    return meta, lengths


def packed_songs(path, digest, vocab):
    meta, lengths = metadata(path, digest, vocab)
    check = hashlib.sha256()
    check.update(lengths.astype("<i8", copy=False).tobytes())
    for i, ids in enumerate(flat_songs(path, lengths), 1):
        check.update(ids.tobytes())
        yield compound_codec.encode(ids, vocab)
        if i % 5000 == 0:
            print(f"Additional training music | {i}/{meta['songs']} songs", flush=True)
    if check.hexdigest() != meta["payload_sha256"]:
        raise ValueError("Supplement contents changed")
