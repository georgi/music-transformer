"""Lossless packing of the Lakh REMI vocabulary into six-field note events.

Rows contain (event, position, program, pitch, velocity, duration). MASK_None
identifies a note. With other event types, the final five fields are padding.
Bars, meters and boundaries each get a row, preserving silent bars. An explicit
Position row preserves a redundant same-position marker from the original MIDI
tokenization. Drop those rows with model_rows before training.
"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

VERSION = 1
_SPLITS = ("train", "validation", "test")
_STANDALONE, _POS, _PROGRAM, _PITCH, _VELOCITY, _DURATION = range(6)
_KIND = {
    "BOS": _STANDALONE,
    "EOS": _STANDALONE,
    "Bar": _STANDALONE,
    "TimeSig": _STANDALONE,
    "Position": _POS,
    "Program": _PROGRAM,
    "Pitch": _PITCH,
    "PitchDrum": _PITCH,
    "Velocity": _VELOCITY,
    "Duration": _DURATION,
}


def _array(values, vocab):
    a = np.asarray(values)
    if a.size and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() > len(vocab)):
        raise ValueError("Invalid token ID")
    return a.astype(np.int16, copy=False)


def _kinds(vocab):
    kinds = np.full(len(vocab) + 1, -1, dtype=np.int8)
    for token, idx in vocab.items():
        kinds[idx] = _KIND.get(token.partition("_")[0], -1)
    return kinds


def model_rows(rows, vocab):
    """Boolean mask retaining everything except redundant position markers."""
    return _kinds(vocab)[np.asarray(rows)[:, 0]] != _POS


def _encode(ids, vocab, kinds):
    ids = _array(ids, vocab)
    if ids.ndim != 1:
        raise ValueError("Expected one REMI stream")
    t = kinds[ids]
    notes = np.flatnonzero(t == _PROGRAM)
    # A note is always a contiguous program, pitch, velocity and duration.
    if (
        np.any(t < 0)
        or np.count_nonzero(t >= _PROGRAM) != 4 * len(notes)
        or (notes.size and notes[-1] + 3 >= ids.size)
        or np.any(t[notes + 1] != _PITCH)
        or np.any(t[notes + 2] != _VELOCITY)
        or np.any(t[notes + 3] != _DURATION)
    ):
        raise ValueError("Expected complete REMI notes")
    marks = np.flatnonzero(t <= _POS)
    pos = marks[t[marks] == _POS]
    if pos.size and (pos[-1] + 1 >= ids.size or np.any(t[pos + 1] != _PROGRAM)):
        raise ValueError("Position without note")
    last = marks.searchsorted(notes) - 1
    if notes.size and (last[0] < 0 or np.any(t[marks[last]] != _POS)):
        raise ValueError("Note without position")
    keep = (t == _STANDALONE) | (t == _PROGRAM)
    # Marker values are token ids, so no standalone control can equal a position.
    duplicates = marks[1:][(t[marks[1:]] == _POS) & (ids[marks[1:]] == ids[marks[:-1]])]
    keep[duplicates] = True
    events = ids[keep]
    is_note = kinds[events] == _PROGRAM
    out = np.full((len(events), 6), vocab["PAD_None"], dtype=np.int16)
    out[:, 0] = events
    out[is_note, 0] = vocab["MASK_None"]
    out[is_note, 1] = ids[marks[last]]
    for i in range(4):
        out[is_note, i + 2] = ids[notes + i]
    return out


def encode(ids, vocab):
    """Pack one flat, unpadded REMI song, optionally including BOS and EOS."""
    return _encode(ids, vocab, _kinds(vocab))


def decode(rows, vocab):
    """Expand packed events to REMI, discarding padding and continuation rows."""
    rows = _array(rows, vocab)
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise ValueError("Expected six fields per compound row")
    pad = vocab["PAD_None"]
    rows = rows[(rows[:, 0] != pad) & (rows[:, 0] != len(vocab))]
    note = rows[:, 0] == vocab["MASK_None"]
    t = _kinds(vocab)[rows]
    if (
        np.any(t[note, 1:] != [_POS, _PROGRAM, _PITCH, _VELOCITY, _DURATION])
        or np.any(rows[~note, 1:] != pad)
        or np.any((t[~note, 0] != _STANDALONE) & (t[~note, 0] != _POS))
    ):
        raise ValueError("Invalid compound fields")
    # Emit one position per onset, unless the original marker is already present.
    prev = np.where(note, rows[:, 1], rows[:, 0])
    emit = rows != pad
    emit[note, 0] = False
    emit[1:, 1] &= rows[1:, 1] != prev[:-1]
    return rows[emit]


def _convert(ids, lengths, vocab):
    if (
        lengths.ndim != 1
        or lengths.dtype.kind not in "iu"
        or np.any(lengths <= 0)
        or lengths.sum() != len(ids)
    ):
        raise ValueError("Invalid song boundaries")
    if not len(lengths):
        return np.empty((0, 6), dtype=np.int16), np.empty(0, dtype=np.int64)
    kinds = _kinds(vocab)
    songs = np.split(ids, lengths.cumsum()[:-1])
    packed = [_encode(song, vocab, kinds) for song in songs]
    sizes = np.array([len(row) for row in packed], dtype=np.int64)
    return np.concatenate(packed), sizes


def build_cache(source_path, dest_path):
    """Atomically convert a REMI corpus or reuse a matching packed archive."""
    source_path, dest_path = Path(source_path), Path(dest_path)
    if source_path.resolve() == dest_path.resolve():
        raise ValueError("Choose a separate compound cache path")
    digest = hashlib.sha256()
    with source_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    fingerprint = digest.hexdigest()
    if dest_path.exists():
        with np.load(dest_path, allow_pickle=False) as cached:
            if (
                cached.get("version") == VERSION
                and cached.get("source_sha256") == fingerprint
            ):
                return dest_path
    with np.load(source_path, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        payload = {
            "version": VERSION,
            "source": data["source"],
            "source_sha256": fingerprint,
            "vocab": data["vocab"],
        }
        for part in _SPLITS:
            key = part + "_lengths"
            payload[part], payload[key] = _convert(data[part], data[key], vocab)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest_path.parent, suffix=".npz", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        np.savez_compressed(path, **payload)
        path.replace(dest_path)
    finally:
        path.unlink(missing_ok=True)

    return dest_path
