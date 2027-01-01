"""One bounded-memory pass over each source. No archive paths are extracted."""

import csv
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
from symusic import Score

from experiments.midi_audit import manifests
from src.score_supplement import checksum

ARCHIVES = {
    "clean": (
        "lmd-filters/clean_midi.tar.gz",
        "de1bb64cbc0cf35545a05b5c3e786aa6890cfa144edffc4b827ff41bf8c33dc5",
    ),
    "lmd-full": (
        "lmd-full/lmd_full.tar.gz",
        "6fcfe2ac49ca08f3f214cec86ab138d4fc4dabcd7f27f491a838dae6db45a12b",
    ),
    "pdmx": (
        "pdmx/mid.tar.gz",
        "e444f9b466f02c9a054d31478c9886847f39c575a65ec45a0aaa1a5ee088c1d1",
    ),
}
MAX_BYTES = 4_000_000


@contextmanager
def compiled_reader():
    with tempfile.TemporaryDirectory(prefix="midi-audit-") as tmp:
        path = Path(tmp) / "reader.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(Path(__file__).with_name("midi_scan.cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        yield path


class Reader:
    def __init__(self, path):
        lib = ctypes.CDLL(str(path))
        lib.midi_fields.restype = ctypes.c_char_p
        self.fields = lib.midi_fields().decode().split()
        self.array = (ctypes.c_int64 * len(self.fields))()
        self.read = lib.midi_stats
        self.read.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
        ]
        self.read.restype = ctypes.c_char_p

    def scan(self, blob):
        error = self.read(blob, len(blob), self.array, len(self.array))
        if error:
            return {"status": error.decode()}
        return dict(status="ok", **dict(zip(self.fields, self.array, strict=True)))


def parsed_metrics(blob):
    """Measure losses BEFORE grid snapping on the exact tracks read by the trainer."""
    score = Score.from_midi(blob)
    keys = []
    parts = Counter()
    total = score.note_num()
    for track in score.tracks:
        if not track.notes:
            continue
        data = track.notes.numpy()
        p = data["pitch"]
        lo, hi = (27, 88) if track.is_drum else (21, 109)
        good = (p >= lo) & (p <= hi)
        if not good.any():
            continue
        program = 128 if track.is_drum else int(track.program)
        parts[program] += 1
        keys.append(
            (data["time"][good].astype(np.int64) << 15) + (program << 7) + p[good]
        )
    key = np.concatenate(keys) if keys else np.empty(0, dtype=np.int64)
    return {
        "parsed_notes": total,
        "parsed_oob": total - len(key),
        "parsed_duplicates": len(key) - len(np.unique(key)),
        "merged_tracks": sum(parts.values()) - len(parts),
        "parsed_programs": len(parts),
    }


PARSED = [
    "parsed_notes",
    "parsed_oob",
    "parsed_duplicates",
    "merged_tracks",
    "parsed_programs",
]


def archive_path(data, source):
    return data / "sources" / ARCHIVES[source][0]


def midi_members(archive, source, keep=None):
    """Stream without unpacking to disk. Discard tar metadata on Python < 3.13 too."""
    with tarfile.open(archive, "r:gz") as packed:
        for member in packed:
            packed.members.clear()
            if not member.isfile() or not member.name.lower().endswith(
                (".mid", ".midi")
            ):
                continue
            name = str(PurePosixPath(member.name))
            if source == "clean":
                name = name.removeprefix("clean_midi/")
            if keep is not None and name not in keep:
                continue
            if member.size > MAX_BYTES:
                yield name, member.size, None
                continue
            with packed.extractfile(member) as f:
                blob = f.read()
            if len(blob) != member.size:
                raise ValueError(f"Truncated {name}")
            yield name, member.size, blob


def scan_archive(data, out, source, lib):
    begin = monotonic()
    path = archive_path(data, source)
    sha = checksum(path)
    if sha != ARCHIVES[source][1]:
        raise ValueError(f"Wrong archive for {source}")
    selected = {}
    for r in manifests(data):
        if r["source"] == source:
            name = r["file"]
            if name in selected:
                raise ValueError(f"Ambiguous source path {name}")
            selected[name] = r["split"], r["digest"]
    reader = Reader(lib)
    temp = out / (source + ".csv.part")
    statuses, splits = Counter(), Counter()
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "bytes",
                "split",
                "digest",
                "status",
                *reader.fields,
                *PARSED,
            ],
        )
        writer.writeheader()
        for i, (name, size, blob) in enumerate(midi_members(path, source), 1):
            split, digest = selected.pop(name, ("unused", ""))
            row = reader.scan(blob) if blob is not None else {"status": "oversize"}
            if (
                blob is not None
                and source == "lmd-full"
                and hashlib.md5(blob).hexdigest() != PurePosixPath(name).stem
            ):
                raise ValueError(f"Incorrect MIDI data for {name}")
            if split == "train":
                if blob is None:
                    raise ValueError(f"Training file exceeds byte limit {name}")
                row.update(parsed_metrics(blob))
            statuses[row["status"]] += 1
            splits[split] += 1
            writer.writerow(
                dict(file=name, bytes=size, split=split, digest=digest, **row)
            )
            if i % 50000 == 0:
                print(f"{source} {i:,} files | {monotonic() - begin:.1f}s", flush=True)
    if selected:
        raise ValueError(f"{len(selected)} missing files, e.g. {next(iter(selected))}")
    temp.replace(out / (source + ".csv"))
    result = {
        "sha256": sha,
        "source": source,
        "files": i,
        "statuses": statuses,
        "splits": splits,
        "seconds": round(monotonic() - begin, 1),
    }
    (out / (source + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"{source} {i:,} files, {splits['train']:,} train | {result['seconds']}s",
        flush=True,
    )
    return result


def write_raw(data, out, sources, workers):
    out.mkdir(exist_ok=True, parents=True)
    sources = list(dict.fromkeys(sources))
    with (
        compiled_reader() as lib,
        ProcessPoolExecutor(
            max_workers=min(len(sources), workers), mp_context=get_context("spawn")
        ) as pool,
    ):
        jobs = [pool.submit(scan_archive, data, out, source, lib) for source in sources]
        return [job.result() for job in jobs]
