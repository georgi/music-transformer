"""Audit the published MIDI archive against every note in the model inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from symusic import Score

from experiments.classical_build import codec, digest
from experiments.classical_dataset import (
    SPLITS,
    TARGET,
    fingerprints,
    track_chunks,
    verify,
)
from experiments.openscore import SOURCES, sha
from src import classical as cl
from src import compound_codec as cc
from src.score_motif import expected_events


def verify_routing(blob):
    """Read initial port and program events without relying on symusic's importer."""
    addresses = set()
    for body in track_chunks(blob):
        cursor = port = 0
        while body[cursor : cursor + 2] == b"\x00\xff":
            kind, size = body[cursor + 2 : cursor + 4]
            if size > 127:
                raise ValueError("Unexpected long header event")
            if kind == 0x21:
                if size != 1:
                    raise ValueError("Bad MIDI port")
                port = body[cursor + 4]
            cursor += 4 + size
        delay, status = body[cursor : cursor + 2]
        channel = status & 15
        if delay or status >> 4 != 12 or channel == 9 or (port, channel) in addresses:
            raise ValueError("Invalid or shared MIDI port and channel")
        addresses.add((port, channel))
    return addresses


def verify_midi(blob, packed, c):
    verify_routing(blob)
    expected, _, meters = expected_events(packed, c)
    score = Score.from_midi(blob)
    if score.tpq != 480 or any(t.is_drum for t in score.tracks):
        raise ValueError("Unexpected MIDI instrument or timing resolution")
    scale = score.tpq // cl.TPQ
    start = 0
    previous = None
    changes = []
    for index in meters:
        if index != previous:
            changes.append((start * scale, *cl.METERS[index - 1]))
        start += c.limits[index]
        previous = index
    if [(m.time, m.numerator, m.denominator) for m in score.time_signatures] != changes:
        raise ValueError("Meter mismatch")
    actual = []
    for t in score.tracks:
        slot = cl.SLOTS.index((t.program, t.name))
        a = t.notes.numpy()
        if (a["time"] % scale).any() or (a["duration"] % scale).any():
            raise ValueError("Off-grid export")
        actual.append(
            np.column_stack(
                [
                    a["time"] // scale,
                    np.full_like(a["time"], slot),
                    a["pitch"],
                    a["duration"] // scale,
                    a["velocity"],
                ]
            )
        )
    actual = np.concatenate(actual)
    order = np.lexsort((actual[:, 2], actual[:, 1], actual[:, 0]))
    if not np.array_equal(expected, actual[order]):
        raise ValueError("Note identity changed in MIDI")
    return expected


def exposure(packed, c, events):
    time, slot, pitch, duration, velocity = events.T
    pg = np.asarray([g for g, _ in cl.SLOTS])[slot]
    pos = c.position[packed[packed[:, 0] == c.note, 1]] - 1
    same_patch = (time * 128 + pg) * 128 + pitch
    idx = np.lexsort((time, pitch, slot))
    a, b = idx[:-1], idx[1:]
    repeated = (pitch[a] == pitch[b]) & (slot[a] == slot[b])
    if (time[a[repeated]] + duration[a[repeated]] > time[b[repeated]]).any():
        raise ValueError("Unresolved overlap in one player")
    return Counter(
        songs=1,
        notes=len(events),
        sub_sixteenth=int((pos % 6 != 0).sum()),
        shared_patch=int(len(np.unique(slot)) > len(np.unique(pg))),
        multiple_ports=int(len(np.unique(slot)) > 15),
        same_patch_unisons=len(events) - len(np.unique(same_patch)),
        fixed_dynamics=int(np.unique(velocity).size == 1),
        cut_time=int((packed[:, 0] == c.vocab["TimeSig_2/2"]).any()),
        triple_subdivisions=int(((pos % 8 == 0) & (pos % 6 != 0)).sum()),
    )


def audit(root):
    c = codec()
    meta = json.loads((root / "summary.json").read_text())
    manifest = [
        json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()
    ]
    if meta["manifest_sha256"] != sha(root / "manifest.jsonl") or meta["sha256"] != sha(
        root / "classical.npz"
    ):
        raise ValueError("Receipt mismatch")
    stats = {key: Counter() for key in ("all", *SPLITS, *SOURCES)}
    phrases = {}
    path = root / "classical-midi.zip"
    with (
        ZipFile(path) as z,
        np.load(root / "classical.npz", allow_pickle=False) as data,
    ):
        if (
            data["source"].item() != cl.SOURCE
            or json.loads(data["vocab"].item()) != cl.vocabulary()
        ):
            raise ValueError("Unexpected source or vocabulary")
        for file in (
            "catalog.csv",
            "summary.json",
            "manifest.jsonl",
            "exclusions.jsonl",
        ):
            if z.read(file) != (root / file).read_bytes():
                raise ValueError("Changed metadata")
        if sorted(n for n in z.namelist() if n.endswith(".mid")) != sorted(
            r["midi"] for r in manifest
        ):
            raise ValueError("Changed membership")
        for split in SPLITS:
            streams = np.split(data[split], data[split + "_lengths"].cumsum()[:-1])
            rows = [r for r in manifest if r["split"] == split]
            for r, stream in zip(rows, streams, strict=True):
                if digest(stream.tobytes()) != r["digest"]:
                    raise ValueError("Changed tokens")
                packed = cc.encode(stream, c.vocab)
                for phrase in fingerprints(packed)[1]:
                    prev = phrases.setdefault(phrase, r["split"])
                    if prev != split:
                        raise ValueError("Shared eight-bar passage")
                events = verify_midi(z.read(r["midi"]), packed, c)
                count = exposure(packed, c, events)
                for key in ("all", split, r["source"]):
                    stats[key].update(count)
            if stats[split]["notes"] != meta["splits"][split]["notes"]:
                raise ValueError("Count mismatch")
            print(split, dict(stats[split]), flush=True)
    verify(manifest, {})
    report = {
        "statistics": stats,
        "midi_sha256": sha(path),
        "npz_sha256": meta["sha256"],
        "unique_phrases": len(phrases),
    }
    (root / "audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print("All", dict(stats["all"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=TARGET)
    audit(p.parse_args().data)
