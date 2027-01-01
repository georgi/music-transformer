"""Build a disjoint, standalone classical pretraining corpus from OpenScore scores."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from experiments import openscore as oscore
from experiments.classical_build import CACHE, CONTEXT, codec, digest
from src import classical as cl
from src import compound_codec as cc

TARGET = Path("data/training/classical")
SPLITS = ("train", "validation", "test")
SEED = 21173


def stream(root, r):
    raw = (root / (r["digest"] + ".u16")).read_bytes()
    if digest(raw) != r["digest"]:
        raise ValueError("Token checksum mismatch")
    return np.frombuffer(raw, dtype="<u2")


def fingerprints(packed):
    """Match transpositions, ignoring dynamics, doubling, durations and orchestration."""
    c = codec()
    note = packed[:, 0] == c.note
    bars = (packed[:, 0] == c.bar).cumsum()[note] - 1
    bar_count = int((packed[:, 0] == c.bar).sum())
    pos = c.position[packed[note, 1]].astype(np.int32) - 1
    pitch = c.pitch[packed[note, 3]].astype(np.int32)
    # Sorting by onset and pitch means duplicate notes across players collapse.
    keys = np.unique(((bars * 256 + pos) * 128 + pitch).astype("i8"))
    seq = np.column_stack([keys // 128, keys % 128])
    intervals = np.diff(seq, axis=0).astype("<i2")
    whole = digest(intervals.tobytes())
    phrases = set()
    bounds = np.searchsorted(seq[:, 0], np.arange(bar_count + 1) * 256)
    for i in range(bar_count - 7):
        a, b = bounds[i], bounds[i + 8]
        if b - a < 32 or np.ptp(seq[a:b, 1]) < 7:
            continue
        location = int(seq[a, 0] - 256 * i)
        phrases.add(
            hashlib.blake2b(
                location.to_bytes(2, "little") + intervals[a : b - 1].tobytes(),
                digest_size=16,
            ).digest()
        )
    return whole, phrases


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, k):
        p = self.parent.setdefault(k, k)
        if p != k:
            self.parent[k] = self.find(p)
        return self.parent[k]

    def join(self, a, b):
        x, y = self.find(a), self.find(b)
        self.parent[max(x, y)] = min(x, y)


def clean(records, cache):
    groups = Groups()
    whole = {}
    phrases = defaultdict(list)
    sizes = {}
    accepted = []
    dropped = []
    for row in sorted(
        records, key=lambda r: (-r.get("notes", 0), r["file"], r.get("movement", 0))
    ):
        if row["status"] != "accepted":
            dropped.append(row)
            continue
        key = row["digest"]
        first, parts = fingerprints(cc.encode(stream(cache, row), codec().vocab))
        matches = Counter(k for part in parts for k in phrases[part])
        duplicate = whole.get(first)
        if not duplicate and matches:
            other, n = matches.most_common(1)[0]
            if n >= 8 and n >= 0.8 * min(len(parts), sizes[other]):
                duplicate = other
        if duplicate:
            dropped.append({**row, "status": "duplicate", "matches": duplicate})
            groups.join("work/" + row["work"], duplicate)
            continue
        groups.join("work/" + row["work"], key)
        whole[first] = key
        sizes[key] = len(parts)
        for link in matches:
            groups.join(link, key)
        for part in parts:
            phrases[part].append(key)
        accepted.append(row)
    for row in accepted:
        row["group"] = groups.find(row["digest"])
    return accepted, dropped, phrases


def partition(rows, seed=SEED):
    """Balance each source by songs, events and notes with whole groups kept intact."""
    sources = sorted({r["source"] for r in rows})
    groups = sorted({r["group"] for r in rows})
    index = {k: i for i, k in enumerate(groups)}
    weight = np.zeros((len(groups), len(sources), 4), dtype=np.float64)
    for r in rows:
        weight[index[r["group"]], sources.index(r["source"])] += [
            1,
            r["notes"],
            r["targets"],
            r["windows"],
        ]
    if len(groups) < 3:
        raise ValueError("Too few independent works")
    # Optimize only aggregate exposure. No loss or generated examples are inspected.
    rng = np.random.default_rng(seed)
    norm = weight / weight.sum(axis=0)
    n = max(1, round(len(groups) * 0.05))
    best = None
    for _ in range(5000):
        chosen = rng.permutation(len(groups))[: 2 * n].reshape(2, n)
        fraction = norm[chosen].sum(axis=1)
        if (fraction <= 0).any():
            continue
        loss = ((fraction - 0.05) ** 2).mean() + (
            (fraction.mean(axis=1) - 0.05) ** 2
        ).mean() * 3
        if best is None or loss < best[0]:
            best = (loss, chosen)
    if best is None:
        raise ValueError("Unable to represent every source in each split")
    result = {k: "train" for k in groups}
    for split, ix in zip(SPLITS[1:], best[1], strict=True):
        result.update({groups[j]: split for j in ix})
    for r in rows:
        r["split"] = result[r["group"]]


def verify(rows, phrases):
    owner = {}
    by_digest = {}
    for r in rows:
        if r["source"] not in oscore.SOURCES or r["digest"] in by_digest:
            raise ValueError("Invalid source or duplicate song")
        by_digest[r["digest"]] = r["split"]
        for col in ("file", "work", "group"):
            if owner.setdefault((col, r[col]), r["split"]) != r["split"]:
                raise ValueError("Source or composition crosses partitions")
    for links in phrases.values():
        if len({by_digest[k] for k in links}) != 1:
            raise ValueError("Phrase crosses partitions")


def build(cache, out):
    ledger = cache / "candidates.jsonl"
    source = list(map(json.loads, ledger.read_text().splitlines()))
    expected = {
        n: sum(1 for _ in {r["file"] for r in source if r["source"] == n})
        for n in oscore.SOURCES
    }
    if expected != {"Lieder": 1462, "Hauptstimme": 96, "StringQuartets": 196}:
        raise ValueError("Incomplete source ledger")
    rows, excluded, phrases = clean(source, cache)
    partition(rows)
    verify(rows, phrases)
    out.mkdir(exist_ok=True, parents=True)
    stats = {}
    c = codec()
    payload = {"vocab": json.dumps(c.vocab, sort_keys=True), "source": cl.SOURCE}
    rows.sort(
        key=lambda r: (SPLITS.index(r["split"]), r["source"], r["file"], r["movement"])
    )
    for s in SPLITS:
        selected = [r for r in rows if r["split"] == s]
        stats[s] = {
            "songs": len(selected),
            "works": len({r["work"] for r in selected}),
            "sources": dict(Counter(r["source"] for r in selected)),
        }
        for k in (
            "notes",
            "bars",
            "windows",
            "targets",
            "tokens",
            "collisions",
            "outside",
            "written_attacks",
            "rounded_onsets",
            "overlap",
            "graces",
            "tied",
            "explicit",
        ):
            stats[s][k] = sum(r.get(k, 0) for r in selected)
        payload[s] = np.concatenate([stream(cache, r) for r in selected])
        payload[s + "_lengths"] = np.asarray(
            [r["tokens"] for r in selected], dtype="<i8"
        )
        if len(payload[s]) != stats[s]["tokens"]:
            raise ValueError("Bad record lengths")
        print(s, stats[s], flush=True)
        for i, r in enumerate(selected):
            r["index"] = i
            r["midi"] = f"{s}/{r['source']}/{r['digest'][:20]}.mid"
    temp = out / "classical.tmp.npz"
    np.savez_compressed(temp, **payload)
    data = out / "classical.npz"
    temp.replace(data)
    for name, entries in (("manifest", rows), ("exclusions", excluded)):
        with (out / (name + ".jsonl")).open("w") as f:
            for r in entries:
                print(json.dumps(r, sort_keys=True, ensure_ascii=False), file=f)
    with (out / "catalog.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            [
                "split",
                "index",
                "source",
                "composer",
                "work",
                "movement",
                "parts",
                "bars",
                "notes",
                "windows",
                "targets",
                "file",
                "midi",
                "digest",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "source": cl.SOURCE,
        "seed": SEED,
        "context": CONTEXT,
        "sources": oscore.SOURCES,
        "source_files": expected,
        "splits": stats,
        "candidates": len(source),
        "exclusions": dict(Counter(r["status"] for r in excluded)),
        "unique_phrases": len(phrases),
        "shared_phrases": sum(len(v) > 1 for v in phrases.values()),
        "groups": len({r["group"] for r in rows}),
        "players": cl.SLOTS,
        "manifest_sha256": oscore.sha(out / "manifest.jsonl"),
        "sha256": oscore.sha(data),
        "exporter": {
            p.name: oscore.sha(p)
            for p in (
                Path(__file__),
                Path(oscore.__file__),
                Path(cl.__file__),
                Path(__file__).with_name("classical_build.py"),
            )
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        "Verified",
        len(rows),
        "songs in",
        summary["groups"],
        "groups, SHA256",
        summary["sha256"],
        flush=True,
    )


def track_chunks(raw):
    """Read the fixed-size SMF header and track chunks produced by symusic."""
    if raw[:8] != b"MThd\x00\x00\x00\x06":
        raise ValueError("Unexpected MIDI header")
    offset = 14
    for _ in range(int.from_bytes(raw[10:12], "big")):
        if raw[offset : offset + 4] != b"MTrk":
            raise ValueError("Missing MIDI track")
        n = int.from_bytes(raw[offset + 4 : offset + 8], "big")
        offset += 8
        yield raw[offset : offset + n]
        offset += n
    if offset != len(raw):
        raise ValueError("Wrong length in MIDI header")


def midi_bytes(score):
    """Assign another MIDI port whenever the 15 melodic channels wrap."""
    raw = score.dumps_midi()
    if len(score.tracks) <= 15:
        return raw
    if int.from_bytes(raw[10:12], "big") != len(score.tracks):
        raise ValueError("Expected one track per player")
    result = bytearray(raw[:14])
    for i, body in enumerate(track_chunks(raw)):
        # Delta 0, MIDI port event, one data byte. Keep all note deltas intact.
        port = bytes((0, 0xFF, 0x21, 1, i // 15))
        result.extend(b"MTrk" + (len(body) + len(port)).to_bytes(4, "big"))
        result.extend(port)
        result.extend(body)
    return bytes(result)


def export_midi(out):
    from symusic import Score

    c = codec()
    manifest = list(map(json.loads, (out / "manifest.jsonl").read_text().splitlines()))
    summary = json.loads((out / "summary.json").read_text())
    if (
        oscore.sha(out / "classical.npz") != summary["sha256"]
        or oscore.sha(out / "manifest.jsonl") != summary["manifest_sha256"]
    ):
        raise ValueError("Archive changed")
    path = out / "classical-midi.zip"
    temp = path.with_suffix(".part")

    def write(z, name, data):
        z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

    with (
        ZipFile(temp, "w") as z,
        np.load(out / "classical.npz", allow_pickle=False) as data,
    ):
        for name in (
            "catalog.csv",
            "summary.json",
            "manifest.jsonl",
            "exclusions.jsonl",
        ):
            write(z, name, (out / name).read_bytes())
        for s in SPLITS:
            stream_ = np.split(data[s], data[s + "_lengths"].cumsum()[:-1])
            rows = [r for r in manifest if r["split"] == s]
            for i, (r, ids) in enumerate(zip(rows, stream_, strict=True)):
                if digest(ids.tobytes()) != r["digest"]:
                    raise ValueError("Digest mismatch")
                score = cl.midi(cc.encode(ids, c.vocab), c)
                midi = midi_bytes(score)
                replay = Score.from_midi(midi)
                if replay.note_num() != r["notes"] or len(replay.tracks) != r["parts"]:
                    raise ValueError(f"MIDI export mismatch {r['digest']}")
                write(z, r["midi"], midi)
                if i % 250 == 0:
                    print("MIDI", s, i, len(rows), flush=True)
    temp.replace(path)
    print("Verified", path, oscore.sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=TARGET)
    p.add_argument(
        "--midi",
        action="store_true",
        help="Render a completed corpus to MIDI instead of rebuilding",
    )
    args = p.parse_args()
    if args.midi:
        export_midi(args.out)
    else:
        build(args.cache, args.out)
