"""Build a training-only REMI supplement from verified, indexed MIDI.

Keep the originals in place, followed by each requested source in order.
Treat one collision as sufficient reason to skip a song. Only admitted
supplemental songs can exclude later candidates.
"""

import argparse
import hashlib
import json
import sqlite3
import tempfile
import zipfile
import zlib
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from experiments import extra_midi as midi
from experiments import lmd_groups
from experiments import source_screen as screen
from src import compound_codec as cc
from src import score_supplement as extra


def line(record):
    return json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)


def open_ledger(stack, root, source, vocab):
    folder = root / source
    db = stack.enter_context(
        closing(
            sqlite3.connect(
                (folder / "index.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
        )
    )
    db.execute("BEGIN")
    config = {
        k: json.loads(v) for k, v in db.execute("SELECT name,payload FROM config")
    }
    identity = {
        "source": source,
        "version": midi.VERSION,
        "vocab": vocab,
        "hashes": midi.ARCHIVES[source],
        "code": {p: midi.sha(Path(p)) for p in midi.SOURCE_FILES},
    }
    if config.get("identity") != identity:
        raise ValueError(f"{source} was indexed with different files or code")
    summary = config.get("summary")
    if summary is None or summary != json.loads((folder / "summary.json").read_text()):
        raise ValueError(f"Unfinished ledger for {source}")
    counts = dict(db.execute("SELECT status, COUNT(*) FROM songs GROUP BY status"))
    if counts != summary["scores"] or sum(counts.values()) != summary["files"]:
        raise ValueError(f"Incomplete ledger for {source}")
    return db, summary


def protections(path, base_digest, manifest):
    original = json.loads(manifest.read_text())
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["metadata"]))
        if info != {
            "version": screen.VERSION,
            "base": base_digest,
            "manifest": midi.sha(manifest),
            "songs": len(original),
            "code": midi.sha(Path(screen.__file__)),
            "encoder": midi.sha(Path(midi.__file__)),
        }:
            raise ValueError("Rebuild the exclusion set for this base and encoder")
        phrases, melodies = data["phrases"], data["melodies"]
        for keys in (phrases, melodies):
            if (
                keys.ndim != 1
                or not len(keys)
                or keys.dtype != np.dtype(f"V{midi.KEY_BYTES}")
            ):
                raise ValueError("Empty or invalid screening keys")
        return {
            "exact": {r["digest"] for r in original},
            "opening": {r["melody"] for r in original if r.get("melody")},
            "eight_bars": set(phrases.tolist()),
            "line": set(melodies.tolist()),
        }


def unpack(blob, meta):
    ids = zlib.decompress(blob)
    if (
        len(ids) != 2 * meta["tokens"]
        or hashlib.sha256(ids).hexdigest() != meta["digest"]
    ):
        raise ValueError("Changed REMI payload in ledger")
    return ids


def admit(meta, blob, keys, original, added, codec):
    """First eliminate exact songs, prefixes and eight-bar excerpts.

    Compare winnowed pitch-only lines among the survivors as a more
    conservative filter for covers with different backing or timing.
    """
    if not keys or len(keys) % midi.KEY_BYTES:
        raise ValueError("Missing or truncated phrase fingerprints")
    hashes = np.frombuffer(keys, dtype=f"V{midi.KEY_BYTES}").tolist()
    for name, pool in (("original", original), ("supplement", added)):
        if meta["digest"] in pool["exact"]:
            return name + "_exact"
        if meta.get("melody") in pool["opening"]:
            return name + "_opening"
        if not pool["eight_bars"].isdisjoint(hashes):
            return name + "_eight_bars"
    ids = np.frombuffer(unpack(blob, meta), dtype="<u2")
    rows = codec.prepare(cc.encode(ids, codec.vocab))
    pitches = screen.melody_keys(rows, codec)
    if not original["line"].isdisjoint(pitches):
        return "original_line"
    if not added["line"].isdisjoint(pitches):
        return "supplement_line"
    added["exact"].add(meta["digest"])
    if meta.get("melody"):
        added["opening"].add(meta["melody"])
    added["eight_bars"].update(hashes)
    added["line"].update(pitches)
    return "retained"


def screen_groups(db, groups, original, codec):
    """Block an entire component when any eligible member matches a protected song.

    Check this before taking the first eligible member so the outcome cannot
    depend on which arrangement happens to be first in the archive.
    """
    count = 0
    for name, record, blob, keys in db.execute(
        "SELECT name, meta, ids, keys FROM songs WHERE status='usable' ORDER BY rowid"
    ):
        ident, group = groups.lookup(name)
        if ident not in groups.roots or groups.exclusion(name):
            continue
        verdict = admit(
            json.loads(record),
            blob,
            keys,
            original,
            {k: set() for k in original},
            codec,
        )
        if verdict != "retained":
            groups.matched.add(group)
        count += 1
        if count % 5000 == 0:
            print("Checked", count, "group members against originals", flush=True)
    groups.stats.update(matched_components=len(groups.matched), members_checked=count)


def select(dbs, original, codec, manifest, cc0_only, groups=None):
    added = {k: set() for k in original}
    result = {}
    keep = []
    with manifest.open("w", encoding="utf-8") as output:
        for source, (db, summary) in dbs.items():
            if source == "lmd-full":
                if groups is None:
                    raise ValueError(
                        "Lakh Full requires the original-song grouping lists"
                    )
                screen_groups(db, groups, original, codec)
                print("Published groups", groups.stats, flush=True)
            decisions = Counter()
            stats = Counter()
            tags = Counter()
            accepted = []
            query = "SELECT rowid, name, meta, ids, keys FROM songs WHERE status='usable' ORDER BY rowid"
            for n, (index, name, record, blob, keys) in enumerate(db.execute(query), 1):
                meta = json.loads(record)
                if source == "pdmx" and cc0_only and meta["license"] != "cc-zero":
                    decisions["other_tags"] += 1
                    continue
                skip = groups.exclusion(name) if source == "lmd-full" else None
                verdict = skip or admit(meta, blob, keys, original, added, codec)
                decisions[verdict] += 1
                if verdict == "retained":
                    if source == "lmd-full":
                        groups.remember(name)
                    output.write(
                        line({**meta, "source": source, "file": name, "row": index})
                        + "\n"
                    )
                    accepted.append((index, meta["tokens"], meta["digest"]))
                    stats.update(
                        {
                            k: meta[k]
                            for k in (
                                "tokens",
                                "events",
                                "bars",
                                "notes",
                                "pitched",
                                "drums",
                            )
                        }
                    )
                    tags[meta.get("license", "collection-cc-by-4.0")] += 1
                if n % 2500 == 0:
                    print(source, n, "screened", len(accepted), "retained", flush=True)
            if sum(decisions.values()) != summary["scores"].get("usable", 0):
                raise ValueError("Candidate count changed")
            keep.append((source, accepted))
            result[source] = {
                **summary,
                "screen": dict(decisions),
                "totals": dict(stats),
                "tags": dict(tags),
            }
            print(source, "selection", result[source]["screen"], flush=True)
    return keep, result


def reserve(keep, manifest, n):
    """Disjoint source-specific development samples after all collision checks."""
    if n < 1 or any(len(rows) <= n for _, rows in keep):
        raise ValueError("Need a positive reserve smaller than each retained source")

    def rank(row):
        return hashlib.sha256(("music-development-v1/" + row[2]).encode()).digest()

    held = {r[2] for _, rows in keep for r in sorted(rows, key=rank)[:n]}
    if len(held) != n * len(keep):
        raise ValueError("Nonunique development selection")
    remaining = [(src, [r for r in rows if r[2] not in held]) for src, rows in keep]
    new = manifest.with_name("remaining.jsonl")
    excluded = manifest.with_name("reserved.jsonl")
    seen = set()
    with manifest.open("rb") as f, new.open("xb") as train, excluded.open("xb") as dev:
        for raw in f:
            ident = json.loads(raw)["digest"]
            if ident in held:
                dev.write(raw)
                seen.add(ident)
            else:
                train.write(raw)
    if seen != held:
        raise ValueError("Incomplete reserve manifest")
    new.replace(manifest)
    return remaining, {"reserved_per_source": n, "reserved_sha256": midi.sha(excluded)}


def member(name):
    info = zipfile.ZipInfo(name + ".npy")
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    return info


def write_archive(dest, dbs, keep, vocab, origin):
    """Store one contiguous array without allocating the corpus in RAM."""
    lengths = np.array([n for _, records in keep for _, n, _ in records], dtype="<i8")
    if not len(lengths) or int(lengths.min()) < 1:
        raise ValueError("No complete MIDI passed the filters")
    count = int(lengths.sum())
    checksum = hashlib.sha256(lengths.tobytes())
    with zipfile.ZipFile(dest, "x") as archive:
        with archive.open(member("train"), "w", force_zip64=True) as f:
            np.lib.format.write_array_header_1_0(
                f, {"shape": (count,), "fortran_order": False, "descr": "<u2"}
            )
            for source, records in keep:
                db = dbs[source][0]
                for i, (index, n, digest) in enumerate(records, 1):
                    payload = db.execute(
                        "SELECT ids FROM songs WHERE rowid=? AND status='usable'",
                        (index,),
                    ).fetchone()
                    if not payload:
                        raise ValueError("Selected record disappeared")
                    raw = unpack(payload[0], {"tokens": n, "digest": digest})
                    checksum.update(raw)
                    f.write(raw)
                    if i % 10000 == 0:
                        print(source, i, "written", flush=True)
        meta = {
            **origin,
            "version": extra.VERSION,
            "tokens": count,
            "songs": len(lengths),
            "payload_sha256": checksum.hexdigest(),
            "sources": {source: len(records) for source, records in keep},
        }
        for name, value in (
            ("train_lengths", lengths),
            ("vocab", line(vocab)),
            ("supplement", line(meta)),
        ):
            with archive.open(member(name), "w") as f:
                np.lib.format.write_array(
                    f, np.asarray(value), version=(1, 0), allow_pickle=False
                )
    stored, sizes = extra.metadata(dest, meta["base_sha256"], vocab)
    if stored != meta or not np.array_equal(lengths, sizes):
        raise ValueError("Metadata readback failed")
    check = hashlib.sha256(sizes.tobytes())
    for ids in extra.flat_songs(dest, sizes):
        check.update(ids.tobytes())
    if check.digest() != checksum.digest():
        raise ValueError("MIDI readback failed")
    return meta


def assemble(root, base, manifest, sources, out, cc0_only=False, reserve_per_source=0):
    if (
        not sources
        or len(set(sources)) != len(sources)
        or set(sources) - midi.ARCHIVES.keys()
    ):
        raise ValueError("Choose distinct known sources")
    if cc0_only and sources != ["pdmx"]:
        raise ValueError("For CC0 metadata use only --sources pdmx")
    if reserve_per_source < 0:
        raise ValueError("The reserve cannot be negative")
    if out.exists():
        raise FileExistsError(f"Use a new directory for the selection: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    screen_path = root / "exclusions.npz"
    base_digest = midi.sha(base)
    codec = midi.score_codec()
    with (
        tempfile.TemporaryDirectory(dir=out.parent, prefix=".music-") as work,
        ExitStack() as stack,
    ):
        folder = Path(work) / "pack"
        folder.mkdir()
        target = folder / "train.npz"
        listing = folder / "manifest.jsonl"
        dbs = {s: open_ledger(stack, root, s, codec.vocab) for s in sources}
        checksum = midi.sha(screen_path)
        original = protections(screen_path, base_digest, manifest)
        print(
            "Original exclusions", {k: len(v) for k, v in original.items()}, flush=True
        )
        groups = lmd_groups.read(root) if "lmd-full" in dbs else None
        keep, result = select(dbs, original, codec, listing, cc0_only, groups)
        held = {}
        if reserve_per_source:
            keep, held = reserve(keep, listing, reserve_per_source)
        origin = {
            "base_sha256": base_digest,
            "manifest_sha256": midi.sha(listing),
            "screen_sha256": checksum,
            "selector_sha256": midi.sha(Path(__file__)),
            "source_order": sources,
            "cc0_only": cc0_only,
            **held,
        }
        if groups:
            origin["group_files"] = lmd_groups.LISTS
            origin["groups_sha256"] = midi.sha(Path(lmd_groups.__file__))
            result["lmd-full"]["groups"] = groups.stats
        meta = write_archive(target, dbs, keep, codec.vocab, origin)
        if midi.sha(base) != base_digest or midi.sha(screen_path) != checksum:
            raise ValueError("Screen or base changed while building this selection")
        report = {
            "supplement": meta,
            "selection": result,
            "file_sha256": midi.sha(target),
        }
        (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        folder.rename(out)
    print(
        "Verified",
        out,
        meta["songs"],
        "songs",
        meta["tokens"],
        "tokens",
        report["file_sha256"],
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=midi.ROOT)
    p.add_argument("--base", type=Path, default=Path("data/lakh.npz"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p.add_argument("--sources", nargs="+", choices=midi.ARCHIVES, required=True)
    p.add_argument("--cc0-only", action="store_true")
    p.add_argument(
        "--reserve-per-source",
        type=int,
        default=0,
        help="Hold back this many per source for an additional validation check",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assemble(
        a.root, a.base, a.manifest, a.sources, a.out, a.cc0_only, a.reserve_per_source
    )
