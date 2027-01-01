"""Register blind, complete song auditions from pretraining material only.

Draw one half at random and one half from different extremes of the music
measurements. The draw is a way to find informative examples, never a label.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from experiments import arrangement_quality as aq
from experiments import source_screen
from experiments.colab import sha
from experiments.extra_midi import fingerprints, score_codec
from src import compound_codec as cc
from src.music_corpus import tokenizer

SEED = 719084
# Each tuple gives the number in EACH of the random and diagnostic strata.
COUNTS = {"clean": (22, 8), "pdmx": (11, 4), "lmd-full": (22, 8)}
CHALLENGES = ("continuity", "cyclic", "collision", "texture", "balance", "fragment")


def concern(f):
    """Separate tails, so no single diagnostic dominates the challenge stratum."""
    return {
        "continuity": f["empty_run"]
        + f["quiet_run"] * 0.25
        + 8 * f["empty_fraction"]
        + f["bar_spread"],
        "cyclic": f["loop_run_share"] + f["cyclic_share"] - f["distinct_bars"] * 0.5,
        "collision": 3 * f["chord_adjacency"]
        + f["held_overlap"]
        + 0.5 * f["melody_leaps"]
        + f["collapse"],
        "texture": f["large_stack_share"]
        + f["stack_peak"] / 40
        + f["texture_peak"] / 100
        + f["unison"],
        "balance": f["fx_share"] * 6
        + f["drum_share"]
        + f["pitch_max_share"]
        + f["tiny_parts"],
        "fragment": f["voice_dominance"]
        + 0.75 * f["very_short_share"]
        + 0.5 / (1 + f["pitched_density"])
        + 6 / max(8, f["bars"]),
    }


def assignments(source):
    slots = list(range(1, 151))
    rng = random.Random(SEED)
    rng.shuffle(slots)
    lanes = []
    for src, (tr, ev) in COUNTS.items():
        draw = []
        # Take random controls before sampling feature extremes.
        for split, n in (("assessment", ev), ("fit", tr)):
            draw.extend([(split, "random")] * n)
        for split, n in (("assessment", ev), ("fit", tr)):
            schedule = []
            while len(schedule) < n:
                schedule.extend(rng.sample(CHALLENGES, len(CHALLENGES)))
            draw.extend((split, name) for name in schedule[:n])
        for split, name in draw:
            item = slots.pop()
            if src == source:
                lanes.append((f"Q{item:03d}", split, name))
    if slots:
        raise ValueError("Check blind panel size")
    return lanes


def candidates(rows, source):
    """Pool tail examples without looking at names, labels or validation sets."""
    rng = random.Random(f"{SEED}/{source}")
    eligible = [
        r
        for r in rows
        if 8 <= r["features"]["bars"] <= 256 and r["features"]["notes"] >= 64
    ]
    if len(eligible) < 150:
        raise ValueError("Too few complete performances")
    rng.shuffle(eligible)
    lists = {"random": eligible[:160]}
    for name in CHALLENGES:
        worst = sorted(eligible, key=lambda r: -concern(r["features"])[name])
        top = worst[: max(60, round(len(worst) * 0.01))]
        lists[name] = rng.sample(top, min(80, len(top)))
    return lists


def select(rows, source, songs, codec):
    """Take at most one arrangement per group, with local musical checks too."""
    picks = candidates(rows, source)
    needed = {r["id"] for pool in picks.values() for r in pool}
    raw = {r["id"]: ids for r, ids in songs if r["id"] in needed}
    if set(raw) != needed:
        raise ValueError("Some measured MIDI no longer exist")
    groups, hashes, lines = set(), set(), set()
    for uid, split, lane in assignments(source):
        pool = picks[lane]
        while pool:
            row = pool.pop()
            if row["group"] in groups:
                continue
            ids = raw[row["id"]]
            x = codec.prepare(cc.encode(ids, codec.vocab))
            phrases = np.frombuffer(fingerprints(x, codec), dtype="V16").tolist()
            melody = source_screen.melody_keys(x, codec)
            if not hashes.isdisjoint(phrases) or not lines.isdisjoint(melody):
                continue
            groups.add(row["group"])
            hashes.update(phrases)
            lines.update(melody)
            yield {**row, "uid": uid, "split": split, "lane": lane}, x
            break
        else:
            raise ValueError(f"No independent {source} candidates left in {lane}")


def prepare(root, source, base, manifest, pack, reserve):
    file = root / (source + ".jsonl")
    dest = root / (source + "-key.json")
    if dest.exists():
        raise FileExistsError(dest)
    rows = aq.read(file)
    meta = json.loads(file.with_suffix(".json").read_text())
    if (
        meta["base_sha256"] != sha(base)
        or meta["reserved"] != reserve
        or meta["source"] != source
        or (pack and meta["pack_sha256"] != sha(pack / "train.npz"))
    ):
        raise ValueError("Wrong pretraining archive for the blind panel")
    songs = aq.records(source, base, manifest, pack, reserve=reserve)
    codec = score_codec()
    tok = tokenizer()
    entries = []
    audio = root / "auditions"
    audio.mkdir(exist_ok=True)
    for row, x in select(rows, source, songs, codec):
        target = audio / (row["uid"] + ".mid")
        score = tok.decode(cc.decode(x, codec.vocab).tolist())
        if score.note_num() != row["features"]["notes"]:
            raise ValueError("Audition would omit notes")
        score.dump_midi(target)
        entries.append({**row, "midi_sha256": sha(target)})
    frozen = {
        "seed": SEED,
        "code": sha(Path(__file__)),
        "measurements": sha(file),
        "songs": entries,
    }
    with dest.open("x") as f:
        json.dump(frozen, f, indent=2, allow_nan=False)
    print(
        "Selected",
        source,
        len(entries),
        "distinct complete scores",
        sha(dest),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=aq.SOURCES)
    p.add_argument("--root", type=Path, default=aq.ROOT)
    p.add_argument("--base", type=Path, default=Path("data/lakh.npz"))
    p.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    p.add_argument("--pack", type=Path)
    p.add_argument("--reserve", type=int, default=0)
    a = p.parse_args()
    prepare(a.root, a.source, a.base, a.manifest, a.pack, a.reserve)
