"""Build a small anonymous A/B panel from existing 48-bar continuations.

Run without arguments to prepare randomized takes. Listen to the numbered
MP3s before reading key.json. Save one JSON object per pair in a votes.json
array with "pick" (A, B, Tie or Unsure) and "reason". In the reason, mark
take references as {A} or {B} so they follow the randomized playback order.
Run with --reveal to make a local listening page that compares the votes.
"""

import argparse
import hashlib
import json
import secrets
import subprocess
from pathlib import Path

import numpy as np
from symusic import Score

from experiments.classical_audio import RATE, render
from experiments.classical_build import codec
from experiments.classical_evaluate import export_sample
from experiments.classical_listen import SECONDS
from experiments.classical_openings import ARMS, GIVEN, TOTAL, openings, read, tag
from experiments.classical_report import preview
from experiments.classical_trial import ROOT
from experiments.openscore import sha

DEST = ROOT / "judge-pilot"
NAMES = {
    "written": "Written score",
    "loop": "Opening repeated three times",
    "swap": "Passages 17–24 and 33–40 swapped",
    "qwen3": "Qwen3",
    "baseline": "Llama",
}


def blocks(score, c):
    bars = np.flatnonzero(score[:, 0] == c.bar)
    if len(bars) != TOTAL or bars[0] != 0:
        raise ValueError("Expected 48 bars")
    return np.split(score, bars[8::8])


def controls(score, c):
    parts = blocks(score, c)
    return {
        "written": score,
        "loop": np.concatenate(parts[:2] * 3),
        "swap": np.concatenate([parts[i] for i in (0, 1, 4, 3, 2, 5)]),
    }


def durations(score, c):
    ids = c.meter[score[:, 0]]
    return np.asarray(c.limits)[ids[ids != 0]] * SECONDS


def candidates(root, c):
    source = json.loads((root / "qwen3-openings.json").read_text())
    refs = {r["piece"]: r for r in source["pieces"]}
    if source["given"] != GIVEN:
        raise ValueError("Expected the matched opening panel")
    rows = []
    for rec, prefix, original in openings(c):
        row = refs[rec["digest"]]
        lengths = durations(original, c)
        if max(lengths) != min(lengths) or max(lengths) > 1.21:
            continue
        takes = controls(original, c)
        for arm in ARMS:
            ref = row[arm]
            if ref["end"] != "complete" or ref["bars"] != TOTAL:
                continue
            info = {"weights": source["weights"][arm], "corpus": source["corpus"]}
            path = root / ref["file"]
            if sha(path) != ref["sha256"]:
                raise ValueError("Changed take")
            raw = read(path, tag(prefix, info, rec, row["seed"]), c, prefix)
            score = c.decode(raw)
            if np.array_equal(durations(score, c), lengths):
                takes[arm] = score
        rows.append((float(lengths[0]), row, takes))
    return sorted(rows, key=lambda x: (x[0], x[1]["seed"]))


def choose(rows):
    used = set()
    # Short, constant-meter examples from distinct works, selected before hearing.
    for source, sides in [
        ("StringQuartets", ARMS),
        ("Lieder", ARMS),
        (None, ("written", "swap")),
        (None, ("written", "loop")),
        (None, ("written", "written")),
    ]:
        for _, row, takes in rows:
            if (source and row["source"] != source) or row["group"] in used:
                continue
            if not all(name in takes for name in sides):
                continue
            if sides[0] != sides[1] and np.array_equal(
                takes[sides[0]], takes[sides[1]]
            ):
                continue
            used.add(row["group"])
            yield {"seed": row["seed"], "sides": list(sides)}
            break
        else:
            raise ValueError("Too few matching examples")


def encode(samples, path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-map_metadata",
            "-1",
            "-b:a",
            "128k",
            str(path),
        ],
        input=samples.astype("<f4").tobytes(),
        check=True,
    )


def prepare(folder=DEST):
    folder.mkdir(parents=True, exist_ok=True)
    key = folder / "key.json"
    if key.exists() or (folder / "votes.json").exists():
        raise FileExistsError("Keep the existing blind draw and its votes")
    c = codec()
    rows = candidates(ROOT, c)
    pairs = list(choose(rows))
    rng = secrets.SystemRandom()
    rng.shuffle(pairs)
    for i, pair in enumerate(pairs, 1):
        rng.shuffle(pair["sides"])
        sec, row, takes = next(r for r in rows if r[1]["seed"] == pair["seed"])
        pair.update(piece=row["piece"], bar_seconds=sec, audio=[])
        samples = []
        end = TOTAL * sec + 1
        length = round(RATE * end)
        opening = np.concatenate(blocks(takes["written"], c)[:2])
        for letter, side in zip("AB", pair["sides"], strict=True):
            packed = takes[side]
            if not np.array_equal(opening, np.concatenate(blocks(packed, c)[:2])):
                raise ValueError("Unmatched score prefix")
            midi = folder / f"{i}{letter}.mid"
            export_sample(packed, c, midi)
            y = render(Score(midi), seconds=end)
            samples.append(np.pad(y, ((0, length - len(y)), (0, 0))))
        # Preserve relative dynamics and the identical opening across the pair.
        gain = 0.88 / max(np.abs(y).max() for y in samples)
        for letter, y in zip("AB", samples, strict=True):
            y[-RATE // 2 :] *= np.linspace(1, 0, RATE // 2)[:, None]
            path = folder / f"{i}{letter}.mp3"
            encode(y * gain, path)
            pair["audio"].append(sha(path))
        if pair["sides"][0] == pair["sides"][1] and len(set(pair["audio"])) != 1:
            raise ValueError("Unmatched duplicate control")
    key.write_text(json.dumps(pairs, indent=2) + "\n")
    print("Bar lengths in seconds", [pair["bar_seconds"] for pair in pairs])


def reveal(folder=DEST):
    pairs = json.loads((folder / "key.json").read_text())
    votes = json.loads((folder / "votes.json").read_text())
    data = []
    for i, (pair, vote) in enumerate(zip(pairs, votes, strict=True), 1):
        if vote["pick"] not in ("A", "B", "Tie", "Unsure") or not vote["reason"]:
            raise ValueError("Vote required before revealing")
        sec = pair["bar_seconds"]
        takes = []
        for j, letter in enumerate("AB"):
            path = folder / f"{i}{letter}.mid"
            if sha(path.with_suffix(".mp3")) != pair["audio"][j]:
                raise ValueError("Changed audio")
            media = preview(path, "", "", "", "")
            takes.append(
                {
                    "player": NAMES[pair["sides"][j]],
                    "starts": [round(n * sec, 4) for n in range(TOTAL + 1)],
                    **{k: media[k] for k in ("seconds", "voices", "mp3", "midi")},
                }
            )
        identity = hashlib.sha256("".join(pair["audio"]).encode()).hexdigest()
        data.append(
            {
                "id": i,
                "boundary": sec * GIVEN,
                "takes": takes,
                "vote": vote,
                "identity": identity,
            }
        )
        print(i, pair["seed"], *pair["sides"], "pick", vote["pick"])
    html = Path(__file__).with_name("classical_ab.html").read_text()
    contents = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (folder / "listen.html").write_text(html.replace("__EXAMPLES__", contents))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reveal", action="store_true")
    if parser.parse_args().reveal:
        reveal()
    else:
        prepare()
