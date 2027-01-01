"""Build an offline blind listening test from verified classical Score generations."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
from symusic import Score

from experiments.classical_audio import render, save
from experiments.classical_build import codec
from experiments.classical_continue import GIVEN, LENGTH
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import export_sample
from experiments.classical_listen import locations
from experiments.classical_report import ensemble, preview
from experiments.classical_trial import PANELS, PLAYERS, ROOT
from experiments.openscore import sha
from src import score_codec as sc

PLAY = ("baseline", "qwen3")
LABELS = {"baseline": "Llama", "qwen3": "Qwen3"}
OPENINGS = ("StringQuartets", "Lieder", "Hauptstimme")
FREE = (101, 116)


def read(path):
    return json.loads(path.read_text())


def prefix_digest(raw):
    boundary = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[GIVEN]
    return hashlib.sha256(raw[: boundary + 1].tobytes()).hexdigest()


def take(root, player, example, digest, corpus, c):
    prefix, _ = PLAYERS[player]
    if example in OPENINGS:
        folder = root / "continuations" / player
        meta = read(folder / "samples.json")
        (row,) = [x for x in meta["pieces"] if x["source"] == example]
        source = folder / f"{example}.npz"
        length = LENGTH
    else:
        start, _, size = PANELS[48]
        folder = root / f"{prefix}-panel-48-{1 + (example - start) // size}"
        meta = read(folder / "samples.json")
        (row,) = [x for x in meta["outputs"] if x["seed"] == example]
        source = folder / f"sample-{example}.npz"
        length = 48
    if (
        meta["weights"] != digest
        or meta["corpus"] != corpus
        or meta["temperature"] != 0.95
        or meta["length"] != length
    ):
        raise ValueError(f"Different experiment in {folder}")
    with np.load(source, allow_pickle=False) as data:
        raw = data["score"]
    packed = c.decode(raw, partial=True)
    starts, _ = locations(packed, c)
    if example in OPENINGS and (
        prefix_digest(raw) != row["prefix_sha256"]
        or starts[GIVEN] != row["handoff_seconds"]
    ):
        raise ValueError("Mismatched continuation prefix")
    target = root / "qwen3-audio" / f"{player}-{example}.mid"
    parts = export_sample(packed, c, target)["parts"]
    music = Score(target)
    save(
        render(music, seconds=music.to("second").end() + 3), target.with_suffix(".mp3")
    )
    audio = preview(target, ensemble(parts), "", "", "")
    return {
        "player": LABELS[player],
        "starts": starts,
        **{k: audio[k] for k in ("title", "seconds", "voices", "mp3", "midi")},
    }, row


def build(root):
    out = root / "qwen3-audio"
    out.mkdir(exist_ok=True)
    corpus = sha(TARGET / "classical.npz")
    weights = {}
    for arm in PLAY:
        folder = root / PLAYERS[arm][1]
        weights[arm] = sha(folder / "best.pt")
        if read(folder / "completed.json")["best_sha256"] != weights[arm]:
            raise ValueError("Weights differ from the selected player")
    c = codec()
    key_path = out / "order.json"
    key = read(key_path) if key_path.exists() else {}
    examples = []
    for item in (*OPENINGS, *FREE):
        order = key.setdefault(str(item), list(PLAY[:: secrets.choice((1, -1))]))
        if sorted(order) != sorted(PLAY):
            raise ValueError("Invalid blind order")
        takes, rows = zip(
            *(take(root, k, item, weights[k], corpus, c) for k in order), strict=True
        )
        if item in OPENINGS:
            for name in ("work", "digest", "prefix_sha256", "seed", "handoff_seconds"):
                if rows[0][name] != rows[1][name]:
                    raise ValueError(f"Different openings for {item}")
        examples.append(
            {
                "id": item,
                "takes": takes,
                "work": rows[0].get("work", ""),
                "boundary": rows[0].get("handoff_seconds", 0.0),
            }
        )
        print("Rendered", item, flush=True)
    key_path.write_text(json.dumps(key, indent=2) + "\n")
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(examples, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (root / "qwen3-listen.html").write_text(template.replace("__EXAMPLES__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    build(parser.parse_args().root)
