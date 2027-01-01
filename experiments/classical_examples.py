"""Render the most detected melodic returns in each Qwen3 panel, after scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
from symusic import Score

from experiments.classical_audio import RATE, render, save
from experiments.classical_build import codec
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import export_sample
from experiments.classical_listen import SECONDS, locations
from experiments.classical_openings import GIVEN, opening_matches
from experiments.classical_trial import ROOT
from experiments.openscore import sha
from src import classical as cl
from src.score_motif import RUN, expected_events


def shifted_example(packed, c):
    """Find a transposed answer to a complete run in the supplied opening."""
    events, _, meters = expected_events(packed, c)
    bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    boundary = float(sum(c.limits[m] for m in meters[:GIVEN]) * SECONDS)
    for part, j, i, change in opening_matches(events, bars):
        if not change:
            continue
        mask = events[:, 1] == part
        line, pos = events[mask], bars[mask]
        a, b = line[j : j + RUN], line[i : i + RUN]
        if not np.array_equal(a[:, 2] + change, b[:, 2]) or not np.array_equal(
            np.diff(a[:, 0]), np.diff(b[:, 0])
        ):
            raise ValueError("Mismatched transposition")
        return {
            "part": cl.SLOTS[part][1],
            "source": int(pos[j]) + 1,
            "target": int(pos[i]) + 1,
            "shift": change,
            "from": a[:, 2].tolist(),
            "to": b[:, 2].tolist(),
            "spacing": np.diff(a[:, 0]).tolist(),
            "times": [float(x[0, 0] * SECONDS) for x in (a, b)],
            "seconds": float((a[-1, 0] - a[0, 0]) * SECONDS),
            "handoff": boundary,
        }
    raise ValueError("Missing transposed answer")


def excerpt(y, hit):
    gap = np.zeros((RATE, 2), dtype=np.float32)
    clips = []
    for t, lower, upper in zip(
        hit["times"], (0, hit["handoff"]), (hit["handoff"], len(y) / RATE), strict=True
    ):
        start = round(RATE * max(lower, t - 0.3))
        end = min(
            start + round(RATE * max(4.0, hit["seconds"] + 1.5)), round(RATE * upper)
        )
        if not start <= RATE * t + 0.5 or end <= RATE * (t + hit["seconds"]):
            raise ValueError("An onset would be missing from the clip")
        x = y[start:end].copy()
        x[:480] *= np.linspace(0, 1, 480)[:, None]
        fade = min(3500, max(1, end - round(RATE * (t + hit["seconds"]))))
        x[-fade:] *= np.linspace(1, 0, fade)[:, None]
        clips.append(x)
    return np.concatenate([clips[0], gap, clips[1]]), len(clips[0]) / RATE + 1


def opening_examples(root):
    c = codec()
    out = root / "qwen3-audio"
    out.mkdir(exist_ok=True)
    panel = json.loads((root / "qwen3-openings.json").read_text())
    records = {
        r["digest"]: r
        for r in map(json.loads, (TARGET / "manifest.jsonl").read_text().splitlines())
    }
    for row in panel["pieces"]:
        part = row["qwen3"]
        if not part["shifted"]:
            continue
        path = root / part["file"]
        if sha(path) != part["sha256"]:
            raise ValueError("Changed opening")
        with np.load(path, allow_pickle=False) as data:
            packed = c.decode(data["score"], partial=True)
        hit = shifted_example(packed, c)
        name = out / f"theme-{row['seed']}"
        record = records[row["piece"]]
        info = {
            "seed": row["seed"],
            "work": record["work"],
            "movement": record["movement"],
            "sha256": part["sha256"],
            "weights": panel["weights"]["qwen3"],
            **hit,
        }
        export_sample(packed, c, name.with_suffix(".mid"))
        score = Score(name.with_suffix(".mid"))
        clip, info["second_clip"] = excerpt(
            render(score, seconds=score.to("second").end() + 3), hit
        )
        save(clip, name.with_suffix(".mp3"))
        score.tracks = [t for t in score.tracks if t.name == hit["part"]]
        if len(score.tracks) != 1:
            raise ValueError("Ambiguous player")
        solo, _ = excerpt(render(score, seconds=score.to("second").end() + 3), hit)
        save(solo, out / f"{name.name}-solo.mp3")
        name.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(name.name, hit["part"], hit["shift"], flush=True)


def prepare(root):
    c = codec()
    panels = json.loads((root / "qwen3-trial.json").read_text())
    out = root / "qwen3-audio"
    out.mkdir(exist_ok=True)
    for length, panel in panels["panels"].items():
        pick = max(panel["pieces"]["qwen3"], key=lambda x: x["return_bars"])
        path = root / pick["file"]
        if sha(path) != pick["sha256"]:
            raise ValueError("samples changed")
        with np.load(path, allow_pickle=False) as data:
            raw = data["score"]
        packed = c.decode(raw, partial=True)
        _, hits = locations(packed, c)
        if [x["target"] for x in hits] != pick["return_at"]:
            raise ValueError("different motif markers")
        dest = out / ("qwen3-" + str(pick["id"]))
        info = export_sample(packed, c, dest.with_suffix(".mid"))
        notes = {
            "seed": pick["id"],
            "length": int(length),
            "weights": panels["weights"]["qwen3"],
            "file": pick["file"],
            "sha256": pick["sha256"],
            "parts": info["parts"],
            "hits": hits,
        }
        dest.with_suffix(".json").write_text(json.dumps(notes, indent=2) + "\n")
        print(length, pick["id"], len(hits), hits[:1], flush=True)
        music = Score(dest.with_suffix(".mid"))
        y = render(music, seconds=music.to("second").end() + 3)
        if hits:
            hit = max(hits, key=lambda h: h["target"] - h["source"])
            clips = []
            for t in hit["at"]:
                start = max(0, round(RATE * (t - 0.6)))
                x = y[start : start + 7 * RATE].copy()
                x[:640] *= np.linspace(0, 1, 640)[:, None]
                x[-640:] *= np.linspace(1, 0, 640)[:, None]
                clips.append(x)
            save(
                np.concatenate(
                    [clips[0], np.zeros((RATE, 2), dtype=np.float32), clips[1]]
                ),
                out / ("return-" + str(pick["id"]) + ".mp3"),
            )
            print("clip", pick["id"], hit, flush=True)
        save(y, dest.with_suffix(".mp3"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--openings",
        action="store_true",
        help="Render all transposed answers in the paired opening study",
    )
    args = parser.parse_args()
    (opening_examples if args.openings else prepare)(args.root)
