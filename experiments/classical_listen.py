"""Blind, paired listening and offline report for the motif pretraining trial.

Use --prepare 101 116 to render the fixed pairs while sampling continues.
Use --prepare-selected once the trial is complete. Omit both to build the page.
The key is drawn once per pair and stored separately from the listening files.
"""

import argparse
import json
import secrets
from pathlib import Path

import numpy as np
from symusic import Score

from experiments.classical_audio import render, save
from experiments.classical_build import codec
from experiments.classical_dataset import midi_bytes
from experiments.classical_evaluate import release_retriggers
from experiments.classical_report import ensemble, preview
from experiments.classical_similarity import chroma, similarity
from experiments.classical_trial import ARMS, PANELS, ROOT
from experiments.openscore import sha
from src import classical as cl
from src.score_motif import RUN, expected_events, lines, matches, sequences

FIXED = (101, 116)
PREFIX = {arm: prefix for arm, (prefix, _) in ARMS.items()}
SECONDS = 0.6 / cl.TPQ  # Classical MIDI export uses 100 quarter notes per minute.


def read(path):
    return json.loads(path.read_text())


def selections(panel):
    """Two fixed seeds, two planned categories, then a shared-hit illustration.

    Both arms enter symmetrically. If no qualifying piece exists, omit the pair.
    """
    selected = dict.fromkeys(FIXED, "Fixed seed")
    members = panel["pieces"]
    for field, reason in (
        ("any_shift", "First available pair with a transposed return"),
        ("any_fresh", "First remaining pair with a return without a recent cue"),
    ):
        for a, b in zip(members["baseline"], members["motif"], strict=True):
            if a["id"] != b["id"]:
                raise ValueError("Unpaired listening set")
            if a["id"] not in selected and (a[field] or b[field]):
                selected[a["id"]] = reason
                break
    # Added after scoring to make both jump buttons available in one pair.
    # Keep this illustration separate from the planned blind preferences.
    for a, b in zip(members["baseline"], members["motif"], strict=True):
        if a["id"] not in selected and a.get("any_return") and b.get("any_return"):
            selected[a["id"]] = "Added after scoring to hear a return in both takes"
            break
    return selected


def locations(packed, c):
    """Find the exact first attacks of example motifs, including meter changes."""
    events, _, meters = expected_events(packed, c)
    starts = np.r_[0, np.cumsum(np.asarray(c.limits)[meters])] * SECONDS
    bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    _, hits, shifts, _ = matches(events, bars, len(meters))
    examples = {}
    for slot, line in zip(np.unique(events[:, 1]), lines(events, bars), strict=True):
        bar, pitch, _, _ = line
        times = events[events[:, 1] == slot, 0] * SECONDS
        index = (np.arange(len(bar)), *line[1:])
        prior = {}
        for i, key in sequences(index, RUN):
            t = int(bar[i])
            sources = shifts[t] if shifts[t].any() else hits[t]
            for j in reversed(prior.get(key, [])):
                s = int(bar[j])
                if not sources[s] or bar[j + RUN - 1] >= t:
                    continue
                change = int(pitch[i]) - int(pitch[j])
                if shifts[t].any() and not change:
                    continue
                examples.setdefault(
                    t,
                    {
                        "part": cl.SLOTS[slot][1],
                        "source": s + 1,
                        "target": t + 1,
                        "at": [float(times[j]), float(times[i])],
                        "shift": change,
                    },
                )
                break
            prior.setdefault(key, []).append(i)
    if sorted(examples) != np.flatnonzero(hits.any(1)).tolist():
        raise ValueError("Could not locate each detected motif")
    return starts.tolist(), [examples[i] for i in sorted(examples)]


def prepare(root, seeds, panel=None, *, report=False):
    folder = root / "motif-audio"
    folder.mkdir(exist_ok=True)
    key_path = folder / "key.json"
    key = read(key_path) if key_path.is_file() else {}
    c = codec()
    pairs = []
    start, n, size = PANELS[48]
    for seed in seeds:
        if not start <= seed < start + n:
            raise ValueError("Listening pair must be from the 48-bar panel")
        if str(seed) not in key:
            arms = list(PREFIX)
            secrets.SystemRandom().shuffle(arms)
            key[str(seed)] = arms
            key_path.write_text(json.dumps(key, indent=2) + "\n")
        if sorted(key[str(seed)]) != sorted(PREFIX):
            raise ValueError("Invalid pair key")
        clips = []
        for side, arm in zip("ab", key[str(seed)], strict=True):
            batch = root / f"{PREFIX[arm]}-panel-48-{1 + (seed - start) // size}"
            raw = batch / f"sample-{seed}.npz"
            if panel:
                row = panel["pieces"][arm][seed - start]
                if (row["id"], row["sha256"]) != (seed, sha(raw)):
                    raise ValueError("Listening score differs from measured score")
            with np.load(raw, allow_pickle=False) as data:
                packed = c.decode(data["score"], partial=True)
            played = cl.midi(packed, c)
            release_retriggers(played)
            midi = raw.with_suffix(".mid").read_bytes()
            if midi_bytes(played) != midi:
                raise ValueError("Listening MIDI differs from player output")
            path = folder / f"seed-{seed}-{side}.mid"
            mp3 = path.with_suffix(".mp3")
            if path.exists() and path.read_bytes() != midi:
                raise ValueError("New samples require a fresh blind listening folder")
            if not mp3.is_file() or not path.is_file():
                path.write_bytes(midi)
                score = Score(path)
                save(render(score, seconds=score.to("second").end() + 2), mp3)
            if report:
                clip = preview(path, "", "", "Model", "")
                starts, returns = locations(packed, c)
                if [r["target"] for r in returns] != row["return_at"]:
                    raise ValueError("Listening marks differ from analysis")
                clips.append(
                    dict(
                        clip,
                        ensemble=ensemble([name for name, _ in clip["voices"]]),
                        arm=arm,
                        starts=starts,
                        returns=returns,
                        matrix=similarity(chroma(packed, c), matrix=True),
                    )
                )
        print(f"Seed {seed} ready", flush=True)
        if report:
            pairs.append({"seed": seed, "reason": seeds[seed], "clips": clips})
    return pairs


def build(root, prepare_only=False, replication=None):
    trial = read(root / "motif-trial.json")
    panel = trial["panels"]["48"]
    pairs = prepare(root, selections(panel), panel, report=not prepare_only)
    if prepare_only:
        return
    results = read(root / "motif-comparison.json")
    if (trial["corpus"], trial["weights"]) != (results["corpus"], results["weights"]):
        raise ValueError("Mismatched experiment")
    if replication is not None:
        repeat = read(replication)
        if repeat["corpus"] != trial["corpus"] or set(repeat["weights"].values()) & set(
            trial["weights"].values()
        ):
            raise ValueError("Expected independent training runs on the same scores")
        results["replication"] = repeat["panels"]["48"]
    data = {"pairs": pairs, "results": results}
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    html = template.replace("__DATA__", payload.replace("<", "\\u003c"))
    (root / "motif-study.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--replication", type=Path, help="Optional second paired report"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=int, nargs="+")
    mode.add_argument("--prepare-selected", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.prepare)
    else:
        build(args.root, args.prepare_selected, args.replication)
