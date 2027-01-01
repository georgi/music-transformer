"""Can the player finish a line begun by a different instrument?

Mine validation prefixes without inspecting the next pitch. Compare the
first *written* pitch at the next attack to the source instrument's answer.
The reference might be the same instrument or a different instrument.
"""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.paired_loss import paired_bits
from experiments.score_panel import checkpoint
from src import score_codec as sc

VERSION = 1
ROLES = ("other", "same")


def played_events(raw):
    """Track actual 4/4 note times and the score rows responsible for them."""
    tracks, events = {}, defaultdict(list)
    copies = defaultdict(list)
    data = raw.tolist()
    for i, row in enumerate(data):
        if row[sc.KIND] != sc.TRACK or row[sc.A] == sc.DRUM:
            continue
        p = row[sc.A]
        root = row[sc.LINK]
        if not root:
            stop = i + 1
            while stop < len(data) and data[stop][0] == sc.NOTE:
                stop += 1
            tracks[i] = range(i + 1, stop)
        else:
            copies[root].append(i)
        for k in tracks[root or i]:
            note = data[k]
            tick = (row[sc.MEASURE] - 1) * 16 + note[sc.A] - 1
            events[p].append((tick, note[sc.B], k, (0 if root else k), i))
    return events, copies


def candidates(raw, common):
    """Match four earlier, single-pitch attacks and the next attack's timing.

    Keep a separate event line per program, including the notes played by
    exact references. The current pitch is *never* part of the match key.
    """
    if np.any(raw[raw[:, sc.KIND] == sc.BAR, sc.A] != common):
        return
    events, copies = played_events(raw)
    matched = defaultdict(list)
    for p, line in events.items():
        for j in range(4, len(line)):
            tick, _pitch, source, q, header = line[j]
            prev = line[j - 4 : j]
            if j > 4 and line[j - 5][0] == prev[0][0]:
                continue
            times = [r[0] for r in prev] + [tick]
            if tick - times[0] < 6 or any(
                not 1 <= b - a <= 8 for a, b in itertools.pairwise(times)
            ):
                continue
            if len({r[1] % 12 for r in prev}) < 3:
                continue
            key = tick % 16, tuple((tick - t, u) for t, u, *_ in prev)
            single = j + 1 == len(line) or line[j + 1][0] != tick
            # Include simultaneous doubling only if that part has already
            # played, via the same order used to serialize the training data.
            matched[key].append((tick, p, header, source, q, single))
    output = []
    for group in matched.values():
        group.sort()
        for j, (tick, pg, _, _, q, _) in enumerate(group):
            if not j or not q or tick - group[j - 1][0] < 128:
                continue
            old = [t for t in group[:j] if tick - t[0] <= 16 * sc.MAX_LAG]
            if not old or not old[-1][-1]:
                continue
            kinds = {p == pg for _, p, *_ in old}
            if len(kinds) != 1:
                continue
            time, p, header, k, explicit, _ = old[-1]
            age = (tick - time) // 16
            output.append(
                {
                    "role": "same" if p == pg else "other",
                    "query": q,
                    "source": k,
                    "lag": age,
                    "source_program": p - 2,
                    "program": pg - 2,
                    "bar": tick // 16 + 1,
                    "onset": tick % 16,
                    "single_use": bool(
                        explicit and not any(i < q for i in copies[header])
                    ),
                }
            )
    yield from sorted(output, key=lambda x: x["query"])


def select(cache, overlaps, pilot, out, *, pilot_only=False):
    with np.load(cache, allow_pickle=False) as data:
        codec = sc.ScoreCodec(json.loads(str(data["vocab"])))
        common = int(codec.meter[codec.vocab["TimeSig_4/4"]])
        songs = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
        corpus = str(data["source_sha256"])
    screen = read(pilot)["plan"]
    if screen["source_corpus"] != corpus or screen["overlap"] != sha(overlaps):
        raise ValueError("Select the same validation split and overlap exclusions")
    used = set(screen["song_ids"]["validation"])
    skip = {int(k) for k, v in read(overlaps)["8"]["records"].items() if v["matches"]}
    if pilot_only:
        used = set(range(len(songs))) - used
    examples = []
    arrays = {}
    for i, song in enumerate(songs):
        if i in used or i in skip:
            continue
        seen = set()
        for j, raw in enumerate(codec.windows(song, 8192)):
            for item in candidates(raw, common):
                role = item["role"]
                if role in seen:
                    continue
                seen.add(role)
                query = item["query"]
                key = f"{i}-{role}"
                excerpt = raw[: query + 1]
                arrays[key] = excerpt
                examples.append(
                    {
                        **item,
                        "id": key,
                        "song": i,
                        "window": j,
                        "digest": hashlib.sha256(excerpt.tobytes()).hexdigest(),
                    }
                )
            if len(seen) == 2:
                break
    if not examples:
        raise ValueError("No matching validation passages")
    manifest = {
        "version": VERSION,
        "source": corpus,
        "screen": sha(pilot),
        "eligible": len(songs) - len(used | skip),
        "examples": examples,
    }
    if pilot_only:
        manifest["pilot_only"] = True
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez_compressed(f, manifest=json.dumps(manifest), **arrays)
    print("Selected", manifest["eligible"], "eligible songs", flush=True)
    for role in ROLES:
        selected = [s for s in examples if s["role"] == role]
        print(role, len(selected), sum(s["single_use"] for s in selected), flush=True)


def pitch_probs(model, h, pg, pos):
    """The first pitch at this onset. Supplied fields stop at the position."""
    project = model.project(h)
    note = torch.tensor(sc.NOTE)
    state, _ = model.attribute_step(project, 0, note)
    position = torch.tensor(pos) + model.a_start[sc.NOTE]
    if not model.onsets:
        _, out = model.attribute_step(state, 1, position)
        return out[: sc.PITCHES].double().softmax(-1)
    # A model with a count head commits before playing. Marginalize it:
    # giving it the recorded count would expose information about the future.
    pg = torch.tensor(pg)
    size = model.onsets.predict(
        state, model.attribute(position), model.attribute(pg + model.pg), pg
    )
    n = torch.arange(1, sc.PITCHES + 1)
    mix = model.onsets(state[None], n)
    _, out = model.attribute_step(mix, 1, position.expand(len(n)))
    legal = n[None, :] <= (sc.PITCHES - n + 1)[:, None]
    p = out[:, : sc.PITCHES].double().masked_fill(~legal, -torch.inf).softmax(-1)
    return size.double().softmax(-1) @ p


@torch.inference_mode()
def measure(model, raw, item):
    i = item["query"]
    x = torch.tensor(raw[:i], dtype=torch.long)
    p = int(raw[i - 1, sc.PROGRAM])
    if p != item["program"] + 2 or p == sc.DRUM or i + 1 != len(raw):
        raise ValueError("Query is not in the announced lead part")
    h = model.hidden(x[None])[0, -1]
    probs = pitch_probs(model, h, p, item["onset"] + 1)
    target = int(raw[i, sc.B])
    source = int(raw[item["source"], sc.B])
    if not torch.isfinite(probs).all() or abs(float(probs.sum()) - 1) > 1e-6:
        raise ValueError("Invalid next-pitch probabilities")
    return {
        "bits": float(-probs[target - 1].log2()),
        "forecast": float(probs[source - 1]),
        "recorded": int(target == source),
        "brier": float((probs[source - 1] - int(target == source)) ** 2),
        "hit": int(int(probs.argmax()) + 1 == target),
    }


METRICS = ("bits", "forecast", "recorded", "brier", "hit")


def summarize(trials, base=None):
    report = {}
    for role in ROLES:
        ids = [k for k in trials if k.endswith("-" + role)]
        if not ids:
            continue
        r = {"songs": len(ids)}
        for key in METRICS:
            values = np.array([trials[k][key] for k in ids])
            r[key] = float(values.mean())
            if base is not None:
                old = np.array([base[k][key] for k in ids])
                r["change_" + key] = paired_bits(old, values, np.ones(len(ids)))
        report[role] = r
    return report


def run(weights, panel, out, baseline=None):
    torch.set_num_threads(1)
    with TemporaryDirectory() as work:
        path = weights
        if weights.suffix == ".zip":
            path = Path(work) / "pilot.pt"
            with ZipFile(weights) as z:
                if sha(weights) != read(weights.parent / "received.json")["sha256"]:
                    raise ValueError("Pilot archive changed")
                path.write_bytes(z.read("final.pt"))
        digest = sha(path)
        model, _, _, step = checkpoint(path)
    if model.profile or model.outline or model.vertical:
        raise ValueError("Only plain score models without future descriptors")
    trials = {}
    with np.load(panel, allow_pickle=False) as data:
        selection = json.loads(str(data["manifest"]))
        for j, item in enumerate(selection["examples"]):
            raw = data[item["id"]]
            if hashlib.sha256(raw.tobytes()).hexdigest() != item["digest"]:
                raise ValueError("Changed probe prefix")
            trials[item["id"]] = measure(model, raw, item)
            if (j + 1) % 32 == 0:
                print(j + 1, len(trials), flush=True)
    reference = read(baseline) if baseline else None
    if reference and reference["panel"] != sha(panel):
        raise ValueError("Mismatched paired validation songs")
    summary = summarize(trials, reference["trials"] if reference else None)
    write(
        out,
        {
            "version": VERSION,
            "weights": digest,
            "step": step,
            "panel": sha(panel),
            "against": reference["weights"] if reference else None,
            "summary": summary,
            "trials": trials,
        },
    )
    print({k: v["bits"] for k, v in summary.items()}, flush=True)


def pooled(replicates):
    """Keep the song as the unit of analysis when comparing two training seeds."""
    first = replicates[0]
    if any(
        r.keys() != first.keys()
        or any(r[k]["recorded"] != first[k]["recorded"] for k in first)
        for r in replicates[1:]
    ):
        raise ValueError("Mismatched validation trials")
    return {
        k: {m: float(np.mean([r[k][m] for r in replicates])) for m in METRICS}
        for k in first
    }


def study(selection, panel):
    """Score each pilot once. Restarting reuses verified per-song records."""
    from experiments.colab_augment import verify

    root = selection.parent
    saved = read(root / "completed.json")
    if saved["selection"] != sha(selection):
        raise ValueError("Pilot selection changed")
    config = read(selection)["plan"]
    verify(root, config, saved["results"])
    with np.load(panel, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
    if manifest["screen"] != sha(selection):
        raise ValueError("Probes do not belong to this pilot")
    ids = {x["id"] for x in manifest["examples"]}
    digest = sha(panel)
    records = defaultdict(list)
    details = {}
    for name, job in config["jobs"].items():
        path = root / name
        out = path / "answer-probe.json"
        print("Checking", name, flush=True)
        if not out.exists():
            run(path / "result.zip", panel, out)
        data = read(out)
        if (
            data["version"] != VERSION
            or data["weights"] != read(path / "validation.json")["weights_sha256"]
            or data["panel"] != digest
            or data["trials"].keys() != ids
            or data["step"] != config["design"]["train_args"]["steps"]
        ):
            raise ValueError(f"Wrong trial records for {name}")
        details[name] = summarize(data["trials"])
        records[job["arm"]].append(data["trials"])
    by_arm = {arm: pooled(r) for arm, r in records.items()}
    comparisons = {}
    for arm, trials in by_arm.items():
        report = summarize(trials, by_arm["original"])
        comparisons[arm] = report
        d = report["other"]
        diff = d["change_bits"]
        print(arm, d["bits"], diff["change"], diff["low"], diff["high"], flush=True)
    write(
        root / "answer-study.json",
        {
            "version": VERSION,
            "screen": saved["selection"],
            "panel": digest,
            "runs": details,
            "comparisons": comparisons,
        },
    )


def main():
    root = Path("data/research")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, default=root / "answer-probe.npz")
    p.add_argument("--select", action="store_true")
    p.add_argument(
        "--pilot-only",
        action="store_true",
        help="Select the complementary pilot validation songs for a separate check",
    )
    p.add_argument("--cache", type=Path, default=root / "compound.npz")
    p.add_argument("--overlaps", type=Path, default=root / "validation-overlap.json")
    p.add_argument(
        "--pilot", type=Path, default=root / "augmentation" / "selection.json"
    )
    p.add_argument("--weights", type=Path)
    p.add_argument("--against", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--study", action="store_true", help="Score all saved pilots")
    args = p.parse_args()
    if args.pilot_only and not args.select:
        p.error("--pilot-only is only used when selecting prefixes")
    if args.study:
        if args.select or args.weights or args.out or args.against:
            p.error("Run the pilot comparison separately")
        study(args.pilot, args.panel)
    elif args.select:
        select(
            args.cache,
            args.overlaps,
            args.pilot,
            args.panel,
            pilot_only=args.pilot_only,
        )
    elif args.weights and args.out:
        run(args.weights, args.panel, args.out, args.against)
    else:
        p.error("Select the probes or give weights and output")


if __name__ == "__main__":
    main()
