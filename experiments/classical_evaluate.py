"""Measure the selected checkpoint on unseen works and generate complete MIDI samples."""

import argparse
import itertools
import json
import math
from collections import Counter
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.classical_dataset import TARGET, fingerprints, midi_bytes
from experiments.classical_limits import (
    LimitedSampler,
    MeterSampler,
    observe,
    verify_limits,
)
from experiments.openscore import sha
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import checkpoint, verify
from src import classical as cl
from src import compound_codec as cc
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler, ScoreState

ENSEMBLES = {
    "string-quartet": ("Violin 1", "Violin 2", "Viola 1", "Cello 1"),
    "voice-piano": ("Piano 1", "Voice 1"),
    "choir": tuple(f"Choir {i}" for i in range(1, 5)),
    "solo-piano": ("Piano 1",),
}
FIRST_METERS = tuple(f"{a}/{b}" for a, b in cl.METERS)


def ensemble_prefix(c, length, ensemble, first_meter):
    """Prime the header through the first meter. All notes remain unsampled."""
    if length is None or not 1 <= length <= sc.MAX_BARS:
        raise ValueError("A supplied ensemble needs a valid score length")
    if ensemble not in ENSEMBLES or first_meter not in FIRST_METERS:
        raise ValueError("Unknown classical ensemble or meter")
    programs = {name: i for i, (_, name) in enumerate(cl.SLOTS, 2)}
    state = ScoreState(c)
    state.push(sc.PLAN, length)
    for pg in sorted(programs[name] for name in ENSEMBLES[ensemble]):
        state.push(sc.DECLARE, pg)
    meter = int(c.meter[c.vocab["TimeSig_" + first_meter]])
    state.push(sc.BAR, meter)
    return np.asarray(state.rows, dtype=np.int16)


def primed_samples(model, c, seeds, policy, factory, prefix, limit):
    """Generate one stream at a time without retaining previous KV caches."""
    for seed in seeds:
        sampler = factory(model, c, seed, policy).prime(prefix)
        raw = sampler.generate(limit)
        sampler.cache = None
        yield raw, sampler, None


def load(path, root):
    model, codec, run, step = checkpoint(path)
    summary = json.loads((root / "summary.json").read_text())
    if (
        run.get("corpus") != cl.SOURCE
        or codec.vocab != cl.vocabulary()
        or run["digest"] != summary["sha256"]
        or sha(root / "classical.npz") != run["digest"]
        or sha(root / "manifest.jsonl") != summary["manifest_sha256"]
    ):
        raise ValueError("Mismatched weights, vocabulary, source or manifest")
    return (
        model,
        codec,
        {
            "step": step,
            "weights": sha(path),
            "corpus": run["digest"],
            "parameters": sum(p.numel() for p in model.parameters()),
        },
    )


def songs(root, codec, split):
    selected = [
        r
        for r in map(json.loads, (root / "manifest.jsonl").read_text().splitlines())
        if r["split"] == split
    ]
    with np.load(root / "classical.npz", allow_pickle=False) as data:
        items = np.split(data[split], data[split + "_lengths"].cumsum()[:-1])
    for r, ids in zip(selected, items, strict=True):
        if r["tokens"] != len(ids):
            raise ValueError("Manifest length mismatch")
        yield r, cc.encode(ids, codec.vocab)


@torch.inference_mode()
def measure(model, codec, root, split, device, *, collect=None):
    model = model.to(device)
    aggregates = {}
    start = monotonic()
    for i, (r, packed) in enumerate(songs(root, codec, split), 1):
        loss = np.zeros(5)
        notes = targets = windows = 0
        for window, section in codec.sections(packed, model.context):
            windows += 1
            x = torch.as_tensor(window, dtype=torch.long, device=device)[None]
            states = model.hidden(x[:, :-1])
            bits = torch.stack(
                list(model.losses(states, x[:, 1:]))
            ).cpu().double().numpy() / math.log(2)
            loss += bits
            if collect is not None:
                collect(r, section, window, states, bits)
            targets += len(window) - 1
            notes += int(window[:, sc.COUNT].sum())
        if (notes, targets, windows) != (
            r["notes"],
            r["targets"],
            r["windows"],
        ) or not np.isfinite(loss).all():
            raise ValueError("Inconsistent evaluation for " + r["digest"])
        for group in ("all", r["source"]):
            a = aggregates.setdefault(group, np.zeros(9))
            a += np.r_[1, notes, targets, windows, loss]
        if i % 10 == 0:
            print(split, i, round(monotonic() - start, 1), "s", flush=True)
    stats = {}
    for group, a in aggregates.items():
        fields = a[4:] / a[1]
        stats[group] = {
            "songs": int(a[0]),
            "notes": int(a[1]),
            "targets": int(a[2]),
            "windows": int(a[3]),
            "bits_per_note": float(fields.sum()),
            "bits_per_target": float(a[4:].sum() / a[2]),
            "fields": dict(
                zip(
                    (
                        "event",
                        "part_or_position",
                        "lag_or_pitch",
                        "velocity",
                        "duration",
                    ),
                    fields.tolist(),
                    strict=True,
                )
            ),
        }
    return stats


def memory_probe(model, codec, root, device):
    """Test access to older music on the same four bars of each eligible opening."""
    from experiments.score_history import excerpt, summarize, trial

    model = model.to(device)
    probes = {}
    for r, packed in songs(root, codec, "validation"):
        block = next(codec.windows(packed, model.context))
        target = excerpt(block, start=65, length=4, minimum=24)
        if target is None:
            continue
        measurement = trial(model, *target)
        measurement.update(group=r["group"], source=r["source"])
        probes[r["digest"]] = measurement
        if len(probes) % 5 == 0:
            print("Memory probe", len(probes), flush=True)
    if not probes:
        raise ValueError("No suitable classical validation openings")
    return {"start": 65, "bars": 4, "pieces": probes, "summary": summarize(probes)}


def musical_stats(packed, codec):
    """Report exact repeated complete bars and the most common nonempty bar."""
    bars = np.flatnonzero(packed[:, 0] == codec.bar)
    musical = [
        bar.tobytes()
        for bar in np.split(packed, bars[1:])
        if (bar[:, 0] == codec.note).any()
    ]
    counts = Counter(musical)
    return {
        "bars": len(bars),
        "active": len(musical),
        "unique": len(counts),
        "most_common": max(counts.values(), default=0),
        "adjacent": sum(x == y for x, y in itertools.pairwise(musical)),
        "notes": int((packed[:, 0] == codec.note).sum()),
    }


def release_retriggers(score):
    """Release a key at its next attack in this part, leaving other players alone."""
    changed = 0
    for track in score.tracks:
        last = {}
        for note in track.notes:
            prev = last.get(note.pitch)
            if prev is not None and prev.end > note.time:
                if prev.time >= note.time:
                    raise ValueError("Unordered or duplicate attack in a part")
                prev.duration = note.time - prev.time
                changed += 1
            last[note.pitch] = note
    return changed


def export_sample(expanded, codec, path):
    from symusic import Score

    played = cl.midi(expanded, codec)
    trims = release_retriggers(played)
    blob = midi_bytes(played)
    decoded = Score.from_midi(blob)
    if decoded.note_num() != played.note_num() or release_retriggers(decoded):
        raise ValueError("Damaged MIDI after release correction")
    path.write_bytes(blob)
    return {"release_trims": trims, "parts": [t.name for t in played.tracks]}


def sample_index(root, codec, part_limits=False):
    """Build the training phrase index once when sampling multiple batches."""
    train_phrases = set()
    bounds = {}
    for _, packed in songs(root, codec, "train"):
        train_phrases.update(fingerprints(packed)[1])
        if part_limits:
            observe(packed, codec, bounds)
    return train_phrases, bounds


def generate(
    model,
    codec,
    root,
    out,
    seeds,
    length,
    temperature,
    device,
    limit,
    *,
    part_limits=False,
    meter_mass=False,
    index=None,
    ensemble=None,
    first_meter=None,
):
    if first_meter and not ensemble:
        raise ValueError("The opening meter requires an ensemble")
    if ensemble:
        first_meter = first_meter or "4/4"
        prefix = ensemble_prefix(codec, length, ensemble, first_meter)
    train_phrases, bounds = (
        index if index is not None else sample_index(root, codec, part_limits)
    )
    if bool(bounds) != part_limits:
        raise ValueError("Sampling bounds differ from the requested policy")
    policy = Policy(length=length, temperature=temperature)
    factory = ScoreSampler
    if part_limits:
        factory = partial(LimitedSampler, stats=bounds, meter_mass=meter_mass)
    elif meter_mass:
        factory = partial(MeterSampler, meter_mass=True)
    if ensemble:
        results = primed_samples(
            model.to(device), codec, seeds, policy, factory, prefix, limit
        )
    else:
        decoder = BatchedDecoder(model.cpu(), codec, device)
        results = decoder.generate(
            seeds, policy, limit or model.context, trace=False, sampler=factory
        )
    report = []
    for seed, (raw, sampler, _) in zip(seeds, results, strict=True):
        verify(raw, codec)
        ended = int(raw[-1, 0])
        entry = {
            "seed": seed,
            "rows": len(raw),
            "end": {sc.EOS: "complete", sc.MORE: "continuation"}.get(
                ended, "context_limit"
            ),
            "plan": int(raw[1, sc.A]),
        }
        file = out / f"sample-{seed}.mid"
        np.savez_compressed(file.with_suffix(".npz"), score=raw)
        expanded = codec.decode(raw, partial=True)
        if part_limits:
            verify_limits(expanded, codec, bounds)
            entry.update(
                first_change=sampler.first_change, redraws=dict(sampler.rejections)
            )
        if (expanded[:, 0] == codec.note).any():
            info = musical_stats(expanded, codec)
            if info["notes"] != raw[:, sc.COUNT].sum():
                raise RuntimeError("Reference expansion differs")
            _, phrases = fingerprints(expanded)
            entry.update(
                **info,
                **export_sample(expanded, codec, file),
                midi=file.name,
                exact_training_phrases=len(train_phrases.intersection(phrases)),
                phrases=len(phrases),
                referenced_notes=int(
                    (raw[raw[:, sc.KIND] == sc.TRACK, sc.COUNT]).sum()
                ),
            )
        report.append(entry)
        print(json.dumps(entry), flush=True)
    return {
        "temperature": temperature,
        "length": length,
        "outputs": report,
        "part_limits": bounds or None,
        "meter_mass": meter_mass,
        **({"ensemble": ensemble, "first_meter": first_meter} if ensemble else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=TARGET)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--evaluate", choices=("validation", "test"))
    parser.add_argument(
        "--history",
        action="store_true",
        help="Intervene on attention to earlier validation bars",
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--meter-mass",
        action="store_true",
        help="Discount new notes if their predicted onset lies outside the bar",
    )
    parser.add_argument(
        "--part-limits",
        action="store_true",
        help="Constrain pitch and simultaneous attacks to observed training ranges",
    )
    parser.add_argument("--length", type=int)
    parser.add_argument(
        "--ensemble",
        choices=tuple(ENSEMBLES),
        help="Supply the instrument list without supplying any notes",
    )
    parser.add_argument(
        "--first-meter",
        choices=FIRST_METERS,
        help="Initial time signature for --ensemble (default 4/4)",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--temperature", type=float, default=0.95)
    args = parser.parse_args()
    if not (args.evaluate or args.seeds or args.history):
        parser.error("Choose --evaluate, --history or --seeds")
    if args.first_meter and not args.ensemble:
        parser.error("--first-meter needs --ensemble")
    if args.ensemble and (
        not args.seeds or not args.length or not 1 <= args.length <= sc.MAX_BARS
    ):
        parser.error(
            f"--ensemble needs --seeds and --length between 1 and {sc.MAX_BARS}"
        )
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    model, codec, meta = load(args.weights, args.data)
    print(meta, flush=True)
    if args.evaluate:
        stats = measure(model, codec, args.data, args.evaluate, args.device)
        print(stats["all"], flush=True)
        (args.out / (args.evaluate + ".json")).write_text(
            json.dumps({**meta, "results": stats}, indent=2) + "\n"
        )
    if args.history:
        probe = memory_probe(model, codec, args.data, args.device)
        (args.out / "history.json").write_text(
            json.dumps({**meta, **probe}, indent=2, allow_nan=False) + "\n"
        )
        print(
            "Memory probe",
            len(probe["pieces"]),
            probe["summary"]["attention_16"]["delta"]["bpn"],
            flush=True,
        )
    if args.seeds:
        result = generate(
            model,
            codec,
            args.data,
            args.out,
            args.seeds,
            args.length,
            args.temperature,
            args.device,
            args.limit,
            part_limits=args.part_limits,
            meter_mass=args.meter_mass,
            ensemble=args.ensemble,
            first_meter=args.first_meter,
        )
        (args.out / "samples.json").write_text(
            json.dumps({**meta, **result}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
