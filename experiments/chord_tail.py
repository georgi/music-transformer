"""Reproduce the training cutoffs and price the chord intervention on fixed scores."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.note_mass import allowed, songs
from experiments.paired_loss import paired_bits
from experiments.score_panel import checkpoint
from src import score_codec as sc
from src import score_onsets as so


def cutoffs(train):
    """Smallest size covering at least 999 of every 1,000 training attacks."""
    out = []
    for i in range(128):
        counts = np.asarray(train["programs"][str(i)]["histogram"])
        if not counts.sum() or (counts < 0).any() or counts[0]:
            raise ValueError(f"Bad training counts for program {i}")
        out.append(int(np.argmax(counts.cumsum() * 1000 >= counts.sum() * 999)))
    return tuple(out)


def condition(event, positions, permitted, valid, current, extra, actual):
    """Price the sampled distribution at the actual next event.

    The probability ratio of every alternative to 'another pitch now'
    is the same. Later position, track, bar and end choices stay in
    proportion. Only that one binary outcome is needed for scoring.
    """
    event = event.masked_fill(~permitted, -torch.inf)
    pos = positions.masked_fill(~valid, -torch.inf)
    i = torch.arange(len(event))
    note = event[:, sc.NOTE]
    same = pos[i, current - 1]
    alternatives, later = event.clone(), pos.clone()
    alternatives[:, sc.NOTE] = later[i, current - 1] = -torch.inf
    shift, tick_shift = so.tail_shift(
        note, alternatives.logsumexp(1), same, later.logsumexp(1), extra
    )
    old = note + same - event.logsumexp(1) - pos.logsumexp(1)
    adjusted = event.clone()
    adjusted[:, sc.NOTE] += shift
    normalizer = adjusted.logsumexp(1) - event.logsumexp(1)
    new = old + tick_shift - normalizer
    change = normalizer - actual.double() * tick_shift
    if not torch.isfinite(change).all() or not (new <= old + 1e-8).all():
        raise ValueError("Invalid change in chord probability")
    return {
        "eligible": int(i.numel()),
        "adjusted": int((tick_shift < 0).sum()),
        "observed": int(actual.sum()),
        "initial": float(old.exp().sum()),
        "limited": float(new.exp().sum()),
        "added_bits": float(change.sum()) / math.log(2),
    }


def beat_condition(event, positions, permitted, valid, current, extra, excess, actual):
    """Cost of the beat adjustment *relative to* the existing chord sampler."""
    i = torch.arange(len(event))
    event = event.masked_fill(~permitted, -torch.inf)
    positions = positions.masked_fill(~valid, -torch.inf)
    note = event[:, sc.NOTE]
    alternatives = event.clone()
    alternatives[:, sc.NOTE] = -torch.inf
    stop = alternatives.logsumexp(1)
    same = current - 1
    apply = (extra >= 0) & valid[i, same]
    # Reconstruct the chord correction before summing the beat mass.
    if apply.any():
        ids = i[apply]
        later = positions[ids].clone()
        later[torch.arange(len(ids)), same[ids]] = -torch.inf
        es, ps = so.tail_shift(
            note[ids],
            stop[ids],
            positions[ids, same[ids]],
            later.logsumexp(1),
            extra[ids],
        )
        note[ids] += es
        positions[ids, same[ids]] += ps
    within = torch.arange(positions.size(1))[None] // 4 == same[:, None] // 4
    beat = positions.masked_fill(~within, -torch.inf).logsumexp(1)
    later = positions.masked_fill(within, -torch.inf).logsumexp(1)
    es, ps = so.tail_shift(note, stop, beat, later, excess, decay=2)
    old = note + beat - event.logsumexp(1) - positions.logsumexp(1)
    normalizer = torch.logaddexp(note + es, stop) - event.logsumexp(1)
    new = old + ps - normalizer
    change = normalizer - actual.double() * ps
    if not torch.isfinite(change).all() or not (new <= old + 1e-8).all():
        raise ValueError("Invalid change in beat probability")
    return {
        "eligible": int(i.numel()),
        "adjusted": int((ps < 0).sum()),
        "observed": int(actual.sum()),
        "initial": float(old.exp().sum()),
        "limited": float(new.exp().sum()),
        "added_bits": float(change.sum()) / math.log(2),
    }


@torch.inference_mode()
def trial(model, raw, codec, temp=0.95, *, beat=False):
    x = torch.as_tensor(raw, dtype=torch.long)
    i = torch.where((x[:-1, 0] == sc.NOTE) & (x[:-1, sc.PROGRAM] != sc.DRUM))[0]
    result = {
        "n": int(i.numel()),
        "eligible": 0,
        "adjusted": 0,
        "observed": 0,
        "initial": 0.0,
        "limited": 0.0,
        "added_bits": 0.0,
    }
    if not len(i):
        return result
    permitted, valid, _, counts = allowed(x, i, codec.limits)
    extra = counts - torch.tensor(so.LAKH_Q999)[x[i, sc.PROGRAM] - 2]
    take = (extra >= 0) & (x[i, sc.B] < sc.PITCHES)
    if beat:
        prev = x[i - 1]
        group = (x[i, sc.A] - 1) // 4
        keep = (prev[:, 0] == sc.NOTE) & ((prev[:, sc.A] - 1) // 4 == group)
        j = torch.arange(len(i))
        within = j + 1 - torch.where(keep, 0, j).cummax(0).values
        excess = within - torch.tensor(so.LAKH_BEAT_Q999)[x[i, sc.PROGRAM] - 2]
        allowed_here = (torch.arange(sc.POSITIONS)[None] // 4 == group[:, None]) & valid
        take = (excess >= 0) & allowed_here.any(1)
    if not take.any():
        return result
    i = i[take]
    h = model.hidden(x[None, : i[-1] + 1])[0, i]
    note = torch.full((len(i),), sc.NOTE)
    _, a = model.attribute_step(model.project(h), 0, note)
    current = x[i, sc.A]
    next_position = x[i + 1, sc.A]
    match = (
        (next_position - 1) // 4 == (current - 1) // 4
        if beat
        else next_position == current
    )
    same = (x[i + 1, sc.KIND] == sc.NOTE) & match
    measure = beat_condition if beat else condition
    result.update(
        measure(
            model.event_head(h).double() / temp,
            a[:, : sc.POSITIONS].double() / temp,
            permitted[take],
            valid[take],
            current,
            extra[take].double(),
            *([excess[take].double()] if beat else []),
            same,
        )
    )
    return result


def summarize(trials):
    bits = np.array([t["added_bits"] for t in trials.values()])
    n = np.array([t["n"] for t in trials.values()])
    include = n > 0
    totals = {
        k: sum(t[k] for t in trials.values()) for k in next(iter(trials.values()))
    }
    return {
        **totals,
        "songs": int(include.sum()),
        "changed_songs": sum(t["adjusted"] > 0 for t in trials.values()),
        **paired_bits(np.zeros(include.sum()), bits[include], n[include]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--generated", type=Path)
    p.add_argument("--reference", type=Path, default=root / "stack-reference.json")
    p.add_argument(
        "--beat", action="store_true", help="Price the additional four-tick constraint"
    )
    p.add_argument("--beats", type=Path, default=root / "beat-reference.json")
    p.add_argument("--cache", type=Path, default=root / "compound.npz")
    p.add_argument("--overlap", type=Path, default=root / "validation-overlap.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    source = read(args.reference)
    if cutoffs(source["panels"]["train"]) != so.LAKH_Q999:
        p.error("Embedded Lakh quantiles differ from the training split")
    if args.beat:
        beats = read(args.beats)
        if (
            beats["corpus"] != source["source"]
            or tuple(beats["train"]["q999"]) != so.LAKH_BEAT_Q999
        ):
            p.error("Four-tick cutoffs differ from the training split")
    weights = args.root / "best.pt"
    model, codec, run, step = checkpoint(weights)
    if run["digest"] != source["source"] or any(
        [model.onsets, model.profile, model.outline, model.vertical]
    ):
        p.error("Use a plain Lakh score model")
    with np.load(args.cache, allow_pickle=False) as data:
        if str(data["source_sha256"]) != run["digest"]:
            p.error("Score archive differs from the training corpus")
    records = {"recorded": {}, "generated": {}}
    for split, key, pieces in songs(
        args.root, args.cache, args.overlap, codec, 128, args.generated
    ):
        items = [trial(model, x, codec, beat=args.beat) for x in pieces]
        records[split][key] = {k: sum(t[k] for t in items) for k in items[0]}
        if len(records[split]) % 8 == 0:
            print(split, len(records[split]), flush=True)
    stats = {k: summarize(v) for k, v in records.items()}
    write(
        args.root / ("beat-tail.json" if args.beat else "chord-tail.json"),
        {
            "version": 1,
            "weights": sha(weights),
            "step": step,
            "reference": sha(args.reference),
            "cutoffs": so.LAKH_Q999,
            **(
                {"beats": sha(args.beats), "beat_cutoffs": so.LAKH_BEAT_Q999}
                if args.beat
                else {}
            ),
            "summary": stats,
            "trials": records,
        },
    )
    print(stats)


if __name__ == "__main__":
    main()
