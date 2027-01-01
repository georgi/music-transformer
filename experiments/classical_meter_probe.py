"""Replay a generated onset and distinguish a meter input from its sampling mask."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.classical_limits import log_onset_mass
from experiments.openscore import sha
from experiments.score_panel import checkpoint, verify
from src import classical as cl
from src import score_codec as sc
from src.score_sampling import ScoreState


@torch.inference_mode()
def probe(model, c, raw, bar, player, tick, temperature):
    """Keep the same prefix including the first attack. Change one meter field."""
    events = raw[:, sc.KIND]
    b = np.flatnonzero(events == sc.BAR)
    if not 2 <= bar <= len(b):
        raise ValueError("Need the preceding bar")
    start = b[bar - 1]
    target = np.flatnonzero(
        (events == sc.NOTE)
        & (raw[:, sc.MEASURE] == bar)
        & (raw[:, sc.PROGRAM] == player)
        & (raw[:, sc.A] == tick + 1)
    )
    if not len(target):
        raise ValueError("No matching attack")
    stop = int(target[0]) + 1
    meters = {
        "generated": int(raw[start, sc.A]),
        "previous": int(raw[b[bar - 2], sc.A]),
    }
    if len(set(meters.values())) != 2:
        raise ValueError("Target bar has no meter change")
    results = []
    for label, meter in meters.items():
        prefix = raw[:stop].copy()
        prefix[start, sc.A] = meter
        verify(prefix, c)
        state = ScoreState(c)
        for r in prefix[1:]:
            state.push(*map(int, r[:5]))
        x = torch.as_tensor(prefix, dtype=torch.long)[None]
        hidden = model.hidden(x)[0, -1]
        kinds = state.kinds()
        logits = model.event_head(hidden)[kinds].float() / temperature
        p_note = float(logits.softmax(0)[kinds.index(sc.NOTE)])
        _, positions = model.attribute_step(
            model.project(hidden), 0, torch.tensor(sc.NOTE)
        )
        for support, index in meters.items():
            end = c.limits[index]
            if not tick < end or state.pitch == state.pitch_limit:
                raise ValueError("Cannot continue the attack under both masks")
            probs = (positions[tick:end].float() / temperature).softmax(0)
            mass = float(log_onset_mass(positions, tick, end, temperature).exp())
            adjusted = logits.clone()
            adjusted[kinds.index(sc.NOTE)] += log_onset_mass(
                positions, tick, end, temperature
            )
            results.append(
                {
                    "input": label,
                    "mask": support,
                    "ticks": end,
                    "note_probability": p_note,
                    "same_tick_given_note": float(probs[0]),
                    "extend_chord": p_note * float(probs[0]),
                    "legal_fraction": mass,
                    "meter_weighted_extend": float(
                        adjusted.softmax(0)[kinds.index(sc.NOTE)] * probs[0]
                    ),
                    "most_likely_next_tick": tick + int(probs.argmax()),
                    "preferred_tick_probability": float(probs.max()),
                }
            )
    return {
        "bar": bar,
        "tick": tick,
        "rows": stop,
        "player": cl.SLOTS[player - 2][1],
        "meter": {k: cl.METERS[v - 1] for k, v in meters.items()},
        "temperature": temperature,
        "results": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bar", type=int, default=69)
    p.add_argument("--tick", type=int, default=48)
    p.add_argument("--part", default="Voice 1")
    args = p.parse_args()
    torch.set_num_threads(2)
    model, c, run, step = checkpoint(args.weights)
    meta = json.loads((args.sample.parent / "samples.json").read_text())
    if (
        run.get("corpus") != cl.SOURCE
        or meta["weights"] != sha(args.weights)
        or meta.get("part_limits")
        or meta.get("meter_mass")
    ):
        p.error("Use an unrestricted generation from the matching classical checkpoint")
    player = [name for _, name in cl.SLOTS].index(args.part) + 2
    raw = np.load(args.sample, allow_pickle=False)["score"]
    values = probe(model, c, raw, args.bar, player, args.tick, meta["temperature"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"step": step, "sample": sha(args.sample), **values}, indent=2)
        + "\n"
    )
    for r in values["results"]:
        print(r["input"], r["mask"], r["extend_chord"], r["most_likely_next_tick"])


if __name__ == "__main__":
    main()
