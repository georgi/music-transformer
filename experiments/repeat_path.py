"""Split the repeat-sign effect between the lag, old note summary and compression."""

import argparse
import hashlib
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.expansion import choose, masks, metrics
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from src import score_codec as sc
from src.score_expansion import expand
from src.score_sampling import Policy

SWITCHES = {1: "lag", 2: "pool", 4: "short"}


def name(key):
    return "+".join(label for bit, label in SWITCHES.items() if key & bit) or "written"


def paths(model, x, selected):
    """Intervene on actual activations, prior to BarMemory and the backbone."""
    y, pos = expand(x, selected)
    orig, alt = (torch.tensor(r[None], dtype=torch.long) for r in (x, y))
    xi = np.flatnonzero(selected)
    yi = pos[xi]
    original, written = model.embed(orig), model.embed(alt)
    pooled, explicit = model.parts(original, orig), model.parts(written, alt)
    sign, fresh = original[:, xi], written[:, yi]
    with_notes = pooled[:, xi]
    readout = with_notes - sign
    for bit, states, rows, offsets in (
        (0, explicit, alt, yi),
        (4, pooled, orig, xi),
    ):
        for i, patch in enumerate((fresh, sign, fresh + readout, with_notes)):
            features = states.clone()
            features[:, offsets] = patch
            if model.form:
                features = model.form(features, rows[..., sc.KIND])
            yield bit + i, rows, features


@torch.inference_mode()
def trial(model, codec, raw):
    controls, query = masks(raw)
    end = int(np.flatnonzero(query)[0])
    target = torch.tensor(raw[: end + 1], dtype=torch.long)
    _, allowed = alternatives(target, codec, True)
    label = target[-1:, sc.B] - sc.NEW
    result = {}
    for key, rows, activated in paths(model, raw[:end], controls["pitched"][:end]):
        h = model.decode_embeddings(activated, rows).last_hidden_state[0, -1:]
        probs = reference_probs(
            model, h, target[-1:], allowed[-1:], Policy(temperature=1)
        )
        result[name(key)] = metrics(probs, label)
    return result


def credit(outcomes, field):
    """Average over all orders of adding the three signals to the written version."""
    totals = dict.fromkeys(SWITCHES.values(), 0.0)
    for order in permutations(SWITCHES):
        used = 0
        for bit in order:
            diff = outcomes[name(used | bit)][field] - outcomes[name(used)][field]
            totals[SWITCHES[bit]] += diff / 6
            used |= bit
    return totals


def summarize(trials):
    report = {}
    for field in ("reuse", "distant", "bits", "brier"):
        zero = {k: dict.fromkeys(SWITCHES.values(), 0.0) for k in trials}
        effects = {k: credit(t, field) for k, t in trials.items()}
        report[field] = {
            "means": {
                name(bit): float(
                    np.mean([t[name(bit)][field] for t in trials.values()])
                )
                for bit in range(8)
            },
            "effects": {
                k: bootstrap_delta(zero, effects, k) for k in SWITCHES.values()
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="Directory of the expansion panel")
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--audit", type=Path, default=root / "augmentation-overlap.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.out or args.root
    ref = out / "expansion.json"
    prior = read(ref)
    weights = args.root / "best.pt"
    if sha(weights) != prior["weights"] or sha(args.audit) != prior["audit"]:
        raise ValueError("Use the prior probe on the same weights and held-out panel")
    model, codec, spec, _ = checkpoint(weights)
    if not model.parts or model.outline or model.rotary != "token":
        raise ValueError("Requires the ordinary Score part memory and token positions")
    trials = {}
    err = 0
    for k, raw in choose(
        args.cache,
        args.audit,
        codec,
        spec,
        model.context,
        len(prior["trials"]),
        skip=prior.get("skip", 0),
    ):
        old = prior["trials"][k]
        if hashlib.sha256(raw.tobytes()).hexdigest() != old["digest"]:
            raise ValueError("Changed music")
        preds = trial(model, codec, raw)
        for bit, target in ((0, "pitched"), (7, "original")):
            for key, p in old["predictions"][target]["first"].items():
                err = max(err, abs(preds[name(bit)][key] - p))
        if err > 0.0001:
            raise ValueError(
                f"{k} endpoints did not reproduce the original probe: {err}"
            )
        trials[k] = preds
        if len(trials) % 4 == 0:
            print(len(trials), err, flush=True)
    report = summarize(trials)
    write(
        out / "repeat-path.json",
        {
            "version": 1,
            "probe": sha(ref),
            "weights": prior["weights"],
            "trials": trials,
            "max_error": err,
            "summary": report,
        },
    )
    print(report["reuse"])


if __name__ == "__main__":
    main()
