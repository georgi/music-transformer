"""Replay whole continuations with the recorded drummer or first pitched choice.

All branches use the recorded meter and order of entrances, sampling the notes
of each new part. A recorded reference names a previous bar of the *generated*
continuation. Later pitched choices, the primary readout, are always sampled.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.panel import register
from experiments.rollout import Arranged
from experiments.score_panel import SAMPLER, checkpoint, verify
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from experiments.study import snapshot
from src import score_codec as sc
from src.score_sampling import Policy, latest_lags

INTERVENTIONS = ("drums", "first", "both")
MODES = ("recorded", "notes", "choices", *INTERVENTIONS)
ROLES = ("drums", "first", "later")
OUTCOMES = ("far_mass", "far", "mass", "use")


class Supplied(Arranged):
    def setup(self, suffix, mode):
        if mode not in (*INTERVENTIONS, "choices"):
            raise ValueError(mode)
        self.fixed_roles = {mode} if mode != "both" else {"drums", "first"}
        self.supplied = 0
        self.remapped = 0
        return self.set_headers(suffix, fix_choices=False)

    def draw(self, scores, allowed, *, kind=None, field=0, program=None, shift=None):
        # Consume the original draw before intervening. The RNG stream can
        # diverge after different choices change the number of future draws.
        sampled = super().draw(
            scores, allowed, kind=kind, field=field, program=program, shift=shift
        )
        if kind != sc.TRACK or field != sc.B:
            return sampled
        s = self.state
        role = (
            "drums"
            if program == sc.DRUM
            else ("first" if s.program <= sc.DRUM else "later")
        )
        if role not in self.fixed_roles:
            return sampled
        if self.header[sc.A] != program:
            raise ValueError("Reference assigned to the wrong instrument")
        self.supplied += 1
        lag = self.header[sc.B] - sc.NEW
        if self.header[sc.B] in allowed:
            return self.header[sc.B]
        name = latest_lags(s.history, s.bar, program, s.meter)[lag]
        if not 0 < name < lag or name + sc.NEW not in allowed:
            raise ValueError("No equivalent recent name for a supplied part")
        self.remapped += 1
        return name + sc.NEW


def clip_indices(rows, start, horizon):
    bars = np.flatnonzero(rows[:, sc.KIND] == sc.BAR)
    if (
        start < 1
        or horizon < 1
        or len(bars) != start + horizon
        or bars[-1] != len(rows) - 1
    ):
        raise ValueError("Expected the original rollout through its closing bar token")
    return int(bars[start - 1]) + 1


@torch.inference_mode()
def generate(model, codec, rows, at, mode, seed, policy):
    sampler = Supplied(model, codec, seed, policy).setup(rows[at:], mode)
    sampler.prime(rows[:at])
    stop = int(rows[-1, sc.MEASURE])
    while sampler.state.bar < stop and len(sampler.state.rows) < model.context:
        sampler.advance()
    return np.asarray(sampler.state.rows, dtype=rows.dtype), {
        "supplied": sampler.supplied,
        "remapped": sampler.remapped,
    }


def roles(rows, start):
    headers = rows[rows[:, sc.KIND] == sc.TRACK]
    drums = headers[:, sc.A] == sc.DRUM
    first = np.zeros(len(headers), dtype=bool)
    pitched = np.flatnonzero(~drums)
    _, indices = np.unique(headers[pitched, sc.MEASURE], return_index=True)
    first[pitched[indices]] = True
    selected = headers[:, sc.MEASURE] >= start
    return {
        k: selected & mask
        for k, mask in zip(ROLES, (drums, first, ~(first | drums)), strict=True)
    }


def aligned(original, rows, at):
    def headers(score):
        return score[np.isin(score[:, sc.KIND], (sc.BAR, sc.TRACK))][
            :, [sc.KIND, sc.A, sc.MEASURE]
        ]

    expected, actual = headers(original), headers(rows)
    if not np.array_equal(rows[:at], original[:at]) or not np.array_equal(
        expected[: len(actual)], actual
    ):
        raise ValueError("The opening, meter or entrances have changed")
    return len(actual) == len(expected)


@torch.inference_mode()
def measure(model, codec, rows, original, at, policy):
    verify(rows, codec)
    if not aligned(original, rows, at):
        return {"complete": False}
    x = torch.tensor(rows, dtype=torch.long)
    _, legal = alternatives(x, codec, True)
    lag = x[x[:, sc.KIND] == sc.TRACK, sc.B] - sc.NEW
    if not lag.numel():
        return {
            "complete": True,
            **{k: {"n": 0, **dict.fromkeys(OUTCOMES)} for k in ROLES},
        }
    hidden = model.hidden(x[None, :-1])[0]
    p = reference_probs(model, hidden, x[1:], legal, policy)
    mass = {
        "far_mass": p[:, 8:].sum(-1),
        "far": (lag >= 8).float(),
        "mass": p[:, 1:].sum(-1),
        "use": (lag > 0).float(),
    }
    result = {"complete": True}
    for role, mask in roles(rows, int(original[at - 1, sc.MEASURE])).items():
        result[role] = {
            "n": int(mask.sum()),
            **{
                k: float(v[mask].mean()) if mask.any() else None
                for k, v in mass.items()
            },
        }
    return result


def summarize(trials):
    result = {"songs": len(trials), "supplied": {}, "complete": {}}
    selected = {k: v for k, v in trials.items() if all(v[m]["complete"] for m in MODES)}
    for mode in MODES:
        result["complete"][mode] = sum(v[mode]["complete"] for v in trials.values())
        if mode in INTERVENTIONS:
            result["supplied"][mode] = {
                f: sum(v[mode][f] for v in trials.values())
                for f in ("supplied", "remapped")
            }
    result["paired"] = len(selected)
    for role in ROLES:
        valid = {k: v for k, v in selected.items() if v["recorded"][role]["n"]}
        if any(
            v[m][role]["n"] != v["recorded"][role]["n"]
            for v in valid.values()
            for m in MODES
        ):
            raise ValueError("Role counts changed")
        result[role] = {
            "songs": len(valid),
            "parts": sum(v["recorded"][role]["n"] for v in valid.values()),
        }
        if not valid:
            continue
        for mode in MODES:
            values = {k: v[mode][role] for k, v in valid.items()}
            summary = {
                k: float(np.mean([v[k] for v in values.values()])) for k in OUTCOMES
            }
            against = ["choices"]
            if mode == "both":
                against += ["drums", "first"]
            for other in against:
                if mode != other:
                    base = {k: v[other][role] for k, v in valid.items()}
                    summary["vs_" + other] = {
                        k: bootstrap_delta(base, values, k) for k in OUTCOMES
                    }
            result[role][mode] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    base = read(args.rollout / "result.json")
    source = base["manifest"]
    model, codec, run, step = checkpoint(args.weights)
    policy = Policy(**source["policy"])
    if (
        source != read(args.rollout / "panel.json")
        or source["weights"] != sha(args.weights)
        or step != source["step"]
        or policy != Policy(temperature=0.95)
        or not run["references"]
        or model.profile
        or model.outline
        or model.onsets
        or len(base["songs"]) != source["count"]
    ):
        parser.error("Use a matching complete plain Score rollout")
    files = set(source["sources"]) | set(SAMPLER) | {"experiments/section_cues.py"}
    manifest = {
        "version": 1,
        "weights": source["weights"],
        "rollout": sha(args.rollout / "result.json"),
        "step": step,
        "torch": str(torch.__version__),
        "threads": args.threads,
        "sources": {k: sha(Path(k)) for k in sorted(files)},
    }
    register(args.out, manifest)
    with TemporaryDirectory() as work:
        snapshot(args.out / "panel.json", manifest, Path(work))
    trials = {}
    for sid, report in base["songs"].items():
        path = args.rollout / (sid + ".npz")
        if sha(path) != report["sha"] or report["seed"] != 193040 + int(sid):
            raise ValueError("Changed original rollout")
        local = args.out / (sid + ".npz")
        result = local.with_suffix(".json")
        if result.exists():
            trial = read(result)
            if trial["sha"] != sha(local):
                raise ValueError("Changed intervention")
        else:
            with np.load(path, allow_pickle=False) as data:
                original = data["recorded"]
                at = clip_indices(original, source["start"], source["horizon"])
                samples = {}
                trial = {"seed": report["seed"]}
                for mode in MODES:
                    if mode in INTERVENTIONS:
                        x, stats = generate(
                            model, codec, original, at, mode, report["seed"], policy
                        )
                        samples[mode] = x
                    else:
                        x, stats = data[mode], {}
                    trial[mode] = {
                        **measure(model, codec, x, original, at, policy),
                        **stats,
                    }
            np.savez_compressed(local, **samples)
            trial["sha"] = sha(local)
            write(result, trial)
        trials[sid] = trial
        print(len(trials), sid, [trial[m].get("complete") for m in MODES], flush=True)
    summary = summarize(trials)
    write(
        args.out / "result.json",
        {"manifest": manifest, "songs": trials, "summary": summary},
    )
    print(summary["paired"], summary["supplied"])


if __name__ == "__main__":
    main()
