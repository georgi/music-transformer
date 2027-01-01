"""Where does use of earlier material change when the model starts playing?

A conditional validation diagnostic, distinct from unprompted generation.
Start at the same bar of real songs. Keep the recorded history, then
replace only the notes, then also the back-reference choices, then let
the model freely continue. The two middle conditions are interventions
with a known arrangement. For models with a global plan the recorded
plan is available throughout, including in the free continuation.
Local four-bar passages are different. In choices and free modes, never
reveal a recorded cue whose label depends on the continuation.
"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.metrics import bootstrap_delta
from experiments.panel import register
from experiments.part_intervention import examples
from experiments.score_panel import SAMPLER, checkpoint, verify
from experiments.score_playback import reference_probs
from experiments.score_probe import alternatives
from experiments.study import MODULES, snapshot
from src import outline as ol
from src import score_binding as sb
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler

MODES = ("recorded", "notes", "choices", "free")
FIELDS = (
    "use",
    "mass",
    "far",
    "far_mass",
    "opportunity",
    "pitch_parts",
    "written_peak",
)


class Arranged(ScoreSampler):
    """Force the original meter and entry order. Sample all new parts.

    Keep the sampled probability of continuing a part. Once it ends, replace
    its exit with the next specified header. This is an intervention, not
    a sample from the posterior conditioned on the full arrangement.
    """

    def set_headers(self, suffix, *, fix_choices):
        mask = np.isin(suffix[:, sc.KIND], (sc.BAR, sc.TRACK))
        # A Reprise part also has a separately sampled attack-pattern source.
        self.headers = iter(suffix[mask, :4].tolist())
        self.fixed = fix_choices
        self.header = None
        return self

    def draw(self, scores, allowed, *, kind=None, field=0, program=None, shift=None):
        def forced(value):
            if value not in allowed:
                raise ValueError(
                    f"Unreachable header {self.header} at {len(self.state.rows)}"
                )
            return value

        if field == sc.KIND:
            if (
                sc.NOTE in allowed
                and super().draw(scores, allowed, shift=shift) == sc.NOTE
            ):
                return sc.NOTE
            self.header = next(self.headers, None)
            if self.header is None:
                raise ValueError("Missing header after the requested horizon")
            return forced(self.header[sc.KIND])
        if kind in (sc.BAR, sc.TRACK) and (field == sc.A or self.fixed):
            if self.header is None or kind != self.header[0]:
                raise ValueError("Header alignment lost")
            return forced(self.header[field])
        return super().draw(
            scores, allowed, kind=kind, field=field, program=program, shift=shift
        )


def bounds(rows, start, horizon):
    """Same eligibility for each architecture, determined before sampling."""
    bars = np.flatnonzero(rows[:, sc.KIND] == sc.BAR)
    if len(bars) < start + horizon or rows[-1, sc.KIND] != sc.EOS:
        return
    # Require that the complete recorded score also fits the outline codec.
    plain = len(rows) - int(np.count_nonzero(rows[:, sc.KIND] == ol.OUTLINE))
    if plain + len(bars) > 8192:
        return
    yield int(bars[start - 1]) + 1, int(bars[start - 1 + horizon]) + 1


@torch.inference_mode()
def resample_profile(model, codec, rows, seed, policy):
    """Draw the profile using only the actual length. Keep all other rows."""
    if not model.profile or rows[0, sc.KIND] != sc.BOS or rows[1, sc.KIND] != sc.PLAN:
        raise ValueError("Expected the beginning of a score with a profile")
    fixed = replace(policy, length=int(rows[1, sc.A]))
    sampler = ScoreSampler(model, codec, seed, fixed)
    sampler.advance()
    result = rows.copy()
    result[1, sc.B] = sampler.state.profile
    return result


@torch.inference_mode()
def passage_prompt(model, sampler, prefix):
    """Keep only closed four-bar labels and sample the prompt's last BAR.B.

    The prompt supplies the upcoming meter but none of its notes. A positive
    or negative decision in the three preceding bars could disclose the
    continuation. Use NEW at such opportunities. Finish older plans as usual.
    """
    result = prefix.copy()
    bars = np.flatnonzero(result[:, sc.KIND] == sc.BAR)
    if not len(bars) or bars[-1] != len(result) - 1 or not model.passage:
        raise ValueError("Expected passage prompt through the supplied meter")
    length = int(result[1, sc.A])
    state = sb.Passage()
    for j, i in enumerate(bars):
        meter = int(result[i, sc.A])
        options = state.options(length, meter)
        if j + sb.SPAN >= len(bars):
            choice = options[0]
            if j == len(bars) - 1 and choice:
                # BAR and meter are supplied. Predict the next field using
                # the same two attribute updates as ScoreSampler.choose.
                x = torch.as_tensor(result[:i], dtype=torch.long, device=sampler.device)
                h = model.hidden(x[None])[0, -1]
                projected = model.project(h)
                kind = torch.tensor(sc.BAR, device=sampler.device)
                projected, _ = model.attribute_step(projected, 0, kind)
                _, logits = model.attribute_step(
                    projected, 1, model.a_start[sc.BAR] + meter
                )
                choice = ScoreSampler.draw(
                    sampler, logits, options, kind=sc.BAR, field=sc.B
                )
            result[i, sc.B] = choice
        state.start_bar(meter, int(result[i, sc.B]))
    return result


@torch.inference_mode()
def branch(model, codec, rows, at, stop, mode, seed, policy):
    if mode == "recorded":
        return rows[:stop]
    if mode not in MODES:
        raise ValueError("Unknown rollout mode")
    if mode == "free":
        sampler = ScoreSampler(model, codec, seed, policy)
    else:
        sampler = Arranged(model, codec, seed, policy).set_headers(
            rows[at:stop], fix_choices=mode == "notes"
        )
    prompt = rows[:at]
    if model.passage and mode != "notes":
        prompt = passage_prompt(model, sampler, prompt)
    sampler.prime(prompt)
    end = int(rows[stop - 1, sc.MEASURE])
    while (
        sampler.state.bar < end
        and len(sampler.state.rows) < model.context
        and not sampler.state.ended
    ):
        sampler.advance()
    return np.asarray(sampler.state.rows, dtype=np.int16)


def sections(horizon):
    yield "all", 0, horizon
    for a, b in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32)):
        if a < horizon:
            yield f"{a + 1}-{min(b, horizon)}", a, min(b, horizon)


@torch.inference_mode()
def score(model, codec, rows, policy, start, horizon):
    verify(rows, codec, policy.references)
    x = torch.tensor(rows, dtype=torch.long)
    history = [] if policy.needs_history else None
    _, legal = alternatives(
        x,
        codec,
        policy.references,
        history_features=history,
        min_lag=policy.alignment_min_lag,
    )
    track = x[x[:, sc.KIND] == sc.TRACK]
    pitched = track[:, sc.A] != sc.DRUM
    ref = track[:, sc.B] - sc.NEW
    note = x[(x[:, sc.KIND] == sc.NOTE) & (x[:, sc.PROGRAM] != sc.DRUM)]
    fields = {}
    if len(track):
        features = torch.as_tensor(np.asarray(history)) if history is not None else None
        h = model.hidden(x[None, :-1])[0]
        p = reference_probs(model, h, x[1:], legal, policy, features)
        fields = {
            "use": (ref > 0).float(),
            "mass": p[:, 1:].sum(-1),
            "far": (ref >= 8).float(),
            "far_mass": p[:, 8:].sum(-1),
            "opportunity": legal[:, 1:].any(-1).float(),
        }
    completed = int((x[:, sc.KIND] == sc.BAR).sum()) - start
    result = {"complete": completed == horizon, "bars": completed}
    for key, lo, hi in sections(horizon):
        if hi > completed:
            result[key] = {k: None for k in FIELDS}
            continue

        def between(t, lo=lo, hi=hi):
            measure = t[:, sc.MEASURE] - start
            return (measure >= lo) & (measure < hi)

        which = pitched & between(track)
        selected = note[between(note)]
        item = {k: None for k in FIELDS}
        if which.any():
            item.update({k: float(v[which].mean()) for k, v in fields.items()})
        item["pitch_parts"] = int(which.sum()) / (hi - lo)
        if len(selected):
            item["written_peak"] = float(
                (selected[:, sc.VELOCITY] == sc.DYNAMICS).float().mean()
            )
        result[key] = item
    return result


def summarize(trials, horizon, modes=MODES):
    output = {}
    for mode in modes:
        result = {
            "complete": sum(t[mode]["complete"] for t in trials.values()),
            "songs": len(trials),
        }
        for key, _, _ in sections(horizon):
            a = {sid: t["recorded"][key] for sid, t in trials.items()}
            b = {sid: t[mode][key] for sid, t in trials.items()}
            result[key] = {}
            for field in FIELDS:
                delta = bootstrap_delta(a, b, field)
                sample = [
                    v[field]
                    for k, v in b.items()
                    if v[field] is not None and a[k][field] is not None
                ]
                result[key][field] = {
                    "mean": np.mean(sample).item() if sample else None,
                    "vs_recorded": delta,
                }
        output[mode] = result
    return output


def exclusions(cache, cache_hash, previous, screen):
    """Keep the original validation order after removing ineligible songs."""
    excluded = set()
    if previous:
        study = read(previous)
        if study["manifest"]["cache"] != cache_hash:
            raise ValueError("Earlier openings came from another cache")
        excluded.update(study["songs"])
    if screen:
        audit = read(screen)
        with np.load(cache, allow_pickle=False) as data:
            if (
                audit["split"] != "validation"
                or audit["corpus"] != str(data["source_sha256"])
                or audit["songs"] != len(data["validation_lengths"])
            ):
                raise ValueError("Need the validation screen from this cache")
        excluded.update(str(i) for i in audit["potential_songs"])
    return excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=17)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument(
        "--free-only", action="store_true", help="Recorded and free suffixes only"
    )
    parser.add_argument(
        "--exclude-panel", type=Path, help="Omit songs in a previous result.json"
    )
    parser.add_argument(
        "--screen", type=Path, help="Also exclude the broader augmentation overlap set"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--lag-pooling", choices=("aliases",))
    parser.add_argument(
        "--sample-profile",
        action="store_true",
        help="Replace the recorded profile with one sampled from the initial length",
    )
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if not run["references"] or model.context != 8192 or sha(args.weights) != digest:
        parser.error("Choose a stable checkpoint with references and 8192 context")
    if args.count < 1 or args.start < 1 or not 1 <= args.horizon <= 32:
        parser.error("Set a positive count and start with 1 to 32 bars of generation")
    if args.sample_profile and not model.profile:
        parser.error("--sample-profile requires a profile checkpoint")
    policy = Policy(temperature=args.temperature, lag_pooling=args.lag_pooling)
    inputs = [
        *SAMPLER,
        "experiments/rollout.py",
        "experiments/score_probe.py",
        "experiments/score_playback.py",
        "experiments/part_intervention.py",
        "experiments/branch_cache.py",
        "experiments/study.py",
        "experiments/colab.py",
        "experiments/capture.py",
        "experiments/__init__.py",
        "src/event_data.py",
        "src/pretraining.py",
        "song_structure.py",
        "training_stats.py",
        "colab_train.py",
        "colab_compound.py",
        *(f"experiments/{m}.py" for m in MODULES),
    ]
    manifest = {
        "weights": digest,
        "step": step,
        "count": args.count,
        "start": args.start,
        "horizon": args.horizon,
        "sample_profile": args.sample_profile,
        "recorded_profile": bool(model.profile and not args.sample_profile),
        "recorded_outline": bool(model.outline),
        "sample_passage": bool(model.passage),
        "policy": asdict(policy),
        "cache": sha(args.cache),
        "overlap": sha(args.overlap),
        "sources": {p: sha(Path(p)) for p in inputs},
        "torch": str(torch.__version__),
        "threads": args.threads,
    }
    modes = ("recorded", "free") if args.free_only else MODES
    excluded = exclusions(
        args.cache, manifest["cache"], args.exclude_panel, args.screen
    )
    if args.exclude_panel:
        manifest["exclude_panel"] = sha(args.exclude_panel)
    if args.screen:
        manifest["screen"] = sha(args.screen)
    if args.free_only:
        manifest["free_only"] = True
    register(args.out, manifest)
    with TemporaryDirectory() as work:
        snapshot(args.out / "panel.json", manifest, Path(work))
    trials = {}
    for sid, raw, (at, stop) in examples(
        args.cache,
        codec,
        args.overlap,
        model.context,
        args.count + len(excluded),
        find=lambda x: bounds(x, args.start, args.horizon),
    ):
        if sid in excluded:
            continue
        record, path = args.out / (sid + ".json"), args.out / (sid + ".npz")
        seed = 193040 + int(sid)
        if record.exists():
            trial = read(record)
            if trial["sha"] != sha(path) or trial["seed"] != seed:
                raise ValueError("Changed rollout")
        else:
            samples = {}
            trial = {"seed": seed}
            if model.profile:
                trial["recorded_code"] = int(raw[1, sc.B])
                if args.sample_profile:
                    raw = resample_profile(model, codec, raw, seed + 900_000, policy)
                trial["used_code"] = int(raw[1, sc.B])
            for mode in modes:
                x = branch(model, codec, raw, at, stop, mode, seed, policy)
                samples[mode] = x
                trial[mode] = score(model, codec, x, policy, args.start, args.horizon)
            np.savez_compressed(path, **samples)
            trial["sha"] = sha(path)
            write(record, trial)
        trials[sid] = trial
        print(len(trials), sid, [trial[k]["all"]["use"] for k in modes], flush=True)
        if len(trials) == args.count:
            break
    if len(trials) != args.count:
        raise ValueError("Too few distinct eligible validation openings")
    s = summarize(trials, args.horizon, modes)
    write(
        args.out / "result.json", {"manifest": manifest, "summary": s, "songs": trials}
    )
    for k, v in s.items():
        print(
            k,
            v["complete"],
            [
                round(g["mean"], 4) if g["mean"] is not None else None
                for g in v["all"].values()
            ],
        )


if __name__ == "__main__":
    main()
