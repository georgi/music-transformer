"""Replay a part selection after changing the cue or one internal signal.

The transfer study keeps both the prefix and first player's choice fixed.
If the second player chooses to write, continue just that part. Export
the isolated duo through that bar.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments import lag_code
from experiments.colab import sha
from experiments.compare import read, write
from experiments.duet import matched_draw, replay
from experiments.panel import register, save_sample
from experiments.part_cue import candidates, histories, interventions, readout
from experiments.score_panel import checkpoint, compound_rows, verify, verify_sample
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import Policy, ScoreSampler, ScoreState

MODES = ("original", "redirect", "restore")
TRANSFER = ("original", "random", "donor")


@torch.inference_mode()
def write_response(model, codec, prefix, follower, p, rng, policy):
    """Make the very next draw after NEW using the supplied history."""
    sampler = ScoreSampler(model, codec, 0, policy)
    bar = np.flatnonzero(prefix[:, sc.KIND] == sc.BAR)[-1]
    sampler.prime(prefix[: bar + 1])
    state = sampler.state
    for row in prefix[bar + 1 :].tolist():
        _, sampler.cache = model.step(state.rows[-1], sampler.cache)
        if not state.allows(*row[:5]) or state.push(*row[:5]) != row:
            raise ValueError("Invalid redirected history")
    _, sampler.cache = model.step(state.rows[-1], sampler.cache)
    sampler.rng.set_state(rng)
    if int(torch.multinomial(p, 1, generator=sampler.rng)) != 0:
        raise ValueError("The follower did not choose to write")
    state.push(sc.TRACK, follower, sc.NEW)
    notes = []
    while len(state.rows) < model.context:
        row = sampler.advance()
        if row[sc.KIND] != sc.NOTE:
            if not notes:
                raise ValueError("An empty response was generated")
            return notes
        notes.append(row[:5])
    raise ValueError("The new response exceeded the available context")


@torch.inference_mode()
def transfer_states(model, prefix, lag, offsets):
    """Use only the original context and two external vectors, in both signs."""
    index = lag_code.DELAYS.index(lag)
    if not torch.all(prefix[-1, sc.B] == lag + sc.NEW):
        raise ValueError("The requested direction does not match the first player")
    # Identical inputs ensure there is no information from an edited prefix.
    encoded = lag_code.encode(model, prefix.expand(2, -1, -1))
    modes, states, error, _ = lag_code.intervene(model, encoded, offsets)
    return states[[modes.index(k) * 2 + index for k in TRANSFER]], error


@torch.inference_mode()
def measure(model, codec, raw, t, selected, draw, policy, offsets=None):
    if offsets is None:
        histories4 = torch.as_tensor(histories(raw, t), dtype=torch.long)
        modes, states, error = interventions(model, histories4)
        keys = ("original", "redirect", "restore_" + selected)
        states = states[[modes.index(k) for k in keys]]
        prefix = histories4[1].numpy()
    else:
        prefix = raw[: t["source"] + 1]
        states, error = transfer_states(
            model, torch.as_tensor(prefix, dtype=torch.long), t["lag"], offsets
        )
    p = readout(model, states, t, temperature=policy.temperature)
    rng, expected = draw
    lags = [t["legal"][index - 1] for index in matched_draw(p, rng)]
    j, k = [t["legal"].index(t[key]) for key in ("lag", "alternative")]
    diff = abs(float(p[0, j]) - expected)
    if lags[0] != t["lag"] or not diff < 2e-4:
        raise ValueError("Original part draw could not be reproduced")
    written = []
    if 0 in lags:
        # A patch is confined to this choice. All edited conditions share
        # the same prefix when they generate the actual notes.
        index = lags.index(0)
        written = write_response(
            model, codec, prefix, t["follower"], p[index], rng, policy
        )
    return {
        **t,
        "max_error": error,
        "replay_error": diff,
        "sampled_lag": lags,
        "written": written,
        "p_lag": p[:, j].tolist(),
        "p_alt": p[:, k].tolist(),
        "p_new": p[:, 0].tolist(),
    }


def clips(raw, codec, t, before=2, *, transfer=False):
    """Expand fresh links and counts. Keep sounding parts in the chosen bars."""
    i = t["source"]
    if t["sampled_lag"][0] != t["lag"] or (
        min(t["sampled_lag"]) < 1 and not t.get("written")
    ):
        raise ValueError("Each take must retrieve a complete earlier part")
    if not 0 <= before < t["bar"]:
        raise ValueError("Invalid lead-in")
    if int(raw[i + 1, sc.B]) != sc.NEW + t["lag"]:
        raise ValueError("Expected a matching response")
    end = i + 2
    programs = codec.programs[[t["leader"], t["follower"]]]
    modes = TRANSFER if transfer else MODES
    for mode, lag in zip(modes, t["sampled_lag"], strict=True):
        state = ScoreState(codec)
        for j, row in enumerate(raw[1:end].tolist(), 1):
            if j == i and mode != "original" and not transfer:
                row[sc.B] = sc.NEW + t["alternative"]
            if j == i + 1:
                row[sc.B] = sc.NEW + lag
            state.push(*row[:5])
        if lag == 0:
            for note in t["written"]:
                if note[0] != sc.NOTE:
                    raise ValueError("Only notes can extend the response")
                state.push(*note)
        take = np.array(state.rows, dtype=raw.dtype)
        if transfer and not np.array_equal(take[: i + 1], raw[: i + 1]):
            raise ValueError("A transfer changed the first player")
        if mode == "original" and not np.array_equal(take, raw[:end]):
            raise ValueError("Original prefix changed")
        verify(take, codec)
        rows = compound_rows(take, codec)
        cuts = np.flatnonzero(rows[:, 0] == codec.bar)
        if len(cuts) != t["bar"]:
            raise ValueError("Unexpected number of bars")
        section = rows[cuts[-before - 1] :]
        keep = (section[:, 0] == codec.bar) | np.isin(section[:, 2], programs)
        eos = np.zeros_like(rows[:1])
        eos[0, 0] = codec.vocab["EOS_None"]
        yield mode, np.concatenate([rows[:1], section[keep], eos])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Use a lag_code report and its frozen vectors",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--before", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    seed = int(args.sample.stem.split(".")[0].removeprefix("sample-"))
    panel = read(args.sample.parent / "panel.json")
    info = verify_sample(args.sample.parent / f"sample-{seed}", seed)
    probe = read(args.probe)
    key = sha(args.weights)
    policy = Policy(**panel["policy"])
    if (
        key != probe["weights"]
        or key != panel["weights_sha256"]
        or info["score_sha256"] != sha(args.sample)
        or panel["architecture"] != "score"
        or policy != Policy(temperature=policy.temperature)
    ):
        parser.error("Use a verified plain sample and intervention on the same weights")
    model, codec, run, step = checkpoint(args.weights)
    if (
        model.rotary != "token"
        or model.vertical
        or model.outline
        or model.pointer
        or model.profile
        or model.onsets
        or not run["references"]
        or key != sha(args.weights)
    ):
        parser.error("Use a stable plain Score player")
    with np.load(args.sample, allow_pickle=False) as data:
        raw = data["score"]
        trace = data["trace"]
    offsets = None
    if args.transfer:
        vectors = args.probe.with_suffix(".npz")
        if probe["version"] != lag_code.VERSION or probe["offsets"] != sha(vectors):
            parser.error("The frozen vectors no longer match their report")
        selected = "lag_code"
        with np.load(vectors, allow_pickle=False) as d:
            offsets = {k: torch.from_numpy(d[k]) for k in ("donor", "random")}
    else:
        selected = probe["summary"]["selected"]
    trials = [
        t
        for t in candidates(raw, stop=sc.MAX_BARS)
        if t["first"] and t["gap"] and raw[t["source"] + 1, sc.B] == sc.NEW + t["lag"]
    ]
    if args.transfer:
        trials = [
            {**t, "alternative": alt}
            for t in trials
            if t["lag"] in lag_code.DELAYS
            for alt in (sum(lag_code.DELAYS) - t["lag"],)
            if alt in t["legal"]
        ]
        for t in trials:
            # The first player's original part is never edited in this mode.
            del t["root"]
    if not trials:
        parser.error("No eligible returning pair")
    register(
        args.out,
        {
            "weights_sha256": key,
            "source": info["score_sha256"],
            "step": step,
            "seed": seed,
            "selected": selected,
            "probe": sha(args.probe),
            "modes": list(TRANSFER if args.transfer else MODES),
            "before": args.before,
            "new_response": True,
        },
    )
    draws = replay(
        model,
        codec,
        seed,
        policy,
        raw,
        [t["source"] + 1 for t in trials],
        event=sc.TRACK,
    )
    results = []
    for t in trials:
        q = t["source"] + 1
        logged = trace[(trace[:, 0] == q) & (trace[:, 1] == sc.B)]
        if (
            len(logged) != 1
            or logged[0, 2] != raw[q, sc.B]
            or not abs(float(logged[0, 4]) - draws[q][1]) < 2e-4
        ):
            raise ValueError("Original trace does not match replay")
        r = measure(model, codec, raw, t, selected, draws[q], policy, offsets)
        if len(set(r["sampled_lag"])) > 1:
            for mode, rows in clips(raw, codec, r, args.before, transfer=args.transfer):
                save_sample(
                    args.out / f"{q}-{mode}",
                    rows,
                    tokenizer(),
                    seed,
                    info={"trial": r, "mode": mode},
                )
        print(q, selected, r["sampled_lag"], r["p_lag"], r["p_alt"], flush=True)
        results.append(r)
    write(args.out / "results.json", {"trials": results})


if __name__ == "__main__":
    main()
