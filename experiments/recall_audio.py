"""Replay a generated phrase, moving one old pitch and restoring specific activations.

The target query is an onset inside a newly written part. Keep the sampler's
original random draw. Join just the source and answer bars in the MIDI exports
so the edit can be heard without listening through the intervening music.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.countdown import variants
from experiments.distant_note import candidates, restore_token
from experiments.duet import clips, matched_draw, replay
from experiments.ensemble import predict
from experiments.panel import register, save_sample
from experiments.score_panel import checkpoint, compound_rows, verify, verify_sample
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_sampling import Policy

MODES = ("original", "edited", "head", "memory")


def eligible(raw):
    """Keep the original pitch support valid when the answer changes."""
    for t in candidates(raw):
        nxt = t["query"] + 1
        if nxt < len(raw) and (
            raw[nxt, sc.KIND] != sc.NOTE or raw[nxt, sc.A] != t["onset"]
        ):
            yield t


@torch.inference_mode()
def trial(model, raw, t, delta, selected, draw, temp):
    q = t["query"]
    y = torch.as_tensor(raw[q], dtype=torch.long)
    rows = torch.as_tensor(raw[:q], dtype=torch.long).repeat(2, 1, 1)
    rows[1, t["source"], sc.B] += delta
    states = []

    def restore(cache, final):
        states.append(restore_token(model, cache, final, t["source"]))

    h, keys, error = variants(model, rows, final_cache=restore)
    h = torch.cat([h[[0, 1, keys.index(selected)]], states[0]])
    probs = predict(model, h, y, temperature=temp)
    rng, expected = draw
    sampled = matched_draw(probs, rng)
    diff = abs(expected - float(probs[0, sampled[0] - 1]))
    if sampled[0] != int(y[sc.B]) or diff > 0.0002 or not np.isfinite(diff):
        raise ValueError(f"Original draw at {q} could not be reproduced")
    return {
        **t,
        "delta": delta,
        "sampled_pitch": sampled,
        "max_error": error,
        "replay_error": diff,
        "p_original": probs[:, sampled[0] - 1].tolist(),
        "p_edit": probs[:, sampled[1] - 1].tolist(),
        "tv": ((probs - probs[0]).abs().sum(1) / 2).tolist(),
    }


def excerpt(raw, codec, source, target, pg):
    """Juxtapose two bars of just the affected program, preserving their meters."""
    rows = compound_rows(raw, codec)
    bars = np.flatnonzero(rows[:, 0] == codec.bar).tolist()
    if not 1 <= source < target <= len(bars):
        raise ValueError("Invalid source or target bar")
    end = rows[-1, 0] == codec.vocab["EOS_None"]
    bars.append(len(rows) - int(end))
    out = [rows[:1]]
    for m in (source, target):
        seg = rows[bars[m - 1] : bars[m]]
        notes = seg[:, 0] == codec.note
        keep = seg[:, 2] == codec.programs[pg]
        if not (notes & keep).any():
            raise ValueError("The chosen program must be present in both bars")
        out.append(seg[~notes | keep])
    eos = np.zeros_like(rows[:1])
    eos[0, 0] = codec.vocab["EOS_None"]
    return np.concatenate([*out, eos])


def export(raw, codec, t, seed, folder):
    tok = tokenizer()
    paths = []
    for mode, take in zip(MODES, clips(raw, t), strict=True):
        verify(take, codec)
        p = folder / f"{t['query']}-{t['delta']:+d}-{mode}"
        compact = excerpt(
            take, codec, t["bar"] - t["source_lag"], t["bar"], t["instrument"]
        )
        save_sample(p, compact, tok, seed, info={"mode": mode, "trial": t})
        paths.append(p.name + ".mid")
    return paths


def summarize(trials):
    counts = {"tested": len(trials), "moved": 0}
    for i, mode in enumerate(MODES[2:], 2):
        changed, restored, new = 0, 0, 0
        for t in trials:
            p = t["sampled_pitch"]
            if p[0] != p[1]:
                changed += 1
                restored += int(p[0] == p[i])
            else:
                new += int(p[0] != p[i])
        counts["moved"] = changed
        counts[mode] = {"restored": restored, "new_changes": new}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    seed = int(args.sample.stem.split(".")[0].removeprefix("sample-"))
    panel = read(args.sample.parent / "panel.json")
    info = verify_sample(args.sample.parent / f"sample-{seed}", seed)
    probe = read(args.probe)
    key = sha(args.weights)
    if (
        key != probe["weights"]
        or key != panel["weights_sha256"]
        or info["score_sha256"] != sha(args.sample)
        or panel["architecture"] != "score"
    ):
        parser.error("Use a verified sample and head selected on the same weights")
    model, codec, run, step = checkpoint(args.weights)
    if (
        model.rotary != "token"
        or model.vertical
        or model.outline
        or model.profile
        or not run["references"]
        or key != sha(args.weights)
    ):
        parser.error("Use a stable plain Score player")
    with np.load(args.sample, allow_pickle=False) as data:
        raw = data["score"]
        trace = data["trace"]
    policy = Policy(**panel["policy"])
    selected = probe["summary"]["selected"]
    queries = list(eligible(raw))
    if not queries:
        parser.error("No qualifying source and control notes in this song")
    register(
        args.out,
        {
            "weights_sha256": key,
            "source": info["score_sha256"],
            "step": step,
            "seed": seed,
            "head": selected,
            "probe": sha(args.probe),
            "modes": list(MODES),
        },
    )
    draws = replay(model, codec, seed, policy, raw, [t["query"] for t in queries])
    print("Verified prefix and random draws through", max(draws), flush=True)
    results = []
    for t in queries:
        q = t["query"]
        logged = trace[(trace[:, 0] == q) & (trace[:, 1] == sc.B)]
        if (
            len(logged) != 1
            or logged[0, 2] != raw[q, sc.B]
            or abs(logged[0, 4] - draws[q][1]) > 2e-4
        ):
            raise ValueError("Saved generation trace does not match the replay")
        for shift in (-1, 1):
            r = trial(
                model,
                raw,
                t,
                shift,
                selected,
                draws[q],
                policy.note_temperature or policy.temperature,
            )
            if len(set(r["sampled_pitch"])) > 1:
                r["clips"] = export(raw, codec, r, seed, args.out)
            results.append(r)
            print(q, shift, r["sampled_pitch"], flush=True)
    stats = summarize(results)
    write(args.out / "results.json", {"summary": stats, "trials": results})
    print(stats)


if __name__ == "__main__":
    main()
