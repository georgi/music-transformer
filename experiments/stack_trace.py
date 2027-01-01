"""Replay the decision to add another simultaneous pitch after a written note."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.score_panel import checkpoint, verify_sample
from src import score_codec as sc
from src.score_sampling import Policy, ScoreState


def masks(codec, rows, policy):
    """All legal decisions immediately after each written, pitched note."""
    state = ScoreState(codec, references=policy.references)
    queries, counts, last, kinds, positions = [], [], [], [], []
    count = 0
    for i, row in enumerate(rows[1:-1], 1):
        k, a, b, v, d = row[:5].tolist()
        count = count + 1 if k == sc.NOTE and a == state.position else 1
        out = state.push(k, a, b, v, d)
        if not np.array_equal(out, row):
            raise ValueError(f"Different causal score at row {i}")
        if k != sc.NOTE or state.program == sc.DRUM:
            continue
        queries.append(i)
        counts.append(count)
        last.append(a == codec.limits[state.meter])
        kinds.append(state.kinds())
        positions.append(list(state.options_a(sc.NOTE)))
    return queries, counts, last, kinds, positions


def probabilities(scores, allowed, temperature, offset):
    legal = torch.zeros_like(scores, dtype=torch.bool)
    for i, valid in enumerate(allowed):
        if valid:
            legal[i, torch.tensor(valid) - offset] = True
    scaled = scores.float() / temperature
    unconstrained = scaled.softmax(-1)
    constrained = scaled.masked_fill(~legal, -torch.inf)
    # Once at the final note of a bar the NOTE branch may be impossible.
    p = constrained.masked_fill(~legal.any(-1, keepdim=True), 0).softmax(-1)
    return unconstrained, p * legal


def decision(model, h, positions, kinds, pitch, onset, policy):
    """Ask about NOTE and the last onset regardless of which event followed."""
    k = torch.full((len(h),), sc.NOTE, dtype=torch.long)
    raw_k, valid_k = probabilities(model.event_head(h), kinds, policy.temperature, 0)
    state, a = model.attribute_step(model.project(h), 0, k)
    a = a.masked_fill(model.a_invalid[sc.NOTE], -1e4)
    temp = policy.note_temperature or policy.temperature
    raw_a, valid_a = probabilities(a, positions, temp, 1)
    pos_id = model._index(onset, model.a_start[k])
    _, pitches = model.attribute_step(state, 1, pos_id)
    pitches = pitches.masked_fill(model.b_invalid[1], -1e4)
    legal_b = torch.arange(pitches.size(-1))[None] >= pitch[:, None]
    mass = ((pitches.float() / temp).softmax(-1) * legal_b).sum(-1)
    same = (torch.arange(len(h)), onset - 1)
    return {
        "same_unmasked": raw_k[:, sc.NOTE] * raw_a[same],
        "p_note": valid_k[:, sc.NOTE],
        "p_same_given_note": valid_a[same],
        "p_same": valid_k[:, sc.NOTE] * valid_a[same],
        "pitch_legal_mass": mass,
        "continue_raw": raw_k[:, sc.NOTE],
        "position_raw": raw_a[same],
        "position_distribution": valid_a,
        "event_distribution": valid_k,
    }


@torch.inference_mode()
def trace_song(model, codec, rows, policy, trace, captured):
    if model.echo or model.vertical or model.onsets:
        raise ValueError("This decomposition assumes the basic note output heads")
    ids, counts, last, kinds, choices = masks(codec, rows, policy)
    if not ids:
        raise ValueError("No pitched choices")
    x = torch.as_tensor(rows, dtype=torch.long)
    full = model.hidden(x[None, :-1])[0]
    h = full[ids]
    a, b = x[ids, sc.A], x[ids, sc.B]
    values = decision(model, h, choices, kinds, b, a, policy)
    p = values.pop("event_distribution")
    q = values.pop("position_distribution")
    following = x[np.array(ids) + 1]
    played = following[:, sc.KIND] == sc.NOTE
    index = torch.arange(len(ids))
    k = p[index, following[:, sc.KIND]]
    position = q[index[played], following[played, sc.A] - 1]
    saved = {(int(r[0]), int(r[1])): r[4] for r in trace}
    checks = [np.max(np.abs(k.numpy() - [saved[i + 1, sc.KIND] for i in ids]))]
    if played.any():
        checks.append(
            np.max(
                np.abs(
                    position.numpy()
                    - [saved[ids[i] + 1, sc.A] for i in index[played].tolist()]
                )
            )
        )
    diagnostics = {"max_probability_error": float(max(checks))}
    if max(checks) > 0.0001:
        raise ValueError("Sample and replay diverged")
    if captured is not None and len(captured):
        cos = torch.cosine_similarity(full[: len(captured)], torch.as_tensor(captured))
        if not torch.isfinite(cos).all() or cos.min() < 0.99995:
            raise ValueError("Hidden states differ from live decoding")
        diagnostics.update(captured=len(captured), min_cosine=float(cos.min()))
    out = []
    for j, i in enumerate(ids):
        row = rows[i]
        out.append(
            {
                "row": i,
                "bar": int(row[sc.MEASURE]),
                "program": int(row[sc.PROGRAM]) - 2,
                "position": int(a[j]) - 1,
                "last": last[j],
                "n": counts[j],
                "added": bool(played[j] and following[j, sc.A] == a[j]),
                **{name: float(v[j]) for name, v in values.items()},
            }
        )
    return {"diagnostics": diagnostics, "decisions": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sample = args.sample
    digest = sha(args.weights)
    model, codec, _, step = checkpoint(args.weights)
    manifest = read(sample.parent / "panel.json")
    if (
        manifest["weights_sha256"] != digest
        or sha(args.weights) != digest
        or manifest["step"] != step
        or not manifest["trace"]
    ):
        raise ValueError("Need the original checkpoint and generation trace")
    base = sample.with_suffix("").with_suffix("")
    seed = int(base.name.removeprefix("sample-"))
    verify_sample(base, seed)
    if sha(sample) != read(base.with_suffix(".json"))["score_sha256"]:
        raise ValueError("Wrong saved score")
    with np.load(sample, allow_pickle=False) as data:
        result = trace_song(
            model,
            codec,
            data["score"],
            Policy(**manifest["policy"]),
            data["trace"],
            data.get("hidden"),
        )
    result.update(step=step, weights=digest, score=sha(sample), seed=seed)
    write(args.out, result)
    print(result["diagnostics"], len(result["decisions"]))


if __name__ == "__main__":
    main()
