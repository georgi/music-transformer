"""Replay a score's reference decisions using the actual saved generation.

Each counterfactual omits one projection while preserving every sampled
event, the main causal attention stream's access to the tokens, and the set
of legal choices. The probability of reusing any previous part is conditional
on a track already entering the bar and on which instrument is playing.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.cues import bar_sets, overlap
from experiments.phrase_plan import first
from experiments.score_panel import checkpoint, compound_rows, verify
from experiments.score_probe import alternatives, intervention
from src import outline as ol
from src import score_codec as sc
from src.score_sampling import Policy, latest_lags, merge_lags


def pool_references(logits, target, allowed, temperature):
    """Replay the causal lag table on shifted targets, retaining the BOS offset."""
    history = {}
    masks = []
    meter = None
    for index, row in enumerate(target.tolist(), 1):
        if row[sc.KIND] == sc.BAR:
            meter = row[sc.A]
        if row[sc.KIND] != sc.TRACK:
            continue
        bar, program = row[sc.MEASURE], row[sc.A]
        masks.append(latest_lags(history, bar, program, meter))
        history[bar, program, meter] = row[sc.LINK] or index
    names = torch.tensor(masks, device=logits.device, dtype=torch.long).view_as(logits)
    if not torch.equal(
        names == torch.arange(logits.size(1), device=logits.device), allowed
    ):
        raise ValueError("Sampler and replay disagree on playable references")
    drum = target[target[:, sc.KIND] == sc.TRACK, sc.A] == sc.DRUM
    return torch.where(drum[:, None], logits, merge_lags(logits, names, temperature))


def reference_probs(model, hidden, target, allowed, policy, features=None):
    mask = target[:, sc.KIND] == sc.TRACK
    state = model.project(hidden[mask])
    for i, t in enumerate(model._ids(target[mask])[:2]):
        state, logits = model.attribute_step(state, i, t)
    if model.pointer:
        logits = model.pointer(logits, state, hidden[None], target[None], selected=True)
    if model.binding:
        logits = model.binding(logits, state, target[None], selected=True)
    if model.profile:
        logits = model.profile(logits, target[None], selected=True)
    if policy.lag_pooling:
        logits = pool_references(logits.float(), target, allowed, policy.temperature)
    logits = logits.float().masked_fill(~allowed, -torch.inf)
    logits = policy.adjust_references(
        logits,
        torch.arange(logits.size(1), device=logits.device),
        features,
        program=target[mask, sc.A],
    )
    return (logits / policy.temperature).softmax(-1)


@torch.inference_mode()
def measure(model, codec, rows, policy, *, hidden=None, trace=None):
    verify(rows, codec, policy.references)
    x = torch.as_tensor(rows, dtype=torch.long)
    history = [] if policy.needs_history else None
    _, legal = alternatives(
        x,
        codec,
        policy.references,
        history_features=history,
        min_lag=policy.alignment_min_lag,
    )
    features = torch.as_tensor(np.asarray(history)) if history is not None else None
    tracks = (x[:, sc.KIND] == sc.TRACK).nonzero().flatten()
    if not len(tracks):
        raise ValueError("No track decisions in the recorded segment")
    indices = x[tracks, sc.B] - 1
    modes = [
        "clean",
        *(
            "no_" + k
            for k in ("parts", "form", "outline", "pointer", "binding", "profile")
            if getattr(model, k)
        ),
    ]
    result = {}
    diagnostics = {}
    for mode in modes:
        with intervention(model, mode):
            h = model.hidden(x[None, :-1])[0]
            p = reference_probs(model, h, x[1:], legal, policy, features)
        p_reuse = p[:, 1:].sum(-1)
        p_chosen = p.gather(1, indices[:, None]).squeeze(1)
        result[mode] = p_reuse
        if mode == "clean":
            observed = p_chosen
            if hidden is not None:
                saved = torch.as_tensor(hidden)
                cosine = torch.cosine_similarity(h[: len(saved)], saved)
                diagnostics["captured"] = len(saved)
                diagnostics["min_cosine"] = float(cosine.min())
                if cosine.min() < 0.99995 or not torch.isfinite(cosine).all():
                    raise ValueError("The live and replayed activations disagree")
            if trace is not None:
                hits = (rows[trace[:, 0].astype(int), sc.KIND] == sc.TRACK) & (
                    trace[:, 1] == sc.B
                )
                rec = trace[hits]
                np.testing.assert_array_equal(rec[:, 0], tracks.numpy())
                np.testing.assert_array_equal(rec[:, 2], indices.numpy() + 1)
                error = np.abs(rec[:, 4] - observed.numpy())
                diagnostics["max_probability_error"] = float(error.max())
                if not np.all(np.isfinite(error) & (error < 2e-4)):
                    raise ValueError("Reference probabilities differ from generation")

    records = []
    for i, j in enumerate(tracks.tolist()):
        bar, lag = int(x[j, sc.MEASURE]), int(indices[i])
        source = int(x[x[j, sc.LINK], sc.MEASURE]) if lag else None
        count = (
            int(x[j, sc.COUNT])
            if lag
            else int((x[:, sc.LINK].eq(j) & x[:, sc.KIND].eq(sc.NOTE)).sum())
        )
        records.append(
            {
                "row": j,
                "bar": bar,
                "program": int(x[j, sc.PROGRAM]) - 2,
                "lag": lag,
                "root": source,
                "notes": count,
                "chosen": float(observed[i]),
                "reuse": {mode: float(value[i]) for mode, value in result.items()},
            }
        )
    return {"diagnostics": diagnostics, "decisions": records}


def outline_trace(codec, raw):
    """Attach the intended bar, the musical result and the first planned return."""
    plan = raw[raw[:, sc.KIND] == ol.OUTLINE]
    n = int(np.sum(raw[:, sc.KIND] == sc.BAR))
    n = max(0, n - int(raw[-1, sc.KIND] not in (sc.EOS, sc.MORE)))
    body = codec.decode(raw, partial=True)
    if not n:
        return {"length": len(plan), "details": []}
    bars = np.flatnonzero(body[:, 0] == codec.bar)
    if len(bars) > n:
        body = body[: bars[n]]
    actual = codec.features(body)
    sequence = bar_sets(body, codec.vocab, n)
    if len(actual) != n or len(plan) < n:
        raise ValueError("Completed bars do not match the outline")
    details = []
    for i, row in enumerate(plan[:n]):
        lag = int(row[sc.A]) - sc.NEW
        details.append(
            {
                "lag": lag,
                "harmony": int(row[sc.B]),
                "heard": int(actual[i, sc.B]),
                "instruments": int(row[sc.VELOCITY]) - 1,
                "played": int(actual[i, sc.VELOCITY]) - 1,
                "overlap": overlap(sequence[i], sequence[i - lag]) if lag else None,
            }
        )
    return {"length": len(plan), "details": details, "triplet": first(plan[:n])}


def analyze(path, model, codec, digest):
    panel = read(path.parent / "panel.json")
    if panel["weights_sha256"] != digest or panel["architecture"] != "score":
        raise ValueError("Choose the same score checkpoint as the sample")
    with np.load(path.with_suffix(".score.npz"), allow_pickle=False) as d:
        raw = d["score"]
        report = measure(
            model,
            codec,
            raw,
            Policy(**panel["policy"]),
            hidden=d.get("hidden"),
            trace=d.get("trace"),
        )
        if model.outline:
            report["outline"] = outline_trace(codec, raw)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
        np.testing.assert_array_equal(compound_rows(raw, codec), d["rows"])
    report.update(
        weights=digest, midi=sha(path), score=sha(path.with_suffix(".score.npz"))
    )
    dest = path.with_suffix(".replay.json")
    write(dest, report)
    print(dest, report["diagnostics"], len(report["decisions"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("midi", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, _, _ = checkpoint(args.weights)
    for path in args.midi:
        analyze(path, model, codec, digest)


if __name__ == "__main__":
    main()
