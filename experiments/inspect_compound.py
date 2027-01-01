"""Measure generation feedback in teacher-forced replays of captured MIDI rows.

Replay includes exactly the previous sampled fields. No MIDI sorting or
re-tokenization is used. The activation lens at intermediate blocks is a
diagnostic projection, not a separately trained predictor.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.capture import checkpoint
from src.compound_codec import model_rows


def nucleus(logits, top_p=1.0, temperature=0.95):
    scores = logits.float() / temperature
    if top_p == 1:
        return scores.softmax(-1)
    sorted_scores, order = scores.sort(descending=True)
    probs = sorted_scores.softmax(-1)
    probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0.0)
    return torch.zeros_like(probs).scatter_(
        -1, order, probs / probs.sum(-1, keepdim=True)
    )


def meter_limits(model, rows):
    limits = torch.tensor([model.meter_steps.get(int(t), 0) for t in rows[:, 0]])
    idx = torch.where(limits > 0, torch.arange(len(limits)), 0).cummax(0).values
    return limits[idx]


def describe_next(model, h, rows, limits, top_p):
    """Probability of sampling the current note again, through every field.

    All queries must be immediately after a note. Event mask ignores the
    final two slots of the finite budget. No duplicate rejection in this
    diagnostic, so the exact repeat probability is for the raw policy.
    """
    event_logits = model.event_head(h)
    event_logits[..., 3:] = -torch.inf
    probs = nucleus(event_logits, top_p)
    p = probs[..., 1]
    result = {"bar": probs[..., 0], "end": probs[..., 2]}
    position = model.positions[model.labels[1, rows[:, 1]]]
    for i, logits in enumerate(model._note_logits(h, rows), 1):
        wanted = model.labels[i, rows[:, i]]
        if i == 1:
            valid = (model.positions >= position[:, None]) & (
                model.positions < limits[:, None]
            )
            result["backwards_or_out_of_meter"] = (
                logits.float().softmax(-1) * (~valid)
            ).sum(-1)
            logits = logits.masked_fill(~valid, -torch.inf)
        if i == 3:
            logits = logits.masked_fill(
                model.drum_pitches != (rows[:, 2] == model.drum)[:, None], -torch.inf
            )
        q = nucleus(logits, top_p)
        p = p * q[..., torch.arange(len(rows)), wanted]
        if i == 1:
            result["stay"] = p
        if i == 3:
            result["same_onset_program_pitch"] = p
    result["same_row"] = p
    return result


def repeat_spans(rows, note):
    # Number of consecutive identical note rows ending at the current row.
    if not len(rows):
        return np.array([], dtype=np.int64)
    changed = np.r_[True, np.any(rows[1:] != rows[:-1], axis=1)]
    index = np.arange(len(rows))
    count = index + 1 - np.maximum.accumulate(np.where(changed, index, 0))
    return np.where(rows[:, 0] == note, count, 0)


def make_masks(x, model):
    r = repeat_spans(x.numpy(), model.note)
    note = x[:, 0] == model.note
    masks = {
        "all": note,
        "no_adjacent_copy": note & (torch.as_tensor(r) == 1),
        "copy_2_to_4": note & torch.as_tensor((r >= 2) & (r <= 4)),
        "copy_5_to_31": note & torch.as_tensor((r >= 5) & (r <= 31)),
        "copy_32plus": note & torch.as_tensor(r >= 32),
    }
    return {k: v for k, v in masks.items() if v.any()}


def avg(v, idx):
    return float(v[..., idx].mean())


@torch.inference_mode()
def inspect(model, x, actual=None):
    rows = x[:-1]
    masks = make_masks(rows, model)
    sel = masks.get("copy_32plus", masks["all"]).nonzero().flatten()
    sel = sel[torch.linspace(0, len(sel) - 1, min(len(sel), 128)).round().long()]
    state = model._embed(rows[None])
    embedded = model.form(state, rows[None, :, 0]) if model.form is not None else state
    summaries = {}
    model.eval()
    hooks = []
    bar = (rows[:, 0] == model.bar).cumsum(0)
    lag = bar[sel, None] - bar[None, :]
    rel = sel[:, None] - torch.arange(len(rows))[None, :]
    same = (rows[sel, None, :] == rows[None, :, :]).all(-1)
    attentions = []
    activations = []
    limits = meter_limits(model, rows)

    def capture_att(module, args, kwargs):
        h = kwargs["hidden_states"]
        c, s = kwargs["position_embeddings"]
        q, k = [
            proj(h).view(1, len(rows), -1, module.head_dim).transpose(1, 2)
            for proj in (module.q_proj, module.k_proj)
        ]
        q, k = apply_rotary_pos_emb(q, k, c, s)
        a = (q[0, :, sel] @ k[0].transpose(-1, -2)) * module.scaling
        a = a.masked_fill(rel < 0, -torch.inf).softmax(-1)

        def mass(mask):
            return ((a * mask).sum(-1).mean(-1)).tolist()

        attentions.append(
            {
                "current": mass(rel == 0),
                "same_prior_row": mass(same & (rel > 0)),
                "prior_bars": mass(lag > 0),
                "recent16": mass((rel <= 16) & (rel >= 0)),
                "lags": {str(t): mass(lag == t) for t in (1, 2, 4, 8, 16, 32)},
            }
        )

    def capture_layer(module, args, result):
        h = result[0]
        u = h[sel]
        z = h[(sel - 1).clamp_min(0)]
        lens = describe_next(model, model.backbone.norm(u), rows[sel], limits[sel], 1.0)
        activations.append(
            {
                "rms": float(u.square().mean().sqrt()),
                "cosine_adjacent": float(F.cosine_similarity(u, z).mean()),
                "lens_repeat": float(lens["same_row"].mean()),
                "lens_stay": float(lens["stay"].mean()),
            }
        )

    for layer in model.backbone.layers:
        hooks.append(
            layer.self_attn.register_forward_pre_hook(capture_att, with_kwargs=True)
        )
        hooks.append(layer.register_forward_hook(capture_layer))
    try:
        h = model.backbone(inputs_embeds=embedded, use_cache=False).last_hidden_state[0]
    finally:
        for hook in hooks:
            hook.remove()
    if actual is not None:
        summaries["cached_cosine_min"] = float(F.cosine_similarity(h, actual).min())
        summaries["cached_max_abs"] = float((h - actual).abs().max())
    summaries.update(
        activations=activations, attention=attentions, queries=sel.tolist()
    )
    summaries["memory_fraction_rms"] = float(
        (embedded - state).square().mean().sqrt() / state.square().mean().sqrt()
    )

    def evaluate(hidden):
        scored = {}
        valid = masks["all"]
        for top in (1.0, 0.95):
            scores = describe_next(
                model, hidden[valid], rows[valid], limits[valid], top
            )
            scored[str(top)] = {
                name: {
                    "n": int(mask.sum()),
                    **{k: avg(v, mask[valid]) for k, v in scores.items()},
                }
                for name, mask in masks.items()
            }
        return scored

    summaries["policy"] = evaluate(h)
    noform = model.backbone(inputs_embeds=state, use_cache=False).last_hidden_state[0]
    summaries["no_form"] = evaluate(noform)
    summaries["observed"] = {}
    for name, mask in masks.items():
        summaries["observed"][name] = float(
            (rows[mask] == x[1:][mask]).all(-1).float().mean()
        )
    summaries["loss"] = {}
    for key, hidden in [("normal", h), ("no_form", noform)]:
        fields = [model.event_head(hidden), *model._note_logits(hidden, x[1:])]
        losses = [
            float(
                F.cross_entropy(y, model.labels[i, x[1:, i]], reduction="sum")
                / (x[1:, 0] == model.note).sum()
                / math.log(2)
            )
            for i, y in enumerate(fields)
        ]
        summaries["loss"][key] = losses
    return summaries


def load_validation(cache, vocab, count, limit):
    with np.load(cache, allow_pickle=False) as d:
        assert json.loads(str(d["vocab"])) == vocab
        array = d["validation"]
        offsets = np.r_[0, d["validation_lengths"].cumsum()]
    rng = np.random.default_rng(20261214)
    for idx in rng.permutation(len(offsets) - 1)[:count]:
        rows = array[offsets[idx] : offsets[idx + 1]]
        body = rows[model_rows(rows, vocab)][: limit - 1]
        yield (
            f"val_{idx}",
            torch.tensor(
                np.vstack(([vocab["BOS_None"]] + [vocab["PAD_None"]] * 5, body)),
                dtype=torch.long,
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument("--folder", type=Path, default=Path("data/research/activation"))
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--validation", type=int, default=24)
    parser.add_argument("--limit", type=int, default=2048)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model, vocab = checkpoint(args.weights)

    def save(name, x, h):
        path = args.folder / f"{name}.json"
        if path.exists():
            return
        info = inspect(model, x, h)
        path.write_text(json.dumps(info, allow_nan=False))
        print(
            name,
            len(x),
            info.get("cached_cosine_min"),
            {
                k: (v["n"], round(v["same_row"], 4), round(v["stay"], 4))
                for k, v in info["policy"]["1.0"].items()
            },
            round(sum(info["loss"]["normal"]), 3),
            round(sum(info["loss"]["no_form"]), 3),
            flush=True,
        )

    for p in sorted(args.folder.glob("*.npz")):
        with np.load(p) as data:
            x = torch.tensor(data["rows"][: args.limit], dtype=torch.long)
            h = torch.tensor(data["hidden"][: len(x) - 1])
            save(p.stem, x, h)
    for name, x in load_validation(args.cache, vocab, args.validation, args.limit):
        save(name, x, None)


if __name__ == "__main__":
    main()
