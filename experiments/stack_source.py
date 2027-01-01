"""Did one large cluster cause another? Intervene on a specific earlier onset."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.compare import read, write
from experiments.score_history import splice
from experiments.score_panel import checkpoint, verify_sample
from experiments.stack_trace import decision, masks
from src import score_codec as sc
from src.score_sampling import Policy, ScoreSampler, ScoreState, append_cache


def span(raw, start):
    """A complete onset of one pitched instrument within a written part."""
    if not 0 < start < len(raw) - 1:
        raise ValueError("Invalid row index")
    key = [sc.KIND, sc.LINK, sc.A]
    if raw[start, sc.KIND] != sc.NOTE or raw[start, sc.PROGRAM] == sc.DRUM:
        raise ValueError("Need a pitched note")
    same = np.all(raw[:, key] == raw[start, key], axis=1)
    if same[start - 1] or same[-1]:
        raise ValueError("Need a complete onset starting at this row")
    return start, start + int(np.flatnonzero(~same[start:])[0])


def rebuild(codec, rows, policy):
    state = ScoreState(codec, references=policy.references)
    for row in rows[1:]:
        fields = row[:5].tolist()
        if not state.allows(*fields):
            raise ValueError("Deletion created an invalid performance")
        state.push(*fields)
    return state


def positions(size, first, cut):
    return torch.cat((torch.arange(first), torch.arange(cut, size)))


@torch.inference_mode()
def trial(model, codec, raw, policy, source, target, keep=1):
    if (
        model.echo
        or model.vertical
        or model.pointer
        or model.onsets
        or model.rotary != "token"
    ):
        raise ValueError("Use the original Score or Outline note predictor")
    lo, cut = span(raw, source)
    start, end = span(raw, target)
    first = lo + keep
    if not (lo < first < cut < start) or (
        raw[lo, sc.PROGRAM] != raw[start, sc.PROGRAM]
    ):
        raise ValueError("Use a later onset of the same instrument")
    queries, counts, _, kinds, choices = masks(codec, raw[: end + 1], policy)
    size = end - start
    if queries[-size:] != list(range(start, end)) or counts[-size] != 1:
        raise ValueError("Wrong note positions")
    x = torch.tensor(raw[:end], dtype=torch.long)
    full = model.contextualize(x[None])
    ids = torch.arange(end)
    shorter = positions(end, first, cut)
    edited = rebuild(codec, x[shorter].numpy(), policy)
    reduced = model.contextualize(torch.tensor(edited.rows)[None])
    pos = x[start:, sc.A]
    pitch = x[start:, sc.B]
    # All notes in this chord receive a common bar and outline contribution.
    # The earlier edit can change the bar summary, including on the query.
    for embeds in (full, reduced):
        diff = embeds[:, -size:] - model.embed(x[None, start:])
        torch.testing.assert_close(diff, diff[:, :1].expand_as(diff))
    diagnostics = {}
    effects = {}

    def observe(label, h):
        y = decision(model, h[0], choices[-size:], kinds[-size:], pitch, pos, policy)
        raw_k = (model.event_head(h[0]) / policy.temperature).softmax(-1)
        values = {k: v.tolist() for k, v in y.items() if v.ndim == 1}
        values["raw_track"] = raw_k[:, sc.TRACK].tolist()
        effects[label] = values

    def predict(label, embeds, index, *, cache=False):
        out = model.backbone(
            inputs_embeds=embeds, position_ids=index[None], use_cache=cache
        )
        h = out.last_hidden_state[:, -size:]
        observe(label, h)
        return h, out.past_key_values

    h0, old = predict("original", full, ids, cache=True)
    h1, ablated = predict("no_attention", full[:, shorter], shorter, cache=True)
    predict("shorter_at_original_positions", reduced, shorter)
    predict("shorter", reduced, torch.arange(len(shorter)))
    # Remove the same number of earlier written notes on the same program
    # from attention while preserving their effect on summary embeddings.
    before = (
        ((x[:lo, sc.KIND] == sc.NOTE) & (x[:lo, sc.PROGRAM] == x[lo, sc.PROGRAM]))
        .nonzero()
        .flatten()
    )
    if len(before) >= cut - first:
        control = torch.ones(end, dtype=torch.bool)
        control[before[-(cut - first) :]] = False
        predict("control", full[:, control], ids[control])
    for name, direct, relay in (
        ("original", True, True),
        ("no_attention", False, False),
        ("no_direct", False, True),
        ("no_relay", True, False),
    ):
        past = splice(
            old,
            ablated,
            first=first,
            cut=cut,
            start=start,
            direct=direct,
            relay=relay,
        )
        h = model.backbone(
            inputs_embeds=full[:, start:],
            position_ids=ids[None, start:],
            past_key_values=past,
            use_cache=True,
        ).last_hidden_state
        if name in effects:
            expected = h0 if name == "original" else h1
            torch.testing.assert_close(h, expected, rtol=2e-4, atol=2e-4)
            diagnostics[name] = float((h - expected).abs().max())
        else:
            observe(name, h)
    return {
        "source": [lo, cut],
        "target": [start, end],
        "keep": keep,
        "effects": effects,
        "replay_error": diagnostics,
    }, np.asarray(edited.rows, dtype=raw.dtype)


@torch.inference_mode()
def widths(model, codec, prefix, policy, seeds, batch):
    """Continue through this onset only, allowing pitches and dynamics to vary."""
    groups = continue_part(model, codec, prefix, policy, seeds, batch)
    return [1 + len(x) for x in groups]


@torch.inference_mode()
def continue_part(model, codec, prefix, policy, seeds, batch, *, full=False, edit=None):
    """Draw to the next tick or the end of one part, sharing a fixed prefix."""
    state = rebuild(codec, prefix, policy)
    if not state.writing or prefix[-1, sc.KIND] != sc.NOTE:
        raise ValueError("End the prefix on the first pitch of an onset")
    if (
        model.pointer
        or model.echo
        or model.vertical
        or model.onsets
        or model.reprise
        or model.rotary != "token"
    ):
        raise ValueError("Unsupported note memory")
    horizon = sc.PITCHES - state.pitch + 1
    if full:
        horizon += (codec.limits[state.meter] - state.position) * sc.PITCHES
        horizon = min(int(horizon), model.context - len(prefix))
    limit = len(prefix) + horizon
    if limit > model.context or batch < 1 or horizon < 1:
        raise ValueError("Not enough space to finish the chord")
    x = torch.tensor(prefix, dtype=torch.long)[None]
    contextual = model.contextualize(x)
    bias = contextual[:, -1:] - model.embed(x[:, -1:])
    out = model.backbone(inputs_embeds=contextual, use_cache=True)
    if edit:
        edit(out.past_key_values)
    results = []
    for start in range(0, len(seeds), batch):
        group = seeds[start : start + batch]
        past = append_cache(model, limit)
        for i, layer in enumerate(out.past_key_values.layers):
            past.update(
                layer.keys.expand(len(group), -1, -1, -1),
                layer.values.expand(len(group), -1, -1, -1),
                i,
            )
        h = out.last_hidden_state[0, -1].expand(len(group), -1)
        streams = []
        for seed in group:
            s = ScoreSampler(model, codec, seed, policy, trace=False, reserve=False)
            s.state = deepcopy(state)
            streams.append(s)
        notes = [[] for _ in group]
        live = set(range(len(group)))
        for _ in range(horizon):
            token = torch.zeros((len(group), 1, sc.COLUMNS), dtype=torch.long)
            for i in sorted(live):
                row = streams[i].choose(h[i])
                if row[sc.KIND] != sc.NOTE or (
                    not full and row[sc.A] != state.position
                ):
                    live.remove(i)
                else:
                    notes[i].append(row)
                    token[i, 0] = torch.tensor(row)
            if not live:
                break
            h = model.backbone(
                inputs_embeds=model.embed(token) + bias,
                past_key_values=past,
                use_cache=True,
            ).last_hidden_state[:, 0]
        if live:
            raise ValueError("Insufficient budget to complete the sampled part")
        results.extend(notes)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--keep", type=int, default=1)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    digest = sha(args.weights)
    model, codec, _, step = checkpoint(args.weights)
    manifest = read(args.sample.parent / "panel.json")
    if manifest["weights_sha256"] != digest or sha(args.weights) != digest:
        raise ValueError("Use the original weights")
    base = args.sample.with_suffix("").with_suffix("")
    verify_sample(base, int(base.name.removeprefix("sample-")))
    if sha(args.sample) != read(base.with_suffix(".json"))["score_sha256"]:
        raise ValueError("Unexpected sample")
    policy = Policy(**manifest["policy"])
    with np.load(args.sample, allow_pickle=False) as data:
        raw = data["score"]
    result, short = trial(
        model, codec, raw, policy, args.source, args.target, args.keep
    )
    result.update(step=step, weights=digest, sample=sha(args.sample))
    for k, e in result["effects"].items():
        print(k, np.round(e["p_same"][:8], 4), flush=True)
    seeds = list(range(193701, 193701 + args.draws))
    if seeds:
        result["draws"] = {"seeds": seeds}
        removed = len(raw[: result["target"][1]]) - len(short)
        for name, prefix in (
            ("original", raw[: args.target + 1]),
            ("shorter", short[: args.target + 1 - removed]),
        ):
            vals = widths(model, codec, prefix, policy, seeds, args.batch)
            result["draws"][name] = vals
            print(name, np.mean(vals), np.median(vals), max(vals), flush=True)
    write(args.out, result)


if __name__ == "__main__":
    main()
