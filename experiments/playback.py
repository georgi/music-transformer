"""Synchronize actual generated MIDI with counterfactual attention at each onset.

For each pitched attack, find the highest-weight pitched note in an earlier
bar of this exact generation. Remove just that edge for one query, renormalize
that head and recompute the remaining layers. Discard the intervention before
playing the next event. No note or attention output is edited in the audio.
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from symusic import Score
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.steer import Focus, Steer


def midi_clock(rows, vocab, score=None):
    """Match the attack time, program and pitch of each row to the decoded MIDI."""
    names = {i: k for k, i in vocab.items()}
    t, bar, length, step = 0.0, 0, 0.0, 0.0
    played, notes = Counter(), {}
    for i, row in enumerate(rows):
        if row[0] == vocab["Bar_None"]:
            t += length
            bar += 1
        elif names[row[0]].startswith("TimeSig_"):
            a, b = map(int, names[row[0]].split("_")[1].split("/"))
            length, step = 2 * a / b, 0.5 / b
        elif row[0] == vocab["MASK_None"]:
            pos, pg, pitch = (int(names[k].split("_")[1]) for k in row[1:4])
            ms = round(1000 * (t + step * pos))
            played[ms, pg, pitch] += 1
            if pg != -1:
                notes[i] = (ms, bar, pitch, pg)
    if score is not None:
        actual = Counter(
            (round(500 * n.time / score.tpq), -1 if tr.is_drum else tr.program, n.pitch)
            for tr in score.tracks
            for n in tr.notes
        )
        if actual != played:
            raise ValueError(
                f"Mismatch between MIDI and generated rows: {len(played - actual)} missing events"
            )
        if any(abs(t.qpm - 120) > 0.01 for t in score.tempos):
            raise ValueError("Unexpected tempo")
    return notes


class RemoveLink:
    """Installed after Steer so the measured trajectory includes its intervention."""

    def __init__(self, steer, bars, melodic):
        self.steer = steer
        self.bars, self.melodic = bars, melodic
        self.mode = None
        self.error = 0.0

    def prepare(self, attn, args, kw):
        if not self.mode:
            return
        s = self.steer
        h = kw["hidden_states"]
        c, sine = kw["position_embeddings"]
        q = F.linear(
            h,
            attn.q_proj.weight[s.sl],
            attn.q_proj.bias[s.sl] if attn.q_proj.bias is not None else None,
        )[:, None]
        self.q = apply_rotary_pos_emb(q, q, c, sine)[0][0, 0, 0]
        self.cache = kw["past_key_values"]

    def intervene(self, mod, args):
        if not self.mode:
            return
        s = self.steer
        layer = self.cache.layers[s.focus.layer - 1]
        k, v = layer.keys[0, s.focus.head - 1], layer.values[0, s.focus.head - 1]
        logits = (k @ self.q).float() * s.attn.scaling
        if self.mode == "without_head":
            out = args[0].clone()
            out[0, 0, s.sl] = 0
            return (out,)
        if self.mode == "without_steering":
            out = args[0].clone()
            out[0, 0, s.sl] = logits.softmax(-1) @ v
            return (out,)
        if s.source and s.focus.bias:
            logits[s.starts[s.source] : s.starts[s.source + 1]] += s.focus.bias
        p = logits.softmax(-1)
        measured = args[0][0, 0, s.sl]
        predicted = (p @ v) * s.focus.scale
        self.error = max(self.error, float((predicted - measured).abs().max()))
        # No information about the upcoming pitch is used to select the edge.
        n = len(k)
        allowed = self.melodic[:n] & (self.bars[:n] < self.bars[n - 1])
        if not allowed.any():
            self.edge = None
            return
        key = int(logits.masked_fill(~allowed, -torch.inf).argmax())
        self.edge = (key, float(p[key]), float(p[allowed].sum()))
        logits[key] = -torch.inf
        updated = args[0].clone()
        updated[0, 0, s.sl] = (logits.softmax(-1) @ v) * s.focus.scale
        return (updated,)

    def __enter__(self):
        a = self.steer.attn
        self.hooks = [
            a.register_forward_pre_hook(self.prepare, with_kwargs=True),
            a.o_proj.register_forward_pre_hook(self.intervene),
        ]
        return self

    def __exit__(self, *args):
        for h in self.hooks:
            h.remove()
        self.cache = None


@torch.inference_mode()
def replay(model, rows, clock, start_ms, end_ms, focus, additional=()):
    """Report untempered pitch probabilities, holding the actual position and instrument fixed."""
    if model.training:
        raise ValueError("Use an evaluation checkpoint")
    chosen = [i for i, (ms, *_) in clock.items() if start_ms <= ms < end_ms]
    if not chosen:
        return [], 0.0, {}
    x = torch.as_tensor(rows, dtype=torch.long)
    bars = (x[:, 0] == model.bar).cumsum(0)
    melodic = (x[:, 0] == model.note) & (x[:, 2] != model.drum)
    wanted = set(chosen)

    def probability(output, target):
        h = output.last_hidden_state[:, -1]
        state = model.project(h)
        for j in range(2):
            state = model.updates[j](state, model.attribute(target[j + 1 : j + 2]))
        return float(model.heads[2](state).softmax(-1)[0, model.labels[3, target[3]]])

    cache = memory = None
    records = []
    with ExitStack() as stack:
        steers = [
            stack.enter_context(Steer(model, replace(focus, head=j)))
            for j in (focus.head, *additional)
        ]
        s = steers[0]
        edit = stack.enter_context(RemoveLink(s, bars, melodic))
        for i in range(max(chosen)):
            row = x[i].view(1, 1, 6)
            emb = model._embed(row)
            if model.form:
                emb, memory = model.form.step(emb, row[..., 0], memory)
            j = i + 1
            test = j in wanted and bars[i] > 1
            if test:
                # The backbone updates its KV cache in place. Drop every
                # layer's just-created entry before the real forward pass.
                before = len(s.trace)
                counterfactuals = {}
                variants = ["without", "without_head"]
                if focus.scale != 1 or focus.bias:
                    variants.append("without_steering")
                for mode in variants:
                    edit.mode = mode
                    changed = model.backbone(
                        inputs_embeds=emb, past_key_values=cache, use_cache=True
                    )
                    counterfactuals[mode] = probability(changed, x[j])
                    edit.mode = None
                    for hook in steers:
                        del hook.trace[before:]
                    cache = changed.past_key_values
                    cache.crop(i)
                    if cache.get_seq_length() != i:
                        raise RuntimeError("Counterfactual cache was not discarded")
            actual = model.backbone(
                inputs_embeds=emb, past_key_values=cache, use_cache=True
            )
            cache = actual.past_key_values
            if test and edit.edge is not None:
                key, weight, total = edit.edge
                records.append(
                    {
                        "index": j,
                        "target": clock[j],
                        "key": key,
                        "source": clock[key],
                        "weight": weight,
                        "earlier": total,
                        "with": probability(actual, x[j]),
                        **counterfactuals,
                    }
                )
        if edit.error > 0.0001:
            raise ValueError(f"Head reconstruction failed ({edit.error})")
        return records, edit.error, {hook.focus.head: hook.trace for hook in steers}


def export(model, vocab, digest, path, start, seconds, dest, layer, head):
    info = json.loads((path.parent / "panel.json").read_text())
    if info["weights_sha256"] != digest:
        raise ValueError("The clip and checkpoint have different digests")
    focus = (
        Focus(**info["focus"])
        if "focus" in info
        else Focus(layer=layer, head=head, bias=0.0)
    )
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        rows = data["rows"]
    clock = midi_clock(rows, vocab, Score(path))
    records, error, steering = replay(
        model,
        rows,
        clock,
        round(start * 1000),
        round((start + seconds) * 1000),
        focus,
        info.get("additional_heads", []),
    )
    for j, trace in steering.items():
        if not trace:
            continue
        suffix = ".steering.npy" if j == focus.head else f".h{j}.steering.npy"
        archived = np.load(path.with_suffix(suffix))[: len(trace)]
        np.testing.assert_allclose(
            archived[:, :5], np.array(trace)[:, :5], atol=5e-5, rtol=0.0
        )
    payload = {
        "layer": focus.layer,
        "head": focus.head,
        "weights": digest,
        "midi": sha(path),
        "start": start,
        "seconds": seconds,
        "error": error,
        "records": records,
    }
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(payload, allow_nan=False))
    good = [r for r in records if r["weight"] >= 0.5]
    print(
        dest,
        len(records),
        "majority",
        len(good),
        "P change",
        round(np.mean([r["with"] - r["without"] for r in good]), 4) if good else None,
        "max error",
        error,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("listening.json")
    )
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument("--groups", nargs="+", default=["gain", "cue", "reprise"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--layer", type=int, default=7)
    parser.add_argument("--head", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    digest = sha(args.weights)
    done = set()
    for g in json.loads(args.manifest.read_text()):
        if g["id"] in args.groups:
            done.add(g["id"])
            for i, t in enumerate(g["takes"]):
                export(
                    model,
                    vocab,
                    digest,
                    args.root / t["midi"],
                    t["start"],
                    t["seconds"],
                    args.root / "listen" / "traces" / f"{g['id']}-{i}.json",
                    args.layer,
                    args.head,
                )
    if done != set(args.groups):
        parser.error("Unknown comparison")


if __name__ == "__main__":
    main()
