"""Steer one measured attention head at generation time, keeping note sampling intact.

A cue adds a fixed logit bias to keys in a chosen, previously generated bar.
No validation prompt, audio, MIDI, or future tokens are inserted. Before the
first cue, the default (scale=1) policy is identical to the ramp control.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from experiments.capture import checkpoint
from experiments.colab import sha
from experiments.panel import SEEDS, register, save_sample
from experiments.policies import sampler_adjustment
from src.music_corpus import tokenizer


@dataclass(frozen=True)
class Focus:
    layer: int = 7
    head: int = 2
    scale: float = 1.0
    bias: float = 4.0
    first: int = 21
    span: int = 8
    period: int = 32
    lag: int = 16

    def __post_init__(self):
        if (
            min(self.layer, self.head, self.first, self.span, self.period, self.lag) < 1
            or self.span > self.period
            or self.first <= self.lag
        ):
            raise ValueError("Invalid head or bar schedule")

    def source(self, bar):
        if bar < self.first or (bar - self.first) % self.period >= self.span:
            return 0
        return bar - self.lag


class Steer:
    def __init__(self, model, focus):
        self.model = model
        self.focus = focus
        self.attn = model.backbone.layers[focus.layer - 1].self_attn
        dim = self.attn.head_dim
        if not 1 <= focus.head <= self.attn.config.num_attention_heads:
            raise ValueError("Invalid attention head")
        self.sl = slice((focus.head - 1) * dim, focus.head * dim)
        self.starts = [0]
        self.index = 0
        self.trace = []
        self.hooks = []
        self.query = None
        self.cache = None

    def track(self, mod, args):
        x = args[0]
        if x.ndim == 3 and x.size(0) == 1 and x.size(1) > 1 and self.index == 0:
            if self.focus.scale != 1.0:
                raise ValueError("Prefix reuse requires unchanged gains")
            self.starts.extend(torch.where(x[0, :, 0] == self.model.bar)[0].tolist())
            self.index = x.size(1)
            return
        if x.shape != (1, 1, 6):
            raise ValueError("Requires one cached row at a time")
        if int(x[0, 0, 0]) == self.model.bar:
            self.starts.append(self.index)
        self.index += 1

    def prepare(self, attn, args, kwargs):
        self.query = None
        bar = len(self.starts) - 1
        if kwargs["hidden_states"].shape[1] > 1:
            if bar >= self.focus.first:
                raise ValueError("Prefix contains part of the treatment")
            self.source = 0
            return
        self.source = self.focus.source(bar)
        if not self.source or self.focus.bias == 0:
            return
        h = kwargs["hidden_states"]
        c, s = kwargs["position_embeddings"]
        q = F.linear(
            h,
            attn.q_proj.weight[self.sl],
            attn.q_proj.bias[self.sl] if attn.q_proj.bias is not None else None,
        )[:, None]
        self.query = apply_rotary_pos_emb(q, q, c, s)[0][0, 0, 0]
        self.cache = kwargs["past_key_values"]

    def intervene(self, mod, args):
        if self.query is None and self.focus.scale == 1.0:
            return None
        current = args[0]
        replacement = current[0, 0, self.sl]
        if self.query is not None:
            # At the output projection the cache includes the current key.
            layer = self.cache.layers[self.focus.layer - 1]
            k = layer.keys[0, self.focus.head - 1]
            v = layer.values[0, self.focus.head - 1]
            if len(k) != self.index:
                raise RuntimeError("Attention cache is misaligned with generation")
            source = slice(self.starts[self.source], self.starts[self.source + 1])
            logits = (k @ self.query).float() * self.attn.scaling
            p = logits.softmax(-1)
            raw = p.to(v.dtype) @ v
            error = float((raw - replacement).abs().max())
            logits[source] += self.focus.bias
            biased = logits.softmax(-1)
            replacement = biased.to(v.dtype) @ v
            self.trace.append(
                (
                    self.index,
                    len(self.starts) - 1,
                    self.source,
                    float(p[source].sum()),
                    float(biased[source].sum()),
                    error,
                )
            )
        output = current.clone()
        output[0, 0, self.sl] = replacement * self.focus.scale
        return (output,)

    def __enter__(self):
        self.hooks = [
            self.model.backbone.embed_tokens.register_forward_pre_hook(self.track),
            self.attn.register_forward_pre_hook(self.prepare, with_kwargs=True),
            self.attn.o_proj.register_forward_pre_hook(self.intervene),
        ]
        return self

    def __exit__(self, *args):
        for h in self.hooks:
            h.remove()
        self.cache = self.query = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("data/lakh-eval/compound-v2/best.pt")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=SEEDS, default="development")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--control", type=Path, help="Verify matching prefixes through the first cue"
    )
    parser.add_argument("--no-prior", action="store_true")
    parser.add_argument(
        "--also",
        type=int,
        nargs="+",
        default=[],
        help="Additional heads in the same layer",
    )
    for k, v in asdict(Focus()).items():
        parser.add_argument("--" + k, type=type(v), default=v)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, vocab = checkpoint(args.weights)
    tok = tokenizer()
    if tok.vocab != vocab:
        raise ValueError("Incompatible tokenizer")
    focus = Focus(**{k: getattr(args, k) for k in asdict(Focus())})
    if len(set(args.also + [focus.head])) != len(args.also) + 1:
        parser.error("Use distinct heads")
    secondary = [replace(focus, head=j) for j in args.also]
    seeds = args.seeds if args.seeds else SEEDS[args.panel]
    prior = (
        {} if args.no_prior else {"ramp": 8, "intro_prior": 1.5, "program_prior": 3.0}
    )
    policy = {
        "max_steps": 8192,
        "temperature": 0.95,
        "top_p": 1.0,
        "max_simultaneous": 32,
    }
    register(
        args.out,
        {
            "weights_sha256": sha(args.weights),
            "seeds": seeds,
            "policy": policy,
            "adjustment": prior,
            "focus": asdict(focus),
            "additional_heads": args.also,
            "torch": str(torch.__version__),
            "threads": args.threads,
            "sampler": sha(Path("src/compound_model.py")),
            "intervention_code": sha(Path(__file__)),
            "prior_code": sha(Path("experiments/policies.py")),
        },
    )
    for seed in seeds:
        path = args.out / f"sample-{seed}"
        if path.with_suffix(".json").exists() and path.with_suffix(".npz").exists():
            continue
        with (
            sampler_adjustment(model, **prior),
            Steer(model, focus) as hook,
            ExitStack() as stack,
        ):
            others = [stack.enter_context(Steer(model, f)) for f in secondary]
            rows = np.array(model.generate(seed=seed, **policy), dtype=np.int16)
        if args.control and focus.scale == 1.0:
            with np.load(args.control / f"sample-{seed}.npz") as data:
                control = data["rows"]
            pos = np.flatnonzero(control[:, 0] == model.bar)
            end = (
                int(pos[focus.first - 1]) + 1
                if len(pos) >= focus.first
                else len(control)
            )
            np.testing.assert_array_equal(rows[:end], control[:end])
        for item in (hook, *others):
            trace = np.array(item.trace, dtype=np.float32).reshape(-1, 6)
            suffix = (
                ".steering.npy" if item is hook else f".h{item.focus.head}.steering.npy"
            )
            np.save(path.with_suffix(suffix), trace)
            if len(trace) and trace[:, 5].max() > 0.0001:
                raise ValueError(
                    "Reconstructed attention differs from the original output"
                )
        save_sample(path, rows, tok, seed, info={"cued_queries": len(hook.trace)})


if __name__ == "__main__":
    main()
