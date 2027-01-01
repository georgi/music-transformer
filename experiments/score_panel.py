"""Generate and inspect the track-wise model on the shared, unprompted seed panels."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.colab import sha
from experiments.panel import SEEDS, register, save_sample
from experiments.score_batch import BatchedDecoder
from src import outline as ol
from src import score_binding as sb
from src import score_codec as sc
from src import score_echo as se
from src import score_forecast as sf
from src import score_motif as sm
from src import score_onsets as so
from src import score_pointer as sp
from src import score_profile as sr
from src import score_reprise as rp
from src import score_vertical as sv
from src.music_corpus import tokenizer
from src.pretraining import read_checkpoint
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState

SAMPLER = (
    "src/score_model.py",
    "src/score_rotary.py",
    "src/score_vertical.py",
    "src/score_pointer.py",
    "src/score_binding.py",
    "src/score_echo.py",
    "src/score_onsets.py",
    "src/score_profile.py",
    "src/score_reprise.py",
    "src/score_forecast.py",
    "src/score_motif.py",
    "src/score_sampling.py",
    "src/score_codec.py",
    "src/outline.py",
    "src/music_corpus.py",
    "src/compound_codec.py",
    "src/compound_form.py",
    "src/compound_model.py",
    "experiments/score_panel.py",
    "experiments/score_batch.py",
    "experiments/panel.py",
)


def checkpoint(path):
    state = read_checkpoint(path)
    if (
        state["run"].get("architecture") != "score"
        or state["run"].get("codec") != sc.VERSION
    ):
        raise ValueError("Incompatible score checkpoint")
    if state["run"].get("backbone", "llama") != state["spec"].get("backbone", "llama"):
        raise ValueError("Inconsistent score backbone")
    model = ScoreModel(**state["spec"])
    model.load_state_dict(state["model"])
    if state["run"].get("outline") != (ol.VERSION if model.outline else None):
        raise ValueError("Incompatible outline representation")
    codec = ol.OutlineCodec if model.outline else sc.ScoreCodec
    if state["run"].get("vertical") != (sv.VERSION if model.vertical else None):
        raise ValueError("Incompatible vertical pitch context")
    if state["run"].get("pointer") != (sp.VERSION if model.pointer else None):
        raise ValueError("Incompatible part pointer")
    if state["run"].get("binding") != (sb.VERSION if model.binding else None):
        raise ValueError("Incompatible outline binding")
    if state["run"].get("echo") != (se.VERSION if model.echo else None):
        raise ValueError("Incompatible editable source mechanism")
    if state["run"].get("onsets") != (so.VERSION if model.onsets else None):
        raise ValueError("Incompatible onset counts")
    if state["run"].get("profile") != (sr.VERSION if model.profile else None):
        raise ValueError("Incompatible reuse profile")
    if state["run"].get("reprise") != (rp.VERSION if model.reprise else None):
        raise ValueError("Incompatible reprise representation")
    if state["run"].get("forecast") != (sf.config() if model.forecast else None):
        raise ValueError("Incompatible bar forecasts")
    motif = state["run"].get("motif")
    if model.motif is not None:
        if not isinstance(motif, dict) or motif != sm.config(motif.get("weight", 0)):
            raise ValueError("Incompatible motif targets")
    elif motif is not None:
        raise ValueError("Unexpected motif targets")
    if state["run"].get("passage") != (sb.PASSAGE_VERSION if model.passage else None):
        raise ValueError("Incompatible passage cues")
    if model.passage:
        codec = sb.PassageCodec
    if model.reprise:
        codec = rp.RepriseCodec
    return (
        model.eval(),
        codec(state["vocab"], profile=bool(model.profile)),
        state["run"],
        state["step"],
    )


def compound_rows(raw, codec):
    """Expand to the exact same event vocabulary as the chronological baseline."""
    body = codec.decode(raw, partial=True)
    vocab = codec.vocab
    rows = np.zeros((len(body) + 1 + int(raw[-1, 0] == sc.EOS), 6), dtype=np.int16)
    rows[0, 0] = vocab["BOS_None"]
    rows[1 : 1 + len(body)] = body
    if raw[-1, 0] == sc.EOS:
        rows[-1, 0] = vocab["EOS_None"]
    if (rows[:, 0] == codec.note).sum() != int(raw[:, sc.COUNT].sum()):
        raise ValueError("Reference expansion changed the note count")
    return rows


def verify(raw, codec, references=True):
    state = ScoreState(codec, references=references, continuation=raw[0, 0] == sc.CONT)
    if raw[0].tolist() != state.rows[0]:
        raise ValueError("Unexpected start row")
    for i, row in enumerate(raw[1:].tolist(), 1):
        if not state.allows(*row[:5]):
            raise ValueError(f"Unreachable event at {i}")
        if state.push(*row[:5]) != row:
            raise ValueError(f"Side information differs at {i}")


def sample(model, codec, path, seed, policy, limit, *, trace=True, capture=0):
    sampler = ScoreSampler(model, codec, seed, policy, trace=trace)
    hidden = []

    def record(module, args, result):
        if len(hidden) < capture:
            hidden.append(result.last_hidden_state[0, -1].clone())

    handle = model.backbone.register_forward_hook(record) if capture else None
    try:
        raw = sampler.generate(limit)
    finally:
        if handle:
            handle.remove()
    return save_generated(path, seed, raw, sampler, hidden=hidden)


def save_generated(path, seed, raw, sampler, *, hidden=None, info=None):
    tok, codec = tokenizer(), sampler.state.codec
    if codec.vocab != tok.vocab:
        raise ValueError("Incompatible vocabulary")
    verify(raw, codec, sampler.policy.references)
    rows = compound_rows(raw, codec)
    copies = (raw[:, sc.KIND] == sc.TRACK) & (raw[:, sc.B] > sc.NEW)
    payload = {"score": raw}
    if sampler.model.profile:
        info = {
            **(info or {}),
            "profile": sr.PAIRS[sampler.state.profile - 1],
            "reuse_counts": sampler.state.reuse,
        }
    if sampler.trace is not None:
        payload["trace"] = np.asarray(sampler.trace, dtype=np.float32)
    if hidden:
        payload["hidden"] = torch.stack(hidden).cpu().numpy()
    binary = path.with_suffix(".score.npz")
    np.savez_compressed(binary, **payload)
    return save_sample(
        path,
        rows,
        tok,
        seed,
        info={
            **(info or {}),
            "score_sha256": sha(binary),
            "steps": len(raw),
            "planned_bars": sampler.state.length,
            "declared_programs": len(sampler.state.palette),
            "reached_plan": sampler.state.ended,
            "more": bool(raw[-1, 0] == sc.MORE),
            "parts": int((raw[:, sc.KIND] == sc.TRACK).sum()),
            "references": int(copies.sum()),
            "reused_notes": int(raw[copies, sc.COUNT].sum()),
        },
    )


def verify_sample(path, seed):
    """Verify a finished sample before skipping it on resume."""
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
        rows = d["rows"]
    if (
        meta["seed"] != seed
        or hashlib.sha256(rows.tobytes()).hexdigest() != meta["rows_sha256"]
        or sha(path.with_suffix(".score.npz")) != meta.get("score_sha256")
        or (
            "midi_notes" in meta
            and sha(path.with_suffix(".mid")) != meta.get("midi_sha256")
        )
    ):
        raise ValueError(f"Sample digest mismatch at {path}")
    return meta


def batches(model, codec, seeds, policy, limit, args):
    decoder = BatchedDecoder(model, codec, args.backbone_device)
    for offset in range(0, len(seeds), args.batch):
        batch = seeds[offset : offset + args.batch]
        paths = [args.out / f"sample-{seed}" for seed in batch]
        done = []
        for path, seed in zip(paths, batch, strict=True):
            exists = path.with_suffix(".json").exists()
            if exists:
                verify_sample(path, seed)
            done.append(exists)
        if all(done):
            continue
        results = decoder.generate(
            batch, policy, limit, trace=not args.no_trace, capture=args.capture
        )
        for path, exists, (raw, _, _) in zip(paths, done, results, strict=True):
            if exists:
                with np.load(path.with_suffix(".score.npz"), allow_pickle=False) as d:
                    if not np.array_equal(d["score"], raw):
                        raise ValueError(f"Existing batch replay differs at {path}")
        for path, seed, exists, (raw, s, h) in zip(
            paths, batch, done, results, strict=True
        ):
            if not exists:
                save_generated(path, seed, raw, s, hidden=h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=SEEDS, default="development")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--note-temperature", type=float)
    parser.add_argument(
        "--chord-tail",
        choices=("lakh", "lakh-beat"),
        help="Limit unusually large chords, optionally also dense groups of four ticks",
    )
    parser.add_argument("--copy-bias", type=float, default=0.0)
    parser.add_argument(
        "--passage-bias",
        type=float,
        default=0.0,
        help="Shift log odds of proposing a four-bar cue, leaving the choice of source alone",
    )
    parser.add_argument(
        "--lag-pooling",
        choices=("aliases",),
        help="Add probabilities of earlier names for the same pitched part",
    )
    parser.add_argument(
        "--distant-bias",
        type=float,
        default=0.0,
        help="Additional logit shift for legal references to eight or more bars ago",
    )
    parser.add_argument(
        "--distant-scope",
        choices=("drums", "pitched"),
        help="Limit the distant bonus and repeated-use cost to these instruments",
    )
    parser.add_argument("--no-copy", action="store_true")
    parser.add_argument(
        "--revisit-cost",
        type=float,
        default=0.0,
        help="Logit cost per previous distant retrieval of a part, capped at three",
    )
    parser.add_argument(
        "--alignment-bias",
        type=float,
        default=0.0,
        help="Logit bonus for a reference matching the self-generated outline",
    )
    parser.add_argument("--length", type=int)
    parser.add_argument(
        "--alignment-min-lag",
        type=int,
        default=1,
        help="Apply the alignment bonus only to plans at least this many bars apart",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--backbone-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--capture", type=int, default=0, help="Save the first N final hidden states"
    )
    parser.add_argument("--no-trace", action="store_true")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if digest != sha(args.weights):
        raise ValueError("The checkpoint changed while it was loading")
    limit = args.limit or model.context
    policy = Policy(
        temperature=args.temperature,
        note_temperature=args.note_temperature,
        chord_tail=args.chord_tail,
        copy_bias=args.copy_bias,
        passage_bias=args.passage_bias,
        lag_pooling=args.lag_pooling,
        distant_bias=args.distant_bias,
        distant_scope=args.distant_scope,
        revisit_cost=args.revisit_cost,
        alignment_bias=args.alignment_bias,
        alignment_min_lag=args.alignment_min_lag,
        references=run["references"] and not args.no_copy,
        length=args.length,
    )
    seeds = args.seeds if args.seeds else SEEDS[args.panel]
    if len(set(seeds)) != len(seeds):
        parser.error("Use a distinct seed per generated song")
    execution = {}
    if args.batch > 1 or args.backbone_device != "cpu":
        execution = {"batch": args.batch, "backbone_device": args.backbone_device}
        if args.backbone_device == "cuda":
            execution.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    register(
        args.out,
        {
            "weights_sha256": digest,
            "step": step,
            "seeds": seeds,
            "architecture": "score",
            "policy": asdict(policy),
            "max_steps": limit,
            "capture": args.capture,
            "trace": not args.no_trace,
            "torch": str(torch.__version__),
            "threads": args.threads,
            "sampler": {name: sha(Path(name)) for name in SAMPLER},
            **execution,
        },
    )
    if execution:
        return batches(model, codec, seeds, policy, limit, args)
    for seed in seeds:
        path = args.out / f"sample-{seed}"
        if path.with_suffix(".json").exists():
            verify_sample(path, seed)
            continue
        sample(
            model,
            codec,
            path,
            seed,
            policy,
            limit,
            trace=not args.no_trace,
            capture=args.capture,
        )


if __name__ == "__main__":
    main()
