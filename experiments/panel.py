"""Reproducible, unprompted generation panels. Always retain the sampled row order."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.capture import checkpoint
from experiments.colab import sha
from src.compound_codec import decode
from src.music_corpus import tokenizer

# The four earlier public examples are deliberately excluded from comparisons.
SEEDS = {
    "listening": [7, 19, 42, 123],
    "development": list(range(71001, 71033)),
    "confirmation": list(range(92001, 92065)),
}


def save_sample(path, rows, tok, seed, *, info=None, midi=True):
    rows = np.asarray(rows, dtype=np.int16)
    eos = bool(rows[-1, 0] == tok.vocab["EOS_None"])
    notes = rows[rows[:, 0] == tok.vocab["MASK_None"]]
    report = {
        "seed": seed,
        "events": len(rows),
        "bars": int((rows[:, 0] == tok.vocab["Bar_None"]).sum()),
        "notes": len(notes),
        "eos": eos,
        "programs": len(np.unique(notes[:, 2])),
        "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        **(info or {}),
    }
    np.savez_compressed(path.with_suffix(".npz"), rows=rows)
    if not len(notes):
        report["error"] = "No notes"
    elif midi:
        ids = decode(rows[1 : len(rows) - int(eos)], tok.vocab)
        score = tok.decode(ids.tolist())
        if not score.note_num():
            report["error"] = "No decoded MIDI notes"
        else:
            report["midi_notes"] = score.note_num()
            score.dump_midi(path.with_suffix(".mid"))
            report["midi_sha256"] = sha(path.with_suffix(".mid"))
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(path.with_suffix(".json"))
    print(
        seed,
        len(rows),
        report["bars"],
        len(notes),
        report["programs"],
        eos,
        report.get("error", ""),
        flush=True,
    )
    return report


def register(root, manifest):
    config = root / "panel.json"
    root.mkdir(exist_ok=True, parents=True)
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise ValueError(f"Different panel already recorded at {root}")
    config.write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=SEEDS, default="development")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--raw", action="store_true", help="Disable the duplicate guard"
    )
    parser.add_argument("--no-midi", action="store_true")
    parser.add_argument("--limit", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Enforce program and pitch order within an onset",
    )
    args = parser.parse_args()
    if args.raw and args.ordered:
        parser.error("Choose either raw or ordered decoding")
    torch.set_num_threads(args.threads)
    seeds = args.seeds if args.seeds else SEEDS[args.panel]
    model, vocab = checkpoint(args.weights)
    tok = tokenizer()
    if tok.vocab != vocab:
        raise ValueError("Incompatible tokenizer")
    policy = {
        "max_steps": args.limit,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_simultaneous": None if args.raw else 32,
    }
    if args.ordered:
        policy["ordered"] = True
    register(
        args.out,
        {
            "weights_sha256": sha(args.weights),
            "seeds": seeds,
            "policy": policy,
            "midi": not args.no_midi,
            "torch": str(torch.__version__),
            "threads": args.threads,
            "sampler": sha(Path("src/compound_model.py")),
        },
    )
    start = time.monotonic()
    for seed in seeds:
        path = args.out / f"sample-{seed}"
        if path.with_suffix(".json").is_file() and path.with_suffix(".npz").is_file():
            continue
        rows = model.generate(seed=seed, **policy)
        save_sample(path, rows, tok, seed, midi=not args.no_midi)
    print("Elapsed seconds", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
