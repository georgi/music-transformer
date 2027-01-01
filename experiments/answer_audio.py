"""Play just the question and reply from a controlled edit of the original demo.

The only model-generated pitch is the final note of each sax reply. Choose
the earliest matched attack where changing one guitar pitch and restoring
one attention value both change the most probable sax note as predicted.
This is a selected illustration. Use answer_trace for estimates on real data.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.answer_demo import performance
from experiments.answer_probe import candidates
from experiments.colab import sha
from experiments.compare import read, write
from experiments.ensemble import predict
from experiments.note_path import MODES, trace
from experiments.score_panel import checkpoint
from src import compound_codec
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_augment import Augment

TAKES = ("original", "edit", "restore")


@torch.inference_mode()
def trial(model, raw, head, item, delta):
    q, s = item["query"], item["source"]
    x = torch.tensor(raw[: q + 1], dtype=torch.long)
    prefixes = x[:-1].repeat(2, 1, 1)
    prefixes[1, s, sc.B] += delta
    states, attn, _, err = trace(model, prefixes, head, s)
    which = torch.stack([states[0, 0], states[1, 0], states[1, MODES.index("value")]])
    probs = predict(model, which, x[q])
    start = int(x[s, sc.B])
    answer = (probs.argmax(-1) + 1).tolist()
    return {
        **item,
        "delta": delta,
        "source_pitch": start,
        "answer": answer,
        "p_old": probs[:, start - 1].tolist(),
        "p_new": probs[:, start + delta - 1].tolist(),
        "attention": attn.tolist(),
        "max_error": err,
        "follows": answer == [start, start + delta, start],
    }


def clips(raw, codec, t):
    """Keep the original timing and durations. Stop at the response note."""
    for i, answer in enumerate(t["answer"]):
        edited = raw.copy()
        if i:
            edited[t["source"], sc.B] += t["delta"]
        edited[t["query"], sc.B] = answer
        decoded = codec.decode(edited[:, :5])
        bar = (decoded[:, 0] == codec.bar).cumsum()
        notes = decoded[:, 0] == codec.note
        sections = []
        width = t["bar"] - 8
        for start, pg in ((1, t["source_program"]), (9, t["program"])):
            end = start + width - 1
            span = (bar >= start) & (bar <= end)
            keep = (decoded[:, 2] == codec.programs[pg + 2]) & (
                (bar != end) | (codec.position[decoded[:, 1]] <= t["onset"] + 1)
            )
            sections.append(decoded[span & (~notes | keep)])
        yield np.concatenate(sections)


def run(root, out):
    prior = read(root / "distant-note.json")
    head = prior["summary"]["selected"]
    weights = root / "best.pt"
    if prior["weights"] != sha(weights):
        raise ValueError("Head belongs to another checkpoint")
    model, codec, _, _ = checkpoint(weights)
    tok = tokenizer()
    if codec.vocab != tok.vocab:
        raise ValueError("Mismatched tokenizer")
    ((base, section),) = codec.sections(performance(codec))
    raw, _ = Augment(codec, ["answers"]).variant(base, section, 8192, 37)
    common = int(codec.meter[codec.vocab["TimeSig_4/4"]])
    grid = []
    for item in candidates(raw, common):
        if item["role"] != "other" or item["lag"] != 8 or not item["single_use"]:
            continue
        for delta in (-1, 1):
            t = trial(model, raw, head, item, delta)
            grid.append(t)
            print(t["bar"], t["onset"], delta, t["answer"], t["follows"], flush=True)
    first = next((t for t in grid if t["follows"]), None)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "head": head,
        "weights": prior["weights"],
        "trials": grid,
        "chosen": first,
    }
    if first:
        pitch_ids = {
            v: int(k[6:]) for k, v in tok.vocab.items() if k.startswith("Pitch_")
        }
        result["midi"] = [pitch_ids[codec.pitches[p]] for p in first["answer"]]
        for name, part in zip(TAKES, clips(raw, codec, first), strict=True):
            song = tok.decode(compound_codec.decode(part, tok.vocab).tolist())
            if song.note_num() != int((part[:, 0] == codec.note).sum()):
                raise ValueError("MIDI changed the note count")
            song.dump_midi(out / (name + ".mid"))
            # A separate listening edit sustains the last note of each line.
            # The model and the untouched MIDI above see the original lengths.
            for track in song.tracks:
                note = max(track.notes, key=lambda n: n.time)
                note.duration = max(note.duration, 3 * song.tpq // 4)
            song.dump_midi(out / (name + "-held.mid"))
    write(out / "trace.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.root / "answer-audio")
