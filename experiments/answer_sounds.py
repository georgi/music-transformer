"""Play the 16 last-query restorations on the fixed guitar and sax demo.

The guitar in every intervention actually plays B flat. A separate clean
reference plays B. Only the last pitch of the sax reply is chosen by the
network, using the most probable pitch under each combination.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments.answer_audio import clips
from experiments.answer_demo import performance
from experiments.answer_paths import CHANNELS, trace
from experiments.answer_probe import candidates
from experiments.colab import sha
from experiments.compare import read, write
from experiments.ensemble import predict
from experiments.score_panel import checkpoint
from src import compound_codec
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_augment import Augment


@torch.inference_mode()
def choose(model, raw, head, item):
    s, t = item["source"], item["query"]
    x = torch.tensor(raw[: t + 1], dtype=torch.long, device=model.a_start.device)
    if not (
        item["role"] == "other"
        and item["single_use"]
        and item["source_program"] == 25
        and item["program"] == 66
        and item["lag"] == 8
        and item["bar"] == 9
        and item["onset"] == 12
        and int(x[s, sc.B]) > 1
    ):
        raise ValueError("Use the original guitar to sax demo")
    prefixes = x[:-1].repeat(2, 1, 1)
    prefixes[1, s, sc.B] -= 1
    hidden, error = trace(model, prefixes, head, s)
    probs = predict(model, hidden, x[t])
    start = int(x[s, sc.B]) - 1
    return {
        "p_old": probs[:, start].tolist(),
        "p_new": probs[:, start - 1].tolist(),
        "answer": (probs.argmax(-1) + 1).tolist(),
        "source_pitch": start + 1,
        "max_error": error,
    }


def save(raw, codec, tok, item, response, out):
    """Write one reference plus one file per distinct sax answer."""
    pitches = {v: int(k[6:]) for k, v in tok.vocab.items() if k.startswith("Pitch_")}
    source = response["source_pitch"]
    if [pitches[codec.pitches[p]] for p in (source, source - 1)] != [71, 70]:
        raise ValueError("The fixed demo should move B4 to B flat 4")
    answer = response["answer"]
    notes = sorted(set(answer))
    data = {**item, "delta": -1, "answer": [answer[15], *notes]}
    names = {p: str(pitches[codec.pitches[p]]) for p in notes}
    files = []
    for label, rows in zip(
        ["reference", *names.values()], clips(raw, codec, data), strict=True
    ):
        song = tok.decode(compound_codec.decode(rows, tok.vocab).tolist())
        if (
            song.note_num() != int((rows[:, 0] == codec.note).sum())
            or len(song.tracks) != 2
        ):
            raise ValueError("Unexpected note count or instrumentation")
        for track in song.tracks:
            note = max(track.notes, key=lambda n: n.time)
            note.duration = max(note.duration, 3 * song.tpq // 4)
        path = out / (label + ".mid")
        song.dump_midi(path)
        files.append(path)
    return files, [int(names[p]) for p in answer]


def run(root, renderer):
    entry = root / "answer-paths.json"
    prior = read(entry)
    weights = root / "best.pt"
    if prior["weights"] != sha(weights) or prior["channels"] != list(CHANNELS):
        raise ValueError("Use the same model and switches as the validation replay")
    model, codec, _, _ = checkpoint(weights)
    tok = tokenizer()
    if codec.vocab != tok.vocab:
        raise ValueError("Different tokenizer")
    ((base, section),) = codec.sections(performance(codec))
    raw, _ = Augment(codec, ["answers"]).variant(base, section, 8192, 37)
    meter = int(codec.meter[codec.vocab["TimeSig_4/4"]])
    (item,) = [
        t for t in candidates(raw, meter) if t["source"] == 40 and t["query"] == 243
    ]
    response = choose(model, raw, prior["head"], item)
    if response["max_error"] > 2e-4:
        raise ValueError("Inaccurate last query")
    if root.name == "score":
        initial = read(root / "answer-audio/trace.json")
        if initial["weights"] != prior["weights"]:
            raise ValueError("Different demonstration weights")
        np.testing.assert_allclose(
            [response["p_old"][i] for i in [15, 0, 1]],
            initial["chosen"]["p_old"],
            atol=2e-4,
            rtol=2e-4,
        )
    out = root / "answer-sounds"
    out.mkdir(parents=True, exist_ok=True)
    files, midi = save(raw, codec, tok, item, response, out)
    subprocess.run(
        [
            renderer,
            "experiments/render.py",
            *files,
            "--seconds",
            "3.98",
            "--shared-gain",
        ],
        check=True,
    )
    audio = {f.stem: sha(f.with_suffix(".mp3")) for f in files}
    result = {
        "version": 1,
        "paths": sha(entry),
        "head": prior["head"],
        "weights": prior["weights"],
        "item": item,
        **response,
        "midi": midi,
        "audio": audio,
        "held": True,
    }
    write(out / "trace.json", result)
    print(prior["head"], midi, [round(p, 3) for p in response["p_old"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--renderer", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.renderer)
