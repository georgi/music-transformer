"""Small original score to audition the same transformations used by the loader.

No weights or Lakh songs are used in this demonstration. Internal time is
sixteenths. The first and ninth bars start with the same guitar hook.
"""

from pathlib import Path

import numpy as np

from src import compound_codec
from src.music_corpus import tokenizer
from src.score_augment import MODES, Augment
from src.score_codec import ScoreCodec
from src.score_train import Windows


def performance(codec):
    guitar, sax, keys, bass, drums = 25, 66, 4, 33, -1
    chords = [
        (40, [55, 59, 62, 66]),
        (36, [52, 55, 59, 62]),
        (33, [55, 59, 60, 64]),
        (35, [54, 57, 63, 66]),
        (43, [54, 57, 59, 62]),
        (42, [50, 57, 60, 64]),
        (36, [52, 55, 59, 62]),
        (35, [51, 57, 60, 66]),
        (40, [55, 59, 62, 66]),
        (36, [52, 55, 59, 62]),
        (33, [55, 59, 60, 64]),
        (40, [54, 55, 59, 64]),
    ]
    hook = [
        [(0, 71, 3), (3, 74, 1), (6, 76, 3), (9, 74, 2), (12, 71, 1), (14, 67, 2)],
        [(0, 64, 4), (5, 67, 2), (8, 71, 2), (10, 69, 1), (12, 67, 2), (15, 64, 1)],
    ]
    tune = [
        *hook,
        [(0, 60, 2), (3, 64, 2), (6, 67, 4), (11, 69, 2), (14, 71, 2)],
        [(0, 69, 3), (4, 66, 2), (7, 63, 6)],
        [(2, 59, 4), (7, 62, 2), (10, 66, 5)],
        [(0, 64, 5), (7, 62, 2), (10, 60, 2), (12, 57, 3)],
        [(0, 55, 6), (7, 59, 3), (12, 62, 3)],
        [(0, 63, 5), (6, 66, 2), (8, 69, 3), (11, 66, 2)],
        *hook,
        [(0, 60, 4), (5, 64, 2), (7, 69, 2), (10, 71, 2), (12, 72, 2), (14, 71, 2)],
        [(0, 67, 3), (3, 66, 2), (6, 64, 10)],
    ]
    rows = []
    for bar, ((root, voicing), melody) in enumerate(zip(chords, tune, strict=True)):
        rows.extend(
            [
                [codec.bar, 0, 0, 0, 0, 0],
                [codec.vocab["TimeSig_4/4"], 0, 0, 0, 0, 0],
            ]
        )
        events = []

        def play(pg, tick, pitch, length, velocity, events=events):
            key = "PitchDrum" if pg == -1 else "Pitch"
            events.append(
                [
                    codec.note,
                    codec.positions[tick + 1],
                    codec.programs[pg + 2],
                    codec.vocab[f"{key}_{pitch}"],
                    codec.velocities[velocity],
                    codec.durations[length],
                ]
            )

        last = bar == 11
        for t, note, n in melody:
            play(sax if 4 <= bar < 8 else guitar, t, note, n, 5 if t % 2 else 6)
        for t, length in [(0, 14)] if last else [(0, 5), (7, 3), (12, 2)]:
            for pitch in voicing:
                play(keys, t, pitch, length, 4 if t == 0 else 3)
        play(bass, 0, root, 15 if last else 5, 6)
        if not last:
            play(bass, 6, root + 7, 2, 4)
            play(bass, 9, root + 12, 3, 5)
            play(bass, 14, chords[bar + 1][0] - 1, 2, 4)
            play(drums, 4, 37, 1, 5)
            play(drums, 12, 37, 1, 6)
            play(drums, 9, 36, 1, 5)
            for t in range(0, 16, 2):
                play(
                    drums,
                    t,
                    46 if (t == 14 and bar % 4 == 3) else 42,
                    1,
                    4 if t % 4 else 3,
                )
        play(drums, 0, 36, 1, 6)
        if bar in (0, 8, 11):
            play(drums, 0, 49, 2, 4)
        rows.extend(sorted(events))
    return np.array(rows, dtype=np.int16)


def write_midi(tok, codec, raw, path):
    decoded = codec.decode(raw[:, :5])
    score = tok.decode(compound_codec.decode(decoded, tok.vocab).tolist())
    if score.note_num() != int((decoded[:, 0] == codec.note).sum()):
        raise ValueError("MIDI count changed")
    score.dump_midi(path)
    print(path, score.note_num(), flush=True)


def main():
    root = Path("data/research/listen")
    root.mkdir(exist_ok=True, parents=True)
    tok = tokenizer()
    codec = ScoreCodec(tok.vocab)
    ((raw, section),) = codec.sections(performance(codec))
    write_midi(tok, codec, raw, root / "example-original.mid")
    for mode in [*MODES, "mix"]:
        modes = MODES if mode == "mix" else (mode,)
        other, trace = Augment(codec, modes).variant(raw, section, 8192, 37)
        print(mode, trace, flush=True)
        if other is None:
            raise ValueError("Demo requires an applicable edit")
        label = "answer" if mode == "answers" else mode
        write_midi(tok, codec, other, root / f"example-{label}.mid")
    pitched = Windows([raw], transpose=3)[0, 3].numpy()
    write_midi(tok, codec, pitched, root / "example-key.mid")


if __name__ == "__main__":
    main()
