"""Score vocabulary for written classical music. A part slot is not a GM patch."""

from functools import lru_cache

import numpy as np

SOURCE = "openscore-classical-v1"
MARKER = "Classical_v1"
TPQ = 24
METERS = (
    (4, 4),
    (3, 4),
    (2, 4),
    (6, 8),
    (2, 2),
    (3, 8),
    (9, 8),
    (12, 8),
    (6, 4),
    (3, 2),
    (4, 2),
    (5, 4),
    (9, 4),
    (4, 8),
    (2, 8),
    (7, 8),
    (6, 16),
    (8, 8),
    (5, 8),
    (1, 4),
    (9, 16),
    (15, 8),
    (7, 4),
    (4, 16),
    (1, 2),
    (12, 16),
    (8, 16),
    (18, 16),
    (1, 8),
)
LENGTHS = tuple(n * 4 * TPQ // d for n, d in METERS)
POSITIONS = max(LENGTHS)
# Preserve short values exactly, then retain common dotted and triplet lengths.
DURATIONS = (
    *range(1, 25),
    26,
    27,
    28,
    30,
    32,
    33,
    36,
    39,
    40,
    42,
    45,
    48,
    54,
    56,
    60,
    64,
    66,
    72,
    84,
    96,
    108,
    120,
    144,
    192,
)
VELOCITIES = (24, 36, 48, 60, 72, 84, 96, 112)
# Allocate independent stable identifiers to multiple players of an instrument.
# An ensemble never renumbers a part based on which players enter a window.
INSTRUMENTS = (
    (0, 2, "Piano"),
    (6, 2, "Harpsichord"),
    (8, 1, "Celesta"),
    (24, 1, "Guitar"),
    (53, 8, "Voice"),
    (52, 8, "Choir"),
    (72, 2, "Piccolo"),
    (73, 4, "Flute"),
    (74, 2, "Recorder"),
    (68, 4, "Oboe"),
    (69, 2, "English horn"),
    (71, 4, "Clarinet"),
    (70, 4, "Bassoon"),
    (67, 1, "Bass sarrusophone"),
    (60, 5, "Horn"),
    (56, 4, "Trumpet"),
    (57, 4, "Trombone"),
    (58, 2, "Tuba"),
    (47, 2, "Timpani"),
    (46, 2, "Harp"),
    (40, 6, "Violin"),
    (41, 4, "Viola"),
    (42, 4, "Cello"),
    (43, 3, "Double bass"),
    (48, 6, "Strings"),
)
SLOTS = tuple(
    (gm, f"{name} {i + 1}") for gm, count, name in INSTRUMENTS for i in range(count)
)


@lru_cache(maxsize=1)
def vocabulary():
    """Token layout understood by the compound packer, with a separate version."""
    names = [
        "PAD_None",
        "BOS_None",
        "EOS_None",
        "MASK_None",
        "Bar_None",
        MARKER,
        *(f"TimeSig_{n}/{d}" for n, d in METERS),
        *(f"Position_{i}" for i in range(POSITIONS)),
        *(f"Program_{i}" for i in range(128)),
        "Program_-1",
        *(f"Pitch_{i}" for i in range(21, 110)),
        *(f"PitchDrum_{i}" for i in range(27, 89)),
        *(f"Velocity_{i}" for i in VELOCITIES),
        *(f"Duration_{i}" for i in DURATIONS),
    ]
    return {s: i for i, s in enumerate(names)}


def midi(rows, codec, bpm=100):
    """Render expanded compound rows. Keep independent players in separate tracks."""
    from symusic import Note, Score, Tempo, TimeSignature, Track

    if codec.vocab != vocabulary():
        raise ValueError("Expected a classical score")
    score = Score(480)
    score.tempos.append(Tempo(0, bpm))
    scale = score.tpq // TPQ
    start = length = previous = 0
    tracks = {}
    for event, pos, pg, pitch, vel, duration in np.asarray(rows):
        meter = int(codec.meter[event])
        if meter:
            start += length
            length = codec.limits[meter]
            if meter != previous:
                score.time_signatures.append(
                    TimeSignature(start * scale, *METERS[meter - 1])
                )
                previous = meter
        elif event == codec.note:
            slot = int(codec.program[pg]) - 2
            at = int(codec.position[pos]) - 1
            if not (0 <= slot < len(SLOTS) and 0 <= at < length):
                raise ValueError("Invalid classical player or position")
            if slot not in tracks:
                patch, name = SLOTS[slot]
                tracks[slot] = Track(name=name, program=patch)
            tracks[slot].notes.append(
                Note(
                    (start + at) * scale,
                    DURATIONS[codec.duration[duration] - 1] * scale,
                    int(codec.pitch[pitch]) + 20,
                    VELOCITIES[codec.velocity[vel] - 1],
                )
            )
    for slot in sorted(tracks):
        score.tracks.append(tracks[slot])
    return score
