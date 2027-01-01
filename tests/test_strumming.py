import numpy as np

from experiments.strumming import Chords, report


def test_peak_counts_attacks_without_mixing_players_or_octaves():
    tokens = [
        "Bar_None",
        "MASK_None",
        "Position_0",
        "Position_2",
        "Program_-1",
        "Program_10",
        "Program_11",
        "Velocity_127",
        "Velocity_63",
        *[f"Pitch_{p}" for p in (50, 55, 59, 62, 67, 71)],
    ]
    vocab = {s: i for i, s in enumerate(tokens)}
    events = []

    def chord(notes, position=0, player=10, velocity=127):
        for n in notes:
            events.append(
                [
                    vocab["MASK_None"],
                    vocab[f"Position_{position}"],
                    vocab[f"Program_{player}"],
                    vocab[f"Pitch_{n}"],
                    vocab[f"Velocity_{velocity}"],
                    0,
                ]
            )

    for bar in range(1, 10):
        events.append([vocab["Bar_None"], 0, 0, 0, 0, 0])
        chord([50, 55, 59, 62, 67], player=-1)
        if bar in (1, 8, 9):
            chord([67, 59, 62, 50, 55, 67], velocity=63 if bar == 8 else 127)
            chord([59, 55, 50, 62, 67], player=11)
        if bar in (1, 8):
            chord([50, 55, 59, 62, 67], position=2)
        if bar == 7:
            chord([50, 55, 71, 62, 67])
    raw = np.asarray(events)
    stats = report(Chords(vocab), [(83, raw)], records=True)
    assert stats["pieces"] == 1
    assert stats["peaks"]["83"]["any_5"] == {
        "count": 4,
        "program": 10,
        "pitches": (50, 55, 59, 62, 67),
        "first": 1,
        "last": 8,
    }
    assert stats["loud_5"]["maximum"] == 3
    assert stats["any_3"]["at_least"]["16"] == 0
    assert report(Chords(vocab), [(7, raw[:1])])["any_3"]["maximum"] == 0
