import numpy as np

from experiments.motif import Timeline
from experiments.return_line import counts, describe, match


def phrasing(change=True, complete=True, different_meter=False):
    vocab = {
        x: i
        for i, x in enumerate(
            [
                "PAD_None",
                "Bar_None",
                "TimeSig_4/4",
                "MASK_None",
                "Program_-1",
                "Program_0",
                "Program_1",
                "EOS_None",
                "TimeSig_6/8",
                *[f"Position_{t}" for t in (0, 4, 8)],
                *[f"Pitch_{p}" for p in (50, 60, 62, 64, 65, 67, 69, 71, 72)],
            ]
        )
    }
    bars = []
    for i in range(12):
        bars.append([1, 0, 0, 0])
        bars.append([8 if different_meter and i == 11 else 2, 0, 0, 0])
        middle = 4 <= i < 8
        for j in range(3):
            pitch = [60, 62, 64, 65][i % 4]
            if change and i == 11 and j == 2:
                pitch = 69
            bars.append(
                [
                    3,
                    9 + j,
                    6 if middle else 5,
                    vocab[f"Pitch_{72 if middle else pitch}"],
                ]
            )
            if i == 9:
                # The extra lower octave should leave the top line unchanged.
                bars.append([3, 9 + j, 5, vocab["Pitch_50"]])
    if complete:
        bars.append([7, 0, 0, 0])
    return Timeline(vocab), np.asarray(bars)


def test_edited_phrase_with_contrast_and_same_tick():
    result = describe(*phrasing())
    assert result["complete"] and result["bars"] == 12
    witness = result["changed"]
    assert witness["substitutions"] == [[4, 16, 65, 69]]
    assert witness["bars"] == [1, 5, 9]
    assert witness["common"] == 11 and witness["gap"] == 0
    assert witness["ticks"] == [[0, 128], [128, 256], [256, 384]]
    assert counts({"x": result}, 12)["changed_complete"] == 1
    # Keep short pieces in the denominator, as for the original form metric.
    assert counts({"x": result}, 32) == {
        "n": 1,
        "eligible": 0,
        "first": 0,
        "changed": 0,
        "changed_complete": 0,
    }


def test_partial_reprise_different_meter_and_unchanged_upper_line():
    assert describe(*phrasing(complete=False))["first"] is None
    assert describe(*phrasing(complete=False), from_cache=True) == describe(*phrasing())
    assert describe(*phrasing(different_meter=True))["first"] is None
    same = describe(*phrasing(False))
    assert same["changed"] is None
    assert same["first"]["identical"] and same["first"]["common"] == 12


def test_accompaniment_does_not_count_if_it_keeps_playing():
    a = {(b, t): 60 + b for b in range(4) for t in (0, 8, 16)}
    moved = {((b + 1) % 4, t): p for (b, t), p in a.items()}
    assert match(a, moved, a) is None
    assert match(a, a, a) is None
    plain = {k: 60 for k in a}
    assert match(plain, {}, plain) is None
    more = a | {(1, 4): 72}
    assert match(a, {}, more)["substitutions"] == []
