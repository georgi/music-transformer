import numpy as np
import pytest

from experiments.ensemble_lines import evaluate, quarters, transfers
from experiments.motif import Timeline
from src.music_corpus import tokenizer


def hook(start, offset=0):
    return [
        (start * 32 + 8 * i, start + i // 4, pitch + offset)
        for i, pitch in enumerate([60, 62, 64, 65, 67, 65, 62, 60])
    ]


def test_handoff_requires_a_new_player_and_an_exact_line():
    a, b = hook(0), hook(8)
    stats, case = transfers({1: a, 2: b, 3: b}, 8)
    assert case["from"] == [1] and case["to"] == [2, 3]
    assert case["bars"] == [1, 9] and case["ticks"] == [0, 256]
    assert stats["moved"] == 16 and stats["coverage"] == pytest.approx(2 / 3)
    for parts in (
        {1: a, 2: a + b},
        {1: a + b, 2: b},
        {1: a, 2: hook(8, 1)},
        {1: a, 2: hook(7)},
        {1: a + hook(6), 2: b},
    ):
        assert transfers(parts, 8)[1] is None


def test_return_to_first_instrument_counts_once_across_overlapping_windows():
    long = hook(0) + hook(2)
    replies = hook(12) + hook(14)
    final = hook(24) + hook(26)
    stats, case = transfers({1: long + final, 2: replies}, 8)
    assert case["bars"] == [3, 13]
    assert stats["moved"] == 15
    assert stats["returned"] == 30


def test_exclude_chords_in_either_player_but_keep_them_in_the_history():
    parts = {1: hook(0), 2: hook(8), 3: hook(8)}
    assert transfers(parts, 8, exclude={(1, 16)})[1] is None
    _, first = transfers(parts, 8, exclude={(2, 256)})
    assert first["to"] == [3]
    parts = {1: hook(0), 2: hook(8), 3: hook(12)}
    # The closest occurrence four bars back disqualifies the last reply.
    assert transfers(parts, 8, exclude={(2, 256)})[1] is None


def test_detect_quarters_only_when_the_ensemble_leaves_little_contrast():
    four = np.ones(16, bool)
    starts = np.arange(16) * 32
    melody = [item for k in range(0, 16, 2) for item in hook(k)]
    off = [(t + 4, bar, p) for t, bar, p in melody]
    result, case = quarters({1: melody, 2: off[:4]}, four, starts, 16)
    assert result and case == {"bars": [1, 16], "beats": 64, "on": 64, "attacks": 68}
    assert not quarters({1: melody, 2: off[:5]}, four, starts, 16)[0]
    assert quarters({1: melody[4:]}, four, starts, 16)[0]
    assert not quarters({1: melody[5:]}, four, starts, 16)[0]
    assert not quarters({}, four, starts, 16)[0]
    four[5] = False
    assert quarters({1: melody}, four, starts, 16)[0] is None


def test_rendered_ensemble_drops_cut_bar_and_ignores_chord_width_and_drums():
    v = tokenizer().vocab
    grid = Timeline(v)
    data = []
    for _ in range(16):
        data.extend([[v[k]] + [0] * 5 for k in ("Bar_None", "TimeSig_4/4")])
        for pos in range(0, 16, 4):
            for pitch in ("Pitch_60", "Pitch_64"):
                data.append(
                    [grid.note, v[f"Position_{pos}"], v["Program_0"], v[pitch], 0, 0]
                )
            data.append(
                [
                    grid.note,
                    v[f"Position_{pos + 2}"],
                    v["Program_-1"],
                    v["PitchDrum_36"],
                    0,
                    0,
                ]
            )
    rows = np.array(data)
    assert evaluate(grid, [(7, rows)])["songs"][7]["quarters_16"] is None
    analysis = evaluate(grid, [(7, rows)], from_cache=True)
    assert analysis["songs"][7]["attacks"] == 64
    assert analysis["songs"][7]["quarters_16"]
    assert analysis["first"][7]["quarters_16"]["on"] == 64
    assert not analysis["songs"][7]["return_8"]
