import numpy as np
import pytest

from experiments.articulation import analyze, runs
from experiments.texture import Grid
from src.music_corpus import tokenizer


def test_key_lifetime_and_runs():
    result = runs(
        [1] * 5 + [2] * 3,
        [44] * 4 + [45] + [44] * 3,
        [0, 1, 2, 3, 4, 4, 5, 6],
        [3, 1, 1, 1, 1, 1, 1, 1],
    )
    assert result["run4"] == 4 / 8
    assert result["max_run_pitch"] == 44
    assert result["neighbor"] == 5 / 8
    assert result["overlap"] == 2 / 8
    with pytest.raises(ValueError):
        runs([0, 0], [60, 60], [4, 4], [2, 2])


def test_run_across_complete_measures_and_percussion():
    v = tokenizer().vocab
    grid = Grid(v)
    stream = []
    for pos in [range(12, 16), range(4)]:
        stream.extend([[v[k]] + [0] * 5 for k in ("Bar_None", "TimeSig_4/4")])
        for i in pos:
            for program, pitch in [(1, "Pitch_61"), (-1, "PitchDrum_42")]:
                stream.append(
                    [
                        v[k]
                        for k in [
                            "MASK_None",
                            f"Position_{i}",
                            f"Program_{program}",
                            pitch,
                            "Velocity_63",
                            "Duration_0.1.4",
                        ]
                    ]
                )
    x = np.asarray(stream, np.int16)
    whole = analyze(x, grid)
    assert whole["max_run"] == whole["drum_max_run"] == 8
    assert whole["run8"] == 1
    assert whole["overlap"] == 0
    assert analyze(x, grid, complete=False)["run8"] == 0
    assert analyze(x[:0], grid)["overlap"] is None
