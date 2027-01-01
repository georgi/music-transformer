import numpy as np

from experiments.pulse import analyze, longest
from experiments.texture import Grid
from src.music_corpus import tokenizer


def test_periods_cannot_bridge_empty_bars_or_meter_changes():
    a = {0, 4}
    b = {2, 6}
    assert longest([a, b] * 4, [1] * 8) == {"bars": 8, "start": 1, "end": 8, "lag": 2}
    assert longest([a, b] * 4, [1] * 4 + [2] * 4) is None
    assert longest([a] * 6 + [set()] + [a] * 5, [1] * 12) is None
    assert longest([{1}] * 20, [1] * 20) is None
    assert longest([a, a, b, b] * 2, [1] * 8) is None
    assert longest([a, a, b, b] * 3, [1] * 12)["lag"] == 4


def test_repeated_timing_can_be_a_different_attack_sequence():
    v = tokenizer().vocab
    grid = Grid(v)
    rows = []
    for i in range(8):
        rows += [[v[x]] + [0] * 5 for x in ("Bar_None", "TimeSig_4/4")]
        for t in (0, 4):
            for pg, pitch in [(-1, "PitchDrum_36"), (0, f"Pitch_{60 + i}")]:
                rows.append(
                    [
                        v["MASK_None"],
                        v[f"Position_{t}"],
                        v[f"Program_{pg}"],
                        v[pitch],
                        v["Velocity_63"],
                        v["Duration_0.2.4"],
                    ]
                )
    x = np.asarray(rows)
    out, cases = analyze(x, grid)
    assert out["drum_span"] == out["rhythm_span"] == 8
    assert cases["drum"]["code"] == 36
    assert out["attack_span"] == 0
    assert analyze(x, grid, complete=False)[0]["drum_span"] == 0
    assert analyze(x[:0], grid)[0]["rhythm_span"] is None
