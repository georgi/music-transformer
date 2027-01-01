"""Controls for the 48-bar structure reward audit."""

import numpy as np
import pytest

from experiments.classical_build import codec, pack
from experiments.classical_reward_audit import measure, variants
from experiments.classical_reward_likelihood import compare, ending
from src import score_codec as sc


def example(rests=()):
    notes = [
        (96 * bar + j * 12, 1, pitch + bar, 3, 6, bar, j * 12)
        for bar in range(48)
        if bar not in rests
        for j, pitch in enumerate((40, 44, 42, 49, 47, 45, 46, 48))
    ]
    return pack([(4, 4)] * 48, np.asarray(notes, dtype=int).reshape(-1, 7))


def test_variants_keep_complete_blocks_including_rests():
    c = codec()
    score = example(rests=(7, 8, 24, 47))
    bars = np.split(score, np.flatnonzero(score[:, 0] == c.bar)[1:])
    controls = dict(variants(score, c))
    np.testing.assert_array_equal(controls["original"], score)
    np.testing.assert_array_equal(controls["loop8"], np.concatenate(bars[:8] * 6))
    np.testing.assert_array_equal(controls["loop16"], np.concatenate(bars[:16] * 3))
    bars[8:16], bars[24:32] = bars[24:32], bars[8:16]
    np.testing.assert_array_equal(controls["swap"], np.concatenate(bars))
    with pytest.raises(ValueError, match="48 complete bars"):
        list(variants(np.concatenate(bars[:-1]), c))


def test_long_replay_can_evade_short_loop_detector():
    c = codec()
    controls = dict(variants(example(), c))
    result = measure(controls["loop16"], c)
    assert result["any_return"] == 1
    assert result["longest_replay"] == 16
    assert result["loop_bars"] == 0
    assert measure(example(rests=range(48)), c)["gain"] is None


def test_ending_compares_new_notes_after_four_unchanged_bars():
    c = codec()
    score = example()
    bars = np.split(score, np.flatnonzero(score[:, 0] == c.bar)[1:])
    bars[39] = bars[8]  # Exact reference to a bar that will move.
    controls = dict(variants(np.concatenate(bars), c))
    a, b = [next(c.windows(controls[k])) for k in ("original", "swap")]
    assert ending(a).sum() == 11 * 8
    assert a[ending(a), sc.MEASURE].min() == 37
    assert not np.array_equal(a[a[:, sc.MEASURE] == 40], b[b[:, sc.MEASURE] == 40])
    np.testing.assert_array_equal(a[ending(a), : sc.LEFT], b[ending(b), : sc.LEFT])


def test_likelihood_uses_per_note_cost_and_excludes_empty_endings():
    row = {
        "work": "a",
        "original": {"bits": 10, "notes": 5, "ending_notes": 0},
        "loop16": {"bits": 15, "notes": 15},
        "swap": {"bits": 11, "notes": 5, "ending_notes": 0},
    }
    assert compare([row], "loop16")["control_lower"] == 1
    assert compare([row], "swap")["original_lower"] == 1
    assert compare([row], "swap", "ending_")["movements"] == 0
