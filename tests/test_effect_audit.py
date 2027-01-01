"""Rests and percussion alone cannot qualify as an opening sound effect."""

import numpy as np

from experiments.effect_audit import describe


def test_effects_require_actual_attacks_and_a_full_horizon():
    bar = np.array([3, 5, 9])
    blank = np.zeros(3, dtype=int)
    packed = bar, blank, np.array([120, 127, 119]), blank, np.array([2, 1, 4])
    assert describe(packed, 16) == {
        "effects": 3,
        "non_drum": 7,
        "only_effects_8": True,
        "only_effects_16": False,
        "first_other_bar": 9,
    }
    assert not describe(tuple(v[:2] for v in packed), 7)["only_effects_8"]
    empty = describe(tuple(v[:0] for v in packed), 32)
    assert not empty["only_effects_8"] and empty["first_other_bar"] is None
