"""Verify that blind controls preserve their shared opening and the source pool."""

import numpy as np
import pytest

from experiments.classical_build import codec, pack
from experiments.classical_judge import choose, controls, durations, prepare


def test_listening_controls_preserve_opening_and_exchange_only_two_phrases():
    c = codec()
    notes = np.array([(48 * b, 1, 36 + b, 3, 6, b, 0) for b in range(48)])
    original = pack([(2, 4)] * 48, notes)
    parts = np.split(original, 6)
    takes = controls(original, c)
    for score in takes.values():
        np.testing.assert_array_equal(score[:48], original[:48])
        np.testing.assert_allclose(durations(score, c), [1.2] * 48)
    np.testing.assert_array_equal(takes["loop"], np.concatenate(parts[:2] * 3))
    np.testing.assert_array_equal(
        takes["swap"], np.concatenate([parts[i] for i in (0, 1, 4, 3, 2, 5)])
    )
    with pytest.raises(ValueError, match="48 bars"):
        controls(original[:-3], c)


def test_choose_uses_distinct_works_and_rejects_ineffective_edits(tmp_path):
    rows = []
    for seed, group in enumerate([0, 0, 1, 2, 3, 4]):
        meta = {
            "seed": seed,
            "group": group,
            "source": "StringQuartets" if not seed else "Lieder",
        }
        takes = {"written": 1, "swap": 2, "loop": 3, "qwen3": 4, "baseline": 5}
        rows.append((1.2, meta, takes))
    assert [r["seed"] for r in choose(rows)] == [0, 2, 3, 4, 5]
    for _, _, takes in rows:
        takes["swap"] = takes["written"]
    with pytest.raises(ValueError, match="Too few"):
        list(choose(rows))
    (tmp_path / "key.json").write_text("[]")
    with pytest.raises(FileExistsError):
        prepare(tmp_path)
