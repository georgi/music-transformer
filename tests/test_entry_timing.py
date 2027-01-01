import numpy as np
import pytest

from experiments.entry_timing import crossfit, estimate, ranking, shift, table


def test_rankings_ignore_song_offsets_ties_and_too_distant_controls():
    t = np.array([9, 10, 13, 17, 33])
    p = np.array([0.6, 0.1, 0.6, 0.8, 0.05])
    y = np.array([False, True, True, False, True])
    s = ranking(t, p, y)
    assert s["pairs"] == 6 and s["local_pairs"] == 1
    assert s["auc"] == pytest.approx(0.5 / 6)
    assert s["matched"] == 0.5
    assert ranking(t, p, ~np.ones_like(y))["auc"] is None
    assert ranking(t, shift(p, 0.85), y) == s


def test_fit_matches_mean_across_songs_and_uses_no_held_labels():
    rows = {
        str(i): (np.arange(9, 9 + n), np.repeat(0.25, n), np.arange(n) < hits)
        for i, (n, hits) in enumerate(((8, 2), (4, 2), (2, 1), (10, 9)))
    }
    assert shift(np.array([0.25]), estimate(list(rows.values())))[0] == pytest.approx(
        (0.25 + 0.5 + 0.5 + 0.9) / 4
    )
    folds = {name: int(name) % 2 for name in rows}
    initial, offsets = crossfit(rows, folds)
    assert initial["1"]["adjusted"] == pytest.approx(0.375)
    assert initial["2"]["adjusted"] == pytest.approx(0.7)
    rows["2"][2][:] = False
    changed, second = crossfit(rows, folds)
    assert offsets[0] == second[0] and offsets[1] != second[1]
    assert initial["2"]["adjusted"] == changed["2"]["adjusted"]
    assert np.array_equal(shift(np.array([0.0, 1.0]), 3.0), [0, 1])
    with pytest.raises(ValueError):
        estimate([(np.array([9]), np.array([0.0]), np.array([True]))])


def test_ordinary_entrances_only():
    songs = {
        "skip": {"ordinary": False},
        "ok": {
            "ordinary": True,
            "bars": [9, 10],
            "probabilities": [0.2, 0.7],
            "labels": [False, True],
            "after_gap": [True, False],
        },
    }
    assert set(table(songs, "gap")) == {"ok"}
    assert table(songs, "active")["ok"][0].tolist() == [10]
    songs["ok"]["bars"] = [9, 9]
    with pytest.raises(ValueError):
        table(songs, "gap")


def test_matched_controls_share_bar_and_eligibility_and_have_song_weights():
    from experiments.entry_pairs import estimate, pairs

    # Song 0 has two positives. Song 1 has one. Last column is the score.
    x = np.array(
        [
            [0, 12, 1, 0.5, 0, 0.7],
            [0, 15, 1, 0.5, 0, 0.1],
            [1, 12, 0, 0.5, 0, 0.9],
            [1, 14, 1, 0.3, 0, 0.4],
            [2, 12, 0, 0.5, 0, 0.3],
            [2, 14, 0, 0.31, 0, 0.4],
            [3, 15, 0, 0.53, 0, 0.5],
            [4, 12, 0, 0.9, 0, 0.9],
            [5, 13, 0, 0.51, 0, 0.9],
        ]
    )
    selected = pairs(x, 0.05)
    assert [(i, c.tolist()) for i, c in selected] == [(0, [2, 4]), (1, [6]), (3, [5])]
    counts = np.array(
        [[1] * 6, [1, 1, 3, 1, 0, 0], [1, 1, 0, 1, 0, 0], [0, 0, 1, 1, 1, 1]]
    )
    result = estimate(x, selected, counts)
    # Dropping song 2 removes all controls at bar 14 and that case drops out.
    # Dropping all cases removes the entire replicate.
    np.testing.assert_allclose(result[:, -1], [0.375, 0.4375, 0.0])
    np.testing.assert_allclose(result[:, 1], [0.5, 0.5, 0.5])
