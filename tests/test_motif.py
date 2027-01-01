import numpy as np
import pytest

from experiments.line_overlap import encode, find_matches, score, signature, training
from experiments.motif import Timeline, recurrence


def line(bar, base, n=12, step=4):
    return [
        (bar * 32 + i * step, bar + (i * step) // 32, base + i % 7) for i in range(n)
    ]


def test_new_program_transposition_and_coverage_without_double_counting():
    parts = {1: line(0, 60), 2: line(8, 67)}
    for width in (8, 12):
        stats, example = recurrence(parts, width)
        assert stats["heard"] and stats["with_change"]
        # An eight-attack window fully within a bar does not qualify.
        assert (
            stats["coverage"]
            == stats["changed_only"]
            == (11 / 24 if width == 8 else 1 / 2)
        )
        assert example["programs"] == [1, 2]
        assert example["semitones"] == 7
        assert example["bars"] == [1, 9]


def test_simultaneous_doubling_and_vamps():
    parts = {1: line(0, 60) + line(8, 60), 2: line(0, 67) + line(8, 67)}
    stats, _ = recurrence(parts, 12)
    assert stats["coverage"] == 0.5 and not stats["with_change"]
    parts = {1: line(0, 60), 2: line(0, 67)}
    assert not recurrence(parts, 12)[0]["heard"]
    for bars in (range(0, 20, 2), range(0, 20, 4)):
        parts = {1: [item for b in bars for item in line(b, 60)]}
        assert not recurrence(parts, 12)[0]["heard"]
    parts = {
        1: [(u, z, 60 + i % 3) for i, (u, z, _) in enumerate(line(0, 60) + line(8, 60))]
    }
    assert not recurrence(parts, 12)[0]["heard"]


def test_grid_preserves_physical_time_and_skips_partial_last_bar():
    vocab = {
        word: i
        for i, word in enumerate(
            (
                "PAD_None",
                "Bar_None",
                "TimeSig_3/8",
                "TimeSig_4/4",
                "MASK_None",
                "Position_2",
                "Program_-1",
                "Program_0",
                "Pitch_60",
                "Pitch_64",
                "EOS_None",
            )
        )
    }
    grid = Timeline(vocab)
    note = [4, 5, 7, 8, 1, 1]
    rows = np.asarray(
        [
            [1, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0],
            note,
            [4, 5, 7, 9, 1, 1],
            [4, 5, 6, 9, 1, 1],
            [1, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0],
            note,
            [10, 0, 0, 0, 0, 0],
        ]
    )
    assert grid.lines(rows) == ({0: [(2, 0, 64), (16, 1, 60)]}, 2)
    assert grid.lines(rows[:-1]) == ({0: [(2, 0, 64)]}, 1)
    assert grid.lines(rows[:-1], from_cache=True) == grid.lines(rows)
    rows[1, 0] = 0
    with pytest.raises(ValueError, match="meter"):
        grid.lines(rows)


def test_training_stream_matches_song_boundaries(tmp_path):
    a = np.arange(60, dtype=np.int16).reshape(10, 6)
    cache = tmp_path / "cache.npz"
    np.savez_compressed(cache, train=a)
    songs = list(training(cache, np.array([7, 3])))
    np.testing.assert_array_equal(songs[0], a[:7])
    np.testing.assert_array_equal(songs[1], a[7:])
    with pytest.raises(ValueError, match="layout"):
        list(training(cache, np.array([5, 4])))


def test_training_match_can_move_in_time_pitch_and_program():
    class Direct:
        def lines(self, song, horizon, *, from_cache):
            assert from_cache
            return song, None

    original = line(2, 44, n=24)
    t = [(u + 3, b, v + 14) for u, b, v in original]
    key = encode(t)
    assert (
        key
        == encode(original)
        == signature(tuple((u - t[0][0], y - t[0][2]) for u, _, y in t))
    )
    one = {4: original, 8: original}
    two = {7: original}
    hits = find_matches([one, two], Direct(), {key})
    assert hits[key] == [2, 0, 4, 3, 64, 44]
    result = score({3: t}, 24, hits)
    assert result["coverage"] == 1.0 and result["matches"] == 1
    assert result["witness"]["transpose"] == 14
    assert result["witness"]["programs"] == [4, 3]
    t[9] = (t[9][0] + 1, t[9][1], t[9][2])
    assert score({3: t}, 24, hits)["matches"] == 0
    assert encode([(1, 0, 60), (19, 0, 60)])[0] == 0
    with pytest.raises(ValueError, match="ordered"):
        encode([(0, 0, 60), (0, 0, 61)])
