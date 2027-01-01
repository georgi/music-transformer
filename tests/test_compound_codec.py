import json

import numpy as np
import pytest

from src.compound_codec import VERSION, build_cache, decode, encode, model_rows
from src.music_corpus import tokenizer


@pytest.fixture
def vocab():
    return tokenizer().vocab


def numbers(vocab, events):
    return [vocab[token] for token in events.split()]


def test_empty_bar_chord_drums_and_boundaries(vocab):
    song = numbers(
        vocab,
        "BOS_None Bar_None TimeSig_4/4 Bar_None TimeSig_3/4 "
        "Position_0 Program_1 Pitch_54 Velocity_95 Duration_1.0.4 "
        "Program_-1 PitchDrum_42 Velocity_95 Duration_0.1.4 "
        "Position_3 Program_0 Pitch_64 Velocity_95 Duration_1.0.4 "
        "Bar_None TimeSig_3/4 EOS_None",
    )
    rows = encode(song, vocab)
    pad = vocab["PAD_None"]
    assert rows.dtype == np.int16
    assert rows.shape == (11, 6)
    assert rows[5].tolist() == [vocab["MASK_None"], *song[5:10]]
    assert rows[6].tolist() == [vocab["MASK_None"], song[5], *song[10:14]]
    assert (rows[:5, 1:] == pad).all()
    np.testing.assert_array_equal(decode(rows, vocab), song)
    rows[0, 0] = len(vocab)
    rows[-1, 0] = pad
    np.testing.assert_array_equal(decode(rows, vocab), song[1:-1])


def test_redundant_position_is_preserved_but_omitted_from_training(vocab):
    bar = numbers(vocab, "Bar_None TimeSig_4/4")
    note = numbers(vocab, "Position_0 Program_1 Pitch_54 Velocity_95 Duration_1.0.4")
    song = bar + note + note + bar + note
    rows = encode(song, vocab)
    np.testing.assert_array_equal(decode(rows, vocab), song)
    mask = model_rows(rows, vocab)
    assert np.flatnonzero(~mask).tolist() == [3]
    np.testing.assert_array_equal(decode(rows[mask], vocab), song[:7] + song[8:])


def test_invalid_events(vocab):
    note = numbers(vocab, "Position_0 Program_1 Pitch_54 Velocity_95 Duration_1.0.4")
    for bad in [note[:-1], note[1:], note[:1], [-1], [65536], note + note[2:]]:
        with pytest.raises(ValueError):
            encode(bad, vocab)
    rows = encode(note, vocab)
    rows[0, 2] = vocab["PAD_None"]
    with pytest.raises(ValueError):
        decode(rows, vocab)


def test_cache_splits_integrity_and_source_change(vocab, tmp_path):
    source, dest = tmp_path / "source.npz", tmp_path / "cache.npz"
    bar = numbers(vocab, "Bar_None TimeSig_4/4")
    song = bar + numbers(
        vocab, "Position_0 Program_1 Pitch_54 Velocity_95 Duration_1.0.4"
    )
    splits = ("train", "validation", "test")
    data = {"vocab": json.dumps(vocab), "source": "initial"}
    for split in splits:
        data[split] = song + bar
        data[split + "_lengths"] = [len(song), len(bar)]
    np.savez(source, **data)
    assert build_cache(source, dest) == dest
    with np.load(dest, allow_pickle=False) as packed:
        assert packed["version"] == VERSION
        for split in splits:
            assert packed[split + "_lengths"].tolist() == [3, 2]
            np.testing.assert_array_equal(decode(packed[split], vocab), song + bar)
    stamp = dest.stat().st_mtime_ns
    build_cache(source, dest)
    assert dest.stat().st_mtime_ns == stamp
    data["source"] = "changed"
    np.savez(source, **data)
    build_cache(source, dest)
    with np.load(dest, allow_pickle=False) as packed:
        assert str(packed["source"]) == "changed"
    with pytest.raises(ValueError):
        build_cache(source, source)
    data["train_lengths"] = [1]
    np.savez(source, **data)
    with pytest.raises(ValueError):
        build_cache(source, dest)
