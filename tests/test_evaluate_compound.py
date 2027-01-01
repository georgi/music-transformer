import json
import sys

import numpy as np
import pytest
from symusic import Note, Score, Track

from evaluate_compound import describe, evaluate, main, summarize, validation
from src.music_corpus import tokenizer


def test_separate_parts_and_preserve_time():
    seq = [{("0", "0", p), ("0", "-1", "36")} for p in "ABCDEFGHABCDX"]
    result = describe(seq)
    assert result["bars"] == 13
    assert result["analyzed_bars"] == 12
    assert result["pitched"]["first_return"] == [1, 9]
    assert result["pitched"]["loop_share"] == 0
    assert result["drums"]["longest_loop"] == 12
    assert result["drums"]["first_return"] is None
    assert result["drums"]["similarity"]["8"] == 1
    assert result["pitched"]["similarity"]["8"] == 1
    assert result["pitched"]["similarity"]["4"] == 0
    seq[1].remove(("0", "0", "B"))
    assert describe(seq)["pitched"]["similarity"]["8"] == 0.75


def test_short_and_invalid_samples():
    beat = {("0", "-1", "36")}
    rows = [describe([beat]), describe([beat] * 5), {"error": "failed"}]
    result = summarize(rows)
    assert result["valid"] == 2
    assert result["under_8_bars"] == 2
    assert result["drums"]["return_rate"] is None
    assert result["pitched"]["songs"] == 0
    assert result["drums"]["mean_similarity"]["4"] is None
    assert result["drums"]["similarity_song_counts"]["1"] == 1
    assert summarize([{"error": "invalid"}])["median_bars"] is None


def test_cli(tmp_path, monkeypatch):
    score = Score(480)
    track = Track("piano", 0, False)
    track.notes.append(Note(0, 480, 60, 90))
    score.tracks.append(track)
    score.dump_midi(tmp_path / "sample-1.mid")
    (tmp_path / "sample-1.json").write_text('{"eos": true}')
    (tmp_path / "sample-2.json").write_text('{"error": "generation failed"}')
    (tmp_path / "sample-3.mid").write_bytes(b"bad")
    tok = tokenizer()
    cache = tmp_path / "lakh.npz"
    ids = tok(score).ids
    np.savez(
        cache,
        vocab=json.dumps(tok.vocab),
        validation=ids,
        validation_lengths=[len(ids)],
    )
    out = tmp_path / "out" / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_compound.py",
            "--samples",
            str(tmp_path),
            "--cache",
            str(cache),
            "--out",
            str(out),
        ],
    )
    main()
    report = json.loads(out.read_text())
    assert report["validation"]["valid"] == 1
    assert report["samples"]["sample-2.mid"]["error"] == "generation failed"
    assert report["samples"]["sample-3.mid"]["error"]
    result = report["generated"]
    assert result["total"] == 3
    assert result["valid"] == 1
    assert result["eos_observed"] == 1
    assert result["eos_under_8_bars"] == 1


def test_bad_cache_or_missing_samples(tmp_path):
    with pytest.raises(ValueError, match="No sample"):
        evaluate(tmp_path, tmp_path / "none")
    cache = tmp_path / "lakh.npz"
    np.savez(cache, vocab="{}")
    with pytest.raises(ValueError, match="vocabulary"):
        list(validation(cache, tokenizer().vocab))


def test_fixed_horizon_ignores_short_outputs_and_late_returns():
    def phrase(values):
        return describe([{("0", "0", str(value))} for value in values])

    early = phrase([*range(8), *range(4), *range(8, 29)])
    late = phrase([*range(29), *range(4), 35])
    short = phrase(range(32))
    summary = summarize([early, late, short])["pitched"]
    assert summary["first_32_eligible"] == 2
    assert summary["first_32_return_rate"] == 0.5
    assert summary["return_rate"] == 0.66667
