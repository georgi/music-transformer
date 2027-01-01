import json

import numpy as np
import pytest

from experiments.prompt_memory import compare, describe
from experiments.prompt_origin import origins, trace
from src import score_codec as sc


def phrase(start, base=60, n=12):
    return [(32 * start + 4 * i, start + i // 8, base + i % 7) for i in range(n)]


def test_aliases_keep_the_first_written_source_and_honor_the_chosen_lag():
    rows = []
    root = fresh = None
    for bar in range(1, 21):
        rows.append([sc.BAR] + [0] * 9)
        if bar == 7:
            root = len(rows)
        if bar == 19:
            fresh = len(rows)
        if bar in (7, 17, 18, 19, 20):
            lag, link = {17: (10, root), 18: (1, root), 20: (1, fresh)}.get(bar, (0, 0))
            rows.append([sc.TRACK, 5, lag + 1, 0, 0, 5, bar, 0, link, 0])
    kinds = origins(np.array(rows))
    assert [kinds[(i, 3)] for i in range(16, 20)] == [
        "direct",
        "indirect",
        "written",
        "later",
    ]
    rows[-1][sc.LINK] = root
    with pytest.raises(ValueError, match="chain"):
        origins(np.array(rows))


def test_origin_counts_overlaps_once_and_checks_the_previous_result():
    lines = {4: phrase(8, n=16), 3: phrase(16, 62, n=16)}
    stats, _ = describe(lines, 12)
    modes = {(16, 3): "direct", (17, 3): "written"}
    result = trace(lines, 12, modes, stats)
    assert result["attacks"] == 16 and result["direct"] == result["written"] == 8
    assert result["any_written"] and not result["entirely_written"]
    assert not result["entirely_replayed"]
    with pytest.raises(ValueError, match="coverage"):
        trace(lines, 12, modes, dict(stats, prompt_share=0))


def test_whole_prompt_and_then_later_source():
    stats, matches = describe({4: phrase(8), 3: phrase(16, 62) + phrase(24, 62)}, 12)
    assert stats["eligible"] and stats["any_prompt_share"] == 1
    assert stats["prompt_share"] == stats["continuation_share"] == 0.5
    assert matches["prompt"]["programs"] == [4, 3]
    assert matches["prompt"]["semitones"] == 2
    assert matches["continuation"]["bars"] == [17, 25]


def test_vamp_fails_absence_and_overlapping_windows_count_once():
    segments = [phrase(i, n=16) for i in [0, 12, 16, 20]]
    stats, matches = describe({0: [n for s in segments for n in s]}, 12)
    assert stats["any_prompt_share"] == 1
    assert stats["attacks"] == 32
    assert not stats["prompt"] and not stats["continuation"]
    assert not matches


def test_a_straddling_occurrence_breaks_absence_without_becoming_a_source():
    stats, matches = describe({0: phrase(0) + phrase(15) + phrase(23)}, 12)
    assert stats["any_prompt"] and stats["any_prompt_share"] == 0.75
    assert not matches
    stats, matches = describe({0: phrase(15) + phrase(23)}, 12)
    assert not stats["eligible"] and not stats["any_prompt"]
    assert not matches


def test_doubling_and_missing_attack_denominator():
    stats, matches = describe({3: phrase(8, 61), 4: phrase(8) + phrase(16)}, 12)
    assert stats["prompt_share"] == 1
    assert matches["prompt"]["programs"] == [4, 4]
    stats, _ = describe({3: phrase(8)}, 12)
    assert stats["prompt_share"] is None


@pytest.mark.parametrize("plan", ["recorded_profile", "recorded_outline"])
def test_exclude_future_info(tmp_path, monkeypatch, plan):
    manifest = {"start": 17, "horizon": 32, plan: True}
    (tmp_path / "result.json").write_text(json.dumps({"manifest": manifest}))
    monkeypatch.setattr("experiments.prompt_memory.sc.ScoreCodec", lambda v: None)
    monkeypatch.setattr("experiments.prompt_memory.Timeline", lambda v: None)
    with pytest.raises(ValueError, match="future"):
        compare([tmp_path], {}, 8)


def test_changed_prompt_or_partial_result(tmp_path, monkeypatch):
    manifest = {"start": 17, "horizon": 32}
    (tmp_path / "result.json").write_text(
        json.dumps({"manifest": manifest, "songs": {"1": {}, "2": {}}})
    )
    monkeypatch.setattr("experiments.prompt_memory.sc.ScoreCodec", lambda v: None)

    class Grid:
        def lines(self, rows, horizon):
            return {3: phrase(8) + phrase(16)}, int(rows[1])

    monkeypatch.setattr("experiments.prompt_memory.Timeline", lambda v: Grid())
    monkeypatch.setattr(
        "experiments.prompt_memory.parts", lambda rows, codec: (rows, rows[:1])
    )
    pair = [np.array([3, 48]), np.array([4, 48])]
    monkeypatch.setattr(
        "experiments.prompt_memory.load",
        lambda folder, k: pair if k == "1" else [pair[0], np.array([3, 24])],
    )
    with pytest.raises(ValueError, match="opening"):
        compare([tmp_path], {}, 12)
    pair[1][0] = 3
    result = compare([tmp_path], {}, 12)
    assert result["paired"] == ["1"]
    assert result["summary"]["recorded"]["complete"] == 2
    assert result["summary"][str(tmp_path)]["complete"] == 1
    assert result["changes"]["recorded"]["prompt"]["mean_change"] == 0
