import numpy as np
import pytest

from experiments.phrase_plan import first, roots, summarize
from src import outline as ol
from src import score_codec as sc


def plan(lags):
    x = np.zeros((len(lags), sc.COLUMNS), dtype=np.int16)
    x[:, sc.KIND] = ol.OUTLINE
    x[:, sc.B] = ol.NO_TONE + 1
    x[:, sc.A] = np.asarray(lags) + sc.NEW
    return x


def test_direct_return_with_musical_contrast_only():
    chart = plan([0] * 8 + [8] * 3 + [0])
    assert first(chart) == (0, 4, 8)
    chart[8, sc.A] = sc.NEW
    assert first(chart) is None
    chart[8, sc.A] = sc.NEW + 8
    chart[4:6, sc.A] = sc.NEW + 4
    assert first(chart) is None
    # A two-hop link also counts as repeating the outer phrase.
    chart[5, sc.A] = sc.NEW + 1
    assert first(chart) is None
    assert roots(chart)[5] == 0
    chart[4:6, sc.A] = sc.NEW
    chart[4:6, sc.B] = ol.NO_TONE
    assert first(chart) is None
    with pytest.raises(ValueError):
        roots(plan([0, 2]))
    chart[1, sc.B] = ol.NO_TONE
    with pytest.raises(ValueError):
        roots(chart)


def test_include_unplayed_phrases_and_short_plans():
    failed = {"planned": True, "played": False, "scored": False}
    played = {"planned": True, "played": True, "scored": True, "mean": 0.83}
    short = {"planned": False, "played": False, "scored": False}
    result = summarize(
        {0: {"32": failed, "64": failed}, 1: {"32": short, "64": played}}
    )
    assert result["32"] == {
        "n": 2,
        "planned": 1,
        "played": 0,
        "scored": 0,
        "overlap": None,
    }
    assert result["64"] == {
        "n": 2,
        "planned": 2,
        "played": 1,
        "scored": 1,
        "overlap": 0.83,
    }
