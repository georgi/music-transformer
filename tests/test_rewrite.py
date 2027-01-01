import numpy as np
import pytest

from experiments.outline_branch import TAKES, trial
from experiments.rewrite import inspect, selection
from experiments.variation import CLASSES, count, describe
from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


def chart():
    codec = ol.OutlineCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 8)
    state.push(sc.DECLARE, 2)
    for lag in (0, 0, 0, 0, 1, 2, 1, 1):
        state.push(ol.OUTLINE, sc.NEW + lag, 2, 2, 2)
    for j in range(8):
        state.push(sc.BAR, 1 if j != 6 else 2)
        if j == 1:
            state.push(sc.TRACK, 2, sc.NEW + 1)
            continue
        state.push(sc.TRACK, 2, sc.NEW)
        for i in range(4):
            key = 36 + i + int(j == 4) + int(j == 5 and i == 2)
            state.push(sc.NOTE, i + 1, key, 3 + int(j == 3), 1)
    state.push(sc.EOS)
    return codec, np.asarray(state.rows, np.int16)


def test_classification_separates_rewriting_from_retrieval():
    codec, x = chart()
    labels = [r["kind"] for r in describe(x)]
    assert labels == ["fresh", *CLASSES[:-1], "fresh", "rewritten"]
    stats = count([x])
    assert sum(stats["notes"].values()) == 32
    assert stats["notes"] == stats["rich"]
    assert count([x[:-1]])["notes"]["rewritten"] == 4
    start, lags = selection(x)
    assert (start, lags) == (5, [1, 2, 1, 1])
    bars, result = inspect(x, codec, start, lags)
    assert len(bars) == 8 and result["match"] == 1 and result["written"] == 4


@pytest.mark.parametrize("binding", [True, False])
def test_exact_replay_and_mlp_shadow_use_the_existing_plan(monkeypatch, binding):
    codec, chart_rows = chart()
    model = ScoreModel(
        len(codec.meters) - 1, 256, 32, 2, outline=True, binding=binding, pointer=True
    ).eval()
    # Force just a short reachable outline and palette. Let the transformer
    # draw every event after the plan, including all of the interventions.
    original = ScoreSampler.draw
    first = np.where(chart_rows[:, sc.KIND] == sc.BAR)[0][0]

    def draw(self, scores, allowed, **kwargs):
        pos = len(self.state.rows)
        if pos < first or (pos == first and kwargs.get("field", 0) == 0):
            value = int(chart_rows[pos, kwargs.get("field", 0)])
            assert value in allowed
            return value
        return original(self, scores, allowed, **kwargs)

    monkeypatch.setattr(ScoreSampler, "draw", draw)
    policy = Policy()
    raw = ScoreSampler(model, codec, 45, policy).generate()
    assert raw[-1, sc.KIND] in (sc.EOS, sc.MORE)
    before = len(model.backbone.layers[0].mlp._forward_hooks)
    results = list(trial(model, codec, raw, 45, policy, 5, 8))
    assert tuple(r[0] for r in results) == TAKES
    assert len(model.backbone.layers[0].mlp._forward_hooks) == before
    np.testing.assert_array_equal(raw, results[0][1])
    for _, rows, _, _ in results[1:]:
        np.testing.assert_array_equal(rows[first - 4 : first, sc.A], sc.NEW)
        np.testing.assert_array_equal(rows[: first - 4], raw[: first - 4])
    with pytest.raises(ValueError, match="no planned"):
        list(trial(model, codec, raw, 45, policy, 1, 4))
