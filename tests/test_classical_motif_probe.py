"""Small deterministic tests for the classical barline diagnostics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.classical_build import codec, pack
from experiments.classical_motif_probe import (
    contrastive_loss,
    interval,
    linear_scores,
    projected,
    ranking,
    similarity,
    top_credit,
)
from experiments.classical_motifs import matches, metadata, previous_features
from experiments.classical_states import VIEWS, selected, states
from src import classical as cl
from src import score_codec as sc
from src.score_model import ScoreModel

TUNE = np.array([60, 62, 64, 65, 66, 64, 62, 61, 60, 55, 57, 62, 60])


def phrase(bar, offset=0, part=0):
    i = np.arange(len(TUNE))
    return np.column_stack(
        [
            96 * bar + i * 12,
            np.full_like(i, part),
            TUNE + offset,
            np.full_like(i, 6),
            np.full_like(i, 72),
        ]
    )


def test_overlapping_runs_multiple_sources_and_modulations():
    events = np.concatenate(
        [phrase(0), phrase(8, 3), phrase(16, 3), phrase(24, 7, part=1)]
    )
    allowed, positive, shifted, completed = matches(events, events[:, 0] // 96, 26)
    assert np.flatnonzero(positive.any(1)).tolist() == [8, 16]
    assert np.flatnonzero(shifted.any(1)).tolist() == [8]
    assert np.flatnonzero(positive[16]).tolist() == [0, 8]
    assert not allowed[:8].any() and allowed[8, 0] and not allowed[8, 1]
    assert completed[8] and completed[9] and not completed[:8].any()
    assert not (positive & ~allowed).any()
    assert not (shifted & ~positive).any()


def test_source_is_complete_before_query_and_query_never_makes_a_key():
    # An opening which starts long ago but has its eighth attack only in bar nine.
    # This is legal in short meters. The query may see it starting at bar ten.
    events = phrase(0)[:8]
    events[:, 0] = np.array([0, 24, 48, 72, 96, 120, 168, 216])
    allowed, pos, _, _ = matches(events, events[:, 0] // 24, 12)
    assert not allowed[:10, 0].any() and allowed[10, 0] and not pos.any()
    extended = np.concatenate([events, phrase(4)])
    extra = matches(extended, extended[:, 0] // 24, 23)[0]
    np.testing.assert_array_equal(allowed, extra[:12, :12])


def test_prefix_is_independent_of_current_notes():
    # Identical instrument declarations, meter and plan. Only the last pitch changes.
    c = codec()
    model = ScoreModel(
        meters=len(cl.METERS), positions=cl.POSITIONS, width=32, layers=2, context=128
    ).eval()

    def example(pitch):
        packed = pack(
            [(4, 4)] * 3,
            np.array(
                [
                    [0, 1, 62, 3, 2, 0, 0],
                    [96, 1, 65, 3, 2, 1, 0],
                    [192, 1, pitch, 3, 2, 2, 0],
                ]
            ),
        )
        return next(c.windows(packed))

    x, y = example(65), example(69)
    a = states(model, x, check_prefix=True)
    b = states(model, y, check_prefix=True)
    for name in ("input", "middle", "before"):
        np.testing.assert_allclose(
            a[VIEWS.index(name)], b[VIEWS.index(name)], atol=0.002
        )
    assert not np.allclose(a[VIEWS.index("pooled"), -1], b[VIEWS.index("pooled"), -1])
    empty = np.zeros((3, 3), bool)
    np.testing.assert_array_equal(metadata(x, empty), metadata(y, empty))
    assert not any(layer._forward_hooks for layer in model.backbone.layers)


def test_all_positive_sources_receive_credit_and_padding_is_ignored():
    logits = torch.tensor([[0.0, 0.0, 0.0, 100.0]], requires_grad=True)
    legal = torch.tensor([[True, True, True, False]])
    true = torch.tensor([[True, False, True, False]])
    loss = contrastive_loss(logits, legal, true)
    assert loss.item() == pytest.approx(np.log(1.5))
    loss.backward()
    assert (
        logits.grad[0, 3] == 0
        and logits.grad[0, 1] > 0
        and (logits.grad[true] < 0).all()
    )
    credit = top_credit(logits.detach().numpy(), legal.numpy(), true.numpy())
    assert credit[0] == pytest.approx(2 / 3)


def test_ties_and_grouped_bootstrap():
    assert ranking([1, 1, 0, 0], [0, 0, 0, 0]) == (0.5, 0.5)
    assert ranking([0, 1, 0, 1], [0, 1, 0, 1]) == (1.0, 1.0)
    assert interval([1.0, 0.0], ["a", "a"]) == [0.5, 0.5, 0.5]
    with pytest.raises(ValueError):
        ranking([1, 1], [2, 3])
    with pytest.raises(ValueError):
        selected({}, "test")


def test_chroma_shift_search():
    x = np.zeros((3, 12))
    x[0, [0, 4, 7]] = 1
    x[1, [1, 5, 9]] = 1
    x[2] = np.roll(x[0], 2)
    s = SimpleNamespace(query=np.array([2]), keys=np.array([[0, 1]]))
    assert similarity(x, s)[0, 0] == 0.0
    shifted = similarity(x, s, shift=True)
    assert shifted[0, 0] == pytest.approx(1) and shifted[0, 1] < 0.9


def test_past_chroma_cannot_see_target_and_requires_a_consistent_shift():
    chroma = np.zeros((16, 12), "f")
    chroma[0, 1] = chroma[1, 6] = 1
    chroma[8, 3] = chroma[9, 8] = 1
    allowed = np.arange(16)[:, None] >= np.arange(16)[None, :] + 8
    completed = np.zeros(16, bool)
    completed[10] = True
    block = np.zeros((1, sc.COLUMNS), int)
    block[0, [sc.KIND, sc.B, sc.MEASURE]] = [sc.TRACK, sc.NEW + 8, 15]
    scores, quality, following = previous_features(chroma, allowed, completed, block)
    assert np.flatnonzero(following).tolist() == [11, 12, 15]
    assert scores[10, 2] == 1 and not scores[~allowed].any()
    chroma[10:] = np.arange(12)
    altered, features, _ = previous_features(chroma, allowed, completed, block)
    np.testing.assert_array_equal(scores[:11], altered[:11])
    np.testing.assert_array_equal(quality[:11], features[:11])
    chroma[9] = np.roll(chroma[9], 1)
    assert previous_features(chroma, allowed, completed, block)[0][10, 2] < 0.51


def test_readouts_fit_without_mutating_the_inputs_or_using_validation_targets():
    train = np.array([[1.0, -1.0], [-1.0, 1.0], [2.0, -2.0], [-2.0, 2.0]], "f")
    original = train.copy()
    scores = linear_scores(train, train, train > 0)
    np.testing.assert_array_equal(scores > 0, train > 0)

    def data():
        return SimpleNamespace(
            features={"pooled": train, "before": train},
            query=np.array([2, 3]),
            keys=np.array([[0, 1, -1], [0, 1, 2]]),
            targets=np.array([[True, False, False], [False, True, False]]),
        )

    valid = data()
    a = projected(data(), valid, "before", epochs=2)
    valid.targets[:] = False
    b = projected(data(), valid, "before", epochs=2)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(train, original)
