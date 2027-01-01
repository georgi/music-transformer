"""Motif pretraining uses completed history and never feeds targets to the player."""

import json
import math
from argparse import Namespace

import numpy as np
import pytest
import torch

from experiments.classical_build import codec, pack
from experiments.colab import plan
from experiments.score_panel import checkpoint
from src import classical as cl
from src import compound_codec as cc
from src import pretraining as pt
from src import score_codec as sc
from src import score_motif as sm
from src import score_train as st
from src.score_model import ScoreModel


def passage(bars=11, shift=0, broken=False):
    first = [60, 64, 62, 69, 67, 65, 66, 68]
    rows = []
    for b in range(bars):
        if b in (0, 8):
            pitches = [p + (shift if b else 0) for p in first]
            if broken and b:
                pitches[-1] += 1
            for i, pitch in enumerate(pitches):
                rows.append([b * 96 + i * 12, 0, pitch, 3, 6, b, i * 12])
        else:
            pos = 95 if b in (1, 9) else 0
            rows.append([b * 96 + pos, 0, 45 + b, 3, 0, b, pos])
    return pack([(4, 4)] * bars, np.array(rows))


def example(packed):
    c = codec()
    block, section = next(c.sections(packed))
    return torch.from_numpy(block).long(), sm.labels(section, c, block)


def net(motif=True):
    torch.manual_seed(37)
    return ScoreModel(
        len(cl.METERS),
        context=256,
        layers=2,
        width=32,
        motif=motif,
        positions=cl.POSITIONS,
    ).eval()


def test_reference_and_shift_use_the_same_label_and_skip_ineligible():
    rows, labels = example(passage())
    assert (rows[:, sc.B][rows[:, sc.KIND] == sc.TRACK] == sc.NEW + 8).any()
    assert labels[:, 1].tolist() == [0] * 8 + [2, 1, 1] + [0] * (sc.MAX_BARS - 11)
    assert torch.equal(labels[:, 1], example(passage(shift=5))[1][:, 1])
    assert example(passage(shift=5, broken=True))[1][8, 1] == 1
    assert (rows[labels[:11, 0].long(), sc.KIND] == sc.BAR).all()
    assert not example(passage(7))[1][:, 1].any()


def test_same_prefix_different_targets_and_gradients_only_at_eligible_bars():
    original, labels = example(passage(shift=3))
    altered, other = example(passage(shift=3, broken=True))
    assert not torch.equal(labels, other)
    x = torch.stack([original, altered])
    model = net()
    plain = net(False)
    for k, v in plain.state_dict().items():
        assert torch.equal(v, model.state_dict()[k])
    # Make the readout sensitive to its input, unlike its constant initialization.
    torch.nn.init.normal_(model.motif.head.weight, std=0.1)
    h = model.hidden(x[:, :-1])
    h.retain_grad()
    y = torch.stack([labels, other])
    loss, scores = model.motif.costs(h, y)
    torch.testing.assert_close(scores[0, 8], scores[1, 8])
    torch.testing.assert_close(h, plain.hidden(x[:, :-1]))
    loss.backward()
    mask = torch.zeros(h.shape[:2], dtype=torch.bool)
    for i, side in enumerate(y):
        mask[i, side[side[:, 1] > 0, 0].long()] = True
    assert torch.equal(h.grad.abs().sum(-1) > 0, mask)
    assert model.backbone.embed_tokens.weight.grad.abs().sum() > 0
    blank, excluded = example(passage(7))
    empty, _ = model.motif.costs(model.hidden(blank[None, :-1]), excluded[None])
    assert empty.item() == 0 and torch.isfinite(empty)


def test_length_sort_preserves_targets_and_loss_across_microbatches():
    c = codec()
    blocks = [
        next(c.sections(p))
        for p in (passage(13, 2), passage(6), passage(10), passage(9, 4, True))
    ]
    rows = st.Windows(blocks, transpose=4, motif_codec=c)
    order = [(0, 3), (1, -1), (2, 0), (3, -3)]
    model = net()
    costs = []
    for size in (1, 2, 4):
        groups = pt.collate(rows, order, size, sc.PAD, False, sidecar=rows.motif_target)
        n = sum(int((side[..., 1] > 0).sum()) for _, _, side in groups)
        assert n == 8
        cost = 0
        for items, _, targets in groups:
            assert items.shape[-1] == sc.COLUMNS
            for block, y in zip(items, targets, strict=True):
                count = int((block[:, sc.KIND] == sc.BAR).sum())
                expected = next(k for k in order if rows[k][1, sc.A] == count)
                assert torch.equal(y, rows.motif_target(expected))
            h = model.hidden(items[:, :-1].long())
            cost += float(model.motif.costs(h, targets)[0].detach()) / n
        costs.append(cost)
    np.testing.assert_allclose(
        costs, [-(2 * math.log(0.1) + 6 * math.log(0.9)) / 8] * 3, rtol=1e-5
    )


def test_classical_motif_pretraining_resume_and_selection(tmp_path):
    cache = tmp_path / "cache.npz"
    songs = [passage(13, 2), passage(6), passage(10), passage(9, 4, True)]
    ids = np.concatenate(songs)
    lengths = np.array(list(map(len, songs)))
    np.savez(
        cache,
        source=cl.SOURCE,
        source_sha256="fixture",
        vocab=json.dumps(codec().vocab),
        version=cc.VERSION,
        train=ids,
        train_lengths=lengths,
        validation=ids,
        validation_lengths=lengths,
        test=ids,
        test_lengths=lengths,
    )
    opts = {
        "width": 32,
        "device": "cpu",
        "layers": 1,
        "context": 256,
        "steps": 4,
        "full_every": 2,
        "save_every": 2,
        "effective": 4,
        "micro": 2,
        "transpose": 4,
        "motif_weight": 0.25,
    }
    root = tmp_path / "one"
    resumed = tmp_path / "two"
    st.train(root, cache, **opts)
    st.train(resumed, cache, stop_at=2, **opts)
    with pytest.raises(ValueError, match="Incompatible"):
        st.train(resumed, cache, **{**opts, "motif_weight": 0.5})
    st.train(resumed, cache, **opts)
    a, b = [pt.read_checkpoint(folder / "last.pt") for folder in (root, resumed)]
    assert a["history"] == b["history"]
    for k, w in a["model"].items():
        assert torch.equal(w, b["model"][k])
    assert a["model"]["motif.head.weight"].abs().sum() > 0
    model, _, run, step = checkpoint(resumed / "best.pt")
    assessment = st.held_out_classical(resumed, cache, "cpu", 2)
    assert assessment["step"] == step and assessment["motif_returns"] == 2
    assert assessment["bits_per_note"] == pytest.approx(min(h[1] for h in a["history"]))
    assert model.motif is not None and run["motif"] == sm.config(0.25)
    logs = list(map(json.loads, (resumed / "metrics.jsonl").read_text().splitlines()))
    for r in logs:
        if "objective" in r:
            assert r["motif_bars"] == 8
            assert r["objective"] == pytest.approx(
                r["train_loss"] + 0.25 * r["motif_loss"]
            )
        else:
            assert (
                r["validation_motif_bars"] == 8 and r["validation_motif_returns"] == 2
            )
            assert 0 < r["validation_motif_rate"] < 1 and r["validation_motif_loss"] > 0
    assert (
        step
        == min(
            (r["validation_loss"], r["step"]) for r in logs if "validation_loss" in r
        )[1]
    )


def test_colab_motif_plan():
    args = Namespace(
        view="score",
        classical="path",
        seed=37,
        micro=4,
        steps=3500,
        effective=8,
        width=512,
        layers=8,
        lr=0.0003,
        transpose=4,
        parts=True,
        references=True,
        form=True,
        motif_weight=0.25,
        classical_test=True,
    )
    files, command = plan(args)
    assert "src/score_motif.py" in files
    assert "--classical-test" in command
    assert command[command.index("--motif-weight") + 1] == "0.25"
    for weight in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            sm.config(weight)
