import numpy as np
import pytest
import torch

from experiments.arranger_panel import aligned, play, sample_plans
from experiments.heldout import combine_roles, event_roles, measure, validation_subset
from experiments.score_batch import BatchedDecoder
from src import score_arranger as sa
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreState


def original(last_reference=True):
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 3)
    state.push(sc.DECLARE, 2)
    for i in range(3):
        state.push(sc.BAR, 1)
        if i == 1 or i == 2 and last_reference:
            state.push(sc.TRACK, 2, sc.NEW + 1)
        else:
            state.push(sc.TRACK, 2, sc.NEW)
            state.push(sc.NOTE, 1, 21 + i, 2, 1)
            state.push(sc.NOTE, 2, 25 + i, 2, 1)
    state.push(sc.EOS)
    return codec, np.asarray(state.rows, dtype=np.int16)


@torch.inference_mode()
def test_header_view_does_not_convey_future_notes_or_counts():
    codec, raw = original()
    before = raw.copy()
    train, plan = sa.headers(raw, counts=True), sa.headers(raw)
    assert train[:, sc.COUNT].sum() == raw[:, sc.COUNT].sum() == 6
    assert plan[:, sc.COUNT].sum() == 3
    assert not np.any(plan[:, sc.KIND] == sc.NOTE)
    assert sa.verify_plan(plan, codec).ended
    np.testing.assert_array_equal(raw, before)
    raw[raw[:, sc.KIND] == sc.NOTE, sc.B] += 3
    np.testing.assert_array_equal(sa.headers(raw), plan)
    model = ScoreModel(len(codec.meters) - 1, 128, 32, 1, parts=False).eval()
    t = torch.as_tensor(np.stack([train, plan]), dtype=torch.long)
    t[0, :, sc.LINK] = 0
    h = model.hidden(t)
    torch.testing.assert_close(h[0], h[1])
    bad = raw.copy()
    bad[-2, sc.LINK] = len(raw)
    with pytest.raises(ValueError, match="links"):
        sa.headers(bad)
    with pytest.raises(ValueError, match="Unreachable"):
        sa.verify_plan(train, codec)


@torch.inference_mode()
def test_future_header_cannot_affect_first_part():
    codec, raw = original()
    p = sa.headers(raw)
    q = sa.headers(original(False)[1])
    player = ScoreModel(len(codec.meters) - 1, 256, 32, 1).eval()
    with torch.no_grad():
        player.event_head.weight.zero_()
        player.event_head.bias[sc.NOTE] = -100
    a, b = [
        sa.Player(player, codec, 123, Policy(), plan=plan).generate() for plan in (p, q)
    ]
    assert aligned(a, p) == len(p)
    assert aligned(b, q) == len(q)
    np.testing.assert_array_equal(a[:-2], b[: len(a) - 2])
    assert (a[:, sc.KIND] == sc.NOTE).sum() == 1
    assert (b[:, sc.KIND] == sc.NOTE).sum() == 2
    with pytest.raises(ValueError, match="deviated"):
        aligned(a, q)
    with pytest.raises(ValueError, match="trace"):
        sa.Player(player, codec, 123, Policy(), plan=q, trace=True)


def test_event_likelihood_factorizes():
    torch.manual_seed(14)
    scores = torch.randn(2, 6, sc.MORE + 1) * 8
    kind = torch.tensor(
        [
            [sc.NOTE, sc.TRACK, sc.NOTE, sc.TRACK, sc.EOS, sc.PAD],
            [sc.PLAN, sc.DECLARE, sc.BAR, sc.TRACK, sc.NOTE, sc.EOS],
        ]
    )
    gate, identity = event_roles(scores, kind)
    ce = torch.nn.functional.cross_entropy(
        scores.transpose(1, 2), kind, ignore_index=sc.PAD, reduction="none"
    )
    torch.testing.assert_close(gate + identity, ce)
    assert identity[kind == sc.NOTE].sum() == 0
    assert gate[kind == sc.PAD].sum() == 0


def test_fixed_validation_subsets_are_nested_and_exclude_overlap():
    material = ({}, "test", list("abcdefghi"), [1, 3, 6])
    subset, ids = validation_subset(material, 4)
    assert ids == validation_subset(material, 5)[1][:4]
    assert not set(ids).intersection(material[-1])
    assert subset[2] == [material[2][i] for i in ids]
    assert subset[-1] == []
    with pytest.raises(ValueError):
        validation_subset(material, 7)


def test_combined_loss_uses_each_decision_exactly_once():
    codec, raw = original()
    n = len(codec.meters) - 1
    models = {}
    for key, part, cfg in (
        ("arranger", sa.headers(raw, counts=True), False),
        ("player", raw, True),
    ):
        model = ScoreModel(n, 128, 32, 1, parts=cfg)
        blocks = [(i, torch.from_numpy(part)) for i in range(2)]
        result = measure(model, blocks, 2, score=True, excluded=[1])
        result["training_run"] = {"digest": "toy", "references": True}
        result["view"] = "score" if cfg else "headers_only"
        result["context"] = 128
        models[key] = result
        by_field = result["all"]["decisions"]
        assert sum(d["bpn"] for d in by_field.values()) == pytest.approx(
            result["all"]["fields"][2]
        )
        assert by_field["recent_part"]["n"] == 4
        assert by_field.get("pitch", {}).get("n", 0) == (4 if cfg else 0)
    combo = combine_roles(models, [1])["arranger+player"]
    for key in ("all", "no_exact_overlap", "excluded"):
        goal = sum(models[k][key]["by_role"][k] for k in models)
        assert combo[key]["bpn"] == pytest.approx(goal, abs=1e-5)
        assert sum(models["player"][key]["by_role"].values()) == pytest.approx(
            models["player"][key]["bpn"]
        )
    models["arranger"]["per_song"]["notes"][0] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        combine_roles(models, [1])


def test_frozen_plan_replays_and_detects_tampering(tmp_path):
    codec, _ = original()
    n = len(codec.meters) - 1
    planner = ScoreModel(n, 128, 32, 1, parts=False).eval()
    with torch.no_grad():
        planner.event_head.weight.zero_()
        planner.event_head.bias[sc.DECLARE] = -100
        planner.event_head.bias[sc.TRACK] = 100
    player = ScoreModel(n, 128, 32, 1).eval()
    seeds = [9, 44]
    decoder = BatchedDecoder(planner, codec)
    policy = Policy(length=3)
    plans = sample_plans(decoder, seeds, policy, tmp_path, 2)
    assert all(v[-1, 0] in (sc.EOS, sc.MORE) for v in plans.values())
    (tmp_path / "plan-9.json").unlink()
    reloaded = sample_plans(decoder, seeds, policy, tmp_path, 2)
    for i in seeds:
        np.testing.assert_array_equal(plans[i], reloaded[i])
    for _ in range(2):
        play(BatchedDecoder(player, codec), seeds, plans, policy, tmp_path, 2, 3)
    (tmp_path / "plan-9.npz").write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed"):
        sample_plans(decoder, seeds, policy, tmp_path, 2)
