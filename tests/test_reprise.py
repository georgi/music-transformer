import json

import numpy as np
import pytest
import torch

from experiments.heldout import field_nll, score_rows
from experiments.reprise_audit import audit_window, stats
from experiments.rollout import bounds, branch, score
from experiments.score_batch import BatchedDecoder
from experiments.score_panel import checkpoint, save_generated, verify, verify_sample
from experiments.score_probe import alternatives
from src import score_codec as sc
from src import score_reprise as rp
from src import score_train as st
from src.compound_codec import VERSION
from src.music_corpus import LAKH_SHA, tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


@pytest.fixture
def performance():
    codec = rp.RepriseCodec(tokenizer().vocab)
    normal = sc.ScoreCodec(codec.vocab)
    original = ScoreState(normal)
    original.push(sc.PLAN, 6)
    for program in (sc.DRUM, 2, 10):
        original.push(sc.DECLARE, program)
    for bar in range(6):
        original.push(sc.BAR, 1)
        original.push(sc.TRACK, sc.DRUM, sc.NEW)
        original.push(sc.NOTE, 1, 7, 1 + bar, 1)
        original.push(sc.TRACK, 2, sc.NEW + int(bar in (1, 3)))
        if bar not in (1, 3):
            original.push(sc.NOTE, 1, 3, 5, 2)
            original.push(sc.NOTE, 1, 11, 3 + bar, 1)
            original.push(sc.NOTE, 2, 2, 3, 2 + bar)
        original.push(sc.TRACK, 10, sc.NEW)
        original.push(sc.NOTE, 1, 1 + bar, 6, 2)
    original.push(sc.EOS)
    raw = np.asarray(original.rows, dtype=np.int16)
    return codec, raw, rp.annotate(raw)


@torch.inference_mode()
def test_arranged_reprise_respects_the_attack_source_and_generated_notes(performance):
    torch.manual_seed(41)
    codec, _, rows = performance
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 2, reprise=True).eval()
    at, stop = next(bounds(rows, 3, 3))
    take = branch(model, codec, rows, at, stop, "notes", 462, Policy())

    def track(x):
        return x[x[:, sc.KIND] == sc.TRACK, :4]

    np.testing.assert_array_equal(track(take), track(rows[:stop]))
    assert score(model, codec, take, Policy(), 3, 3)["complete"]


def test_attack_repeats_keep_all_performances_and_choose_latest_alias(performance):
    codec, raw, alt = performance
    _, stats0 = audit_window(codec, raw)
    assert stats0["marked"] == stats0["variations"] == 3
    assert stats0["marked_notes"] == 9
    assert stats(raw)["variation_notes"] == stats0["variation_notes"]
    verify(alt, codec)
    assert np.array_equal(codec.decode(raw), codec.decode(alt))
    keep = (raw[:, sc.KIND] == sc.TRACK) & (raw[:, sc.A] == 2)
    assert alt[keep, sc.VELOCITY].tolist() == [1, 0, 2, 0, 2, 2]
    drums = (raw[:, sc.KIND] == sc.TRACK) & (raw[:, sc.A] == sc.DRUM)
    assert not alt[drums, sc.VELOCITY].any()
    assert (
        alt[(raw[:, sc.A] == 10) & (raw[:, sc.KIND] == sc.TRACK), sc.VELOCITY] == 1
    ).all()
    assert np.array_equal(alt[:, 4:], raw[:, 4:])
    broken = alt.copy()
    i = np.flatnonzero(keep)[2] + 1
    broken[i, sc.B] += 1
    with pytest.raises(ValueError, match="Unreachable"):
        verify(broken, codec)


def test_forced_fields_come_only_from_the_past_and_charge_expression(performance):
    codec, _raw, alt = performance
    torch.manual_seed(8)
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 1, reprise=True)
    full = torch.tensor(alt, dtype=torch.long)
    batch = torch.nn.utils.rnn.pad_sequence([full, full[:29]], batch_first=True)
    labels = batch[:, 1:]
    forced, stop, source = rp.instructions(labels)
    assert int(forced[0].sum()) == 9
    assert int(stop[0].sum()) == 3
    assert torch.equal(source[forced], labels[forced][:, :3])
    assert not source[~forced].any()
    for n in range(2, len(full)):
        # Replace the entire current label. Earlier tokens have to suffice.
        cut = labels[:, :n].clone()
        cut[:, -1] = 0
        prefix = rp.instructions(cut)
        for expected, actual in zip((forced, stop, source), prefix, strict=True):
            assert torch.equal(expected[:, :n], actual)
    h = model.hidden(batch[:, :-1])
    scores = list(model.logits(h, labels))
    for field in range(3):
        assert torch.equal(
            scores[field][forced].argmax(-1) + int(field > 0),
            labels[..., field][forced],
        )
        assert torch.all(scores[field][forced].softmax(-1).amax(-1) == 1)
    assert torch.all(scores[0][stop][:, sc.NOTE] < -1000)
    assert torch.all(scores[3][forced][:, : sc.DYNAMICS] > -1000)
    assert torch.all(scores[3][forced][:, sc.DYNAMICS :] < -1000)
    assert torch.all(scores[4][forced] > -1000)
    nll, notes = model(batch)
    check = field_nll(model, batch, True, by_event=True, by_role=True)
    torch.testing.assert_close(check[0].sum() * np.log(2), nll)
    assert notes == batch[..., sc.COUNT].sum()
    nll.backward()
    g = model.reprise.choice[-1].weight.grad
    assert torch.isfinite(g).all() and g.norm() > 0


def test_reprise_sampling_can_change_velocity_but_not_when_or_what(performance):
    codec, _, raw = performance
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 1, reprise=True).eval()
    with pytest.raises(ValueError, match="Reprise mismatch"):
        ScoreSampler(model, sc.ScoreCodec(codec.vocab), 25, Policy())
    with pytest.raises(ValueError):
        ScoreSampler(model, codec, 25, Policy(chord_tail="lakh"))
    prefix = raw[: np.flatnonzero(raw[:, 0] == sc.BAR)[2] + 1]
    s = ScoreSampler(model, codec, 53, Policy()).prime(prefix)
    # Select the actual third-bar entrance. Leave both expressive fields free.
    original = s.draw

    def follow(scores, allowed, **opts):
        field = opts.get("field", 0)
        row = raw[len(s.state.rows)]
        if row[0] == sc.TRACK or s.state.program == sc.DRUM or field < 3:
            assert int(row[field]) in allowed
            return int(row[field])
        return original(scores, allowed, **opts)

    s.draw = follow
    while not s.state.pattern:
        s.advance()
    for _ in range(3):
        assert s.state.kinds() == [sc.NOTE]
        assert len(s.state.options_a(sc.NOTE)) == 1
        s.advance()
    assert sc.NOTE not in s.state.kinds()
    made = np.asarray(s.state.rows)
    verify(made, codec)
    np.testing.assert_array_equal(made[-3:, :3], raw[len(made) - 3 : len(made), :3])
    assert made[-3:, 3:5].min() >= 1


@torch.inference_mode()
def test_batched_reprise_replays_full_score_and_writes_the_performance(
    tmp_path, performance
):
    codec, original, alt = performance
    torch.manual_seed(3437)
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2, reprise=True).eval()

    class FollowScore(ScoreSampler):
        def draw(self, scores, allowed, **opts):
            field = opts.get("field", 0)
            choice = int(alt[len(self.state.rows), field])
            assert choice in allowed
            return choice

    # Force the registered choice for each field. All causal bookkeeping,
    # eligibility, caches and batched decoder calls are those used on Colab.
    results = BatchedDecoder(model, codec).generate(
        [7, 42], Policy(), 128, capture=128, sampler=FollowScore, trace=False
    )
    expected = torch.tensor(alt, dtype=torch.long)
    _, legal = alternatives(expected, codec, True)
    assert len(legal) == 18
    states = model.hidden(expected[None, :-1])[0]
    for seed, (raw, sampler, history) in zip((7, 42), results, strict=True):
        np.testing.assert_array_equal(raw, alt)
        torch.testing.assert_close(states, torch.stack(history), rtol=2e-5, atol=2e-5)
        path = tmp_path / f"sample-{seed}"
        save_generated(path, seed, raw, sampler, hidden=history)
        assert verify_sample(path, seed)["reached_plan"]
        with np.load(path.with_suffix(".npz")) as stored:
            np.testing.assert_array_equal(stored["rows"][1:-1], codec.decode(original))


def test_from_scratch_reprise_and_heldout_agree(tmp_path, performance):
    codec, _, alt = performance
    song = codec.decode(alt)
    ((_, raw),) = score_rows([song], codec.vocab, 128, True, reprise=True)
    assert (raw.long() == torch.tensor(alt)).all()
    cache = tmp_path / "toy.npz"
    np.savez(
        cache,
        vocab=json.dumps(codec.vocab),
        version=VERSION,
        source=LAKH_SHA,
        source_sha256="fixture",
        train=np.tile(song, (3, 1)),
        train_lengths=[len(song)] * 3,
        validation=song,
        validation_lengths=[len(song)],
    )
    kwargs = {
        "context": 128,
        "width": 32,
        "layers": 1,
        "steps": 2,
        "micro": 2,
        "effective": 2,
        "device": "cpu",
        "reprise": True,
    }
    for extra in (
        {"references": False},
        {"augment": ["thin"]},
        {"expand_history": True},
        {"profile": True},
    ):
        with pytest.raises(ValueError):
            st.train(tmp_path, cache, **kwargs, **extra)
    history = st.train(tmp_path, cache, **kwargs)
    net, decoder, run, step = checkpoint(tmp_path / "best.pt")
    assert step == 2 and run["reprise"] == rp.VERSION
    assert isinstance(decoder, rp.RepriseCodec) and net.reprise is not None
    nll, notes = net(raw.long()[None])
    assert history[-1][1] == pytest.approx(nll.item() / np.log(2) / notes.item())
