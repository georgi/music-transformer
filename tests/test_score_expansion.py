import json

import numpy as np
import pytest
import torch

from experiments import repeat_path
from experiments import sounding_return as sounding
from experiments.colab import sha
from experiments.compare import write
from experiments.expansion import MODES, choose, masks, trial, versions
from experiments.notation_effect import compare
from experiments.score_panel import verify
from src import score_codec as sc
from src import score_expansion as ex
from src.music_corpus import tokenizer
from src.score_expansion import expand
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


@pytest.fixture
def excerpt():
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 24)
    for pg in [sc.DRUM, 2, 64]:
        state.push(sc.DECLARE, pg)
    for j in range(20):
        state.push(sc.BAR, 1)
        for pg in [sc.DRUM, 2, 64]:
            written = j == 0 or pg == 64
            state.push(sc.TRACK, pg, sc.NEW if written else sc.NEW + 1)
            if written:
                state.push(sc.NOTE, 1, 3, 5, 1)
                state.push(sc.NOTE, 1, 11, 2, 4)
    return codec, np.asarray(state.rows, dtype=np.int16)


def test_eligible_panel_slice_and_exclusions(tmp_path, excerpt):
    codec, raw = excerpt
    data = tmp_path / "source.npz"
    audit = tmp_path / "audit.json"
    body = codec.decode(raw, partial=True)
    # The fixture has 20 bars. Add the first bar to qualify for the probe.
    bars = np.flatnonzero(body[:, 0] == codec.bar)
    song = np.concatenate((body, body[bars[0] : bars[1]]))
    np.savez(
        data,
        validation=np.concatenate([song] * 5),
        validation_lengths=[len(song)] * 5,
        vocab=json.dumps(codec.vocab),
        source_sha256="toy",
    )
    write(
        audit,
        {"split": "validation", "corpus": "toy", "songs": 5, "potential_songs": [1]},
    )
    args = (data, audit, codec, {"digest": "toy"}, 8192)
    first = dict(choose(*args, 2))
    rest = dict(choose(*args, 2, skip=2))
    assert first.keys().isdisjoint(rest)
    assert first.keys() | rest.keys() == {"0", "2", "3", "4"}
    assert list(first) + list(rest) == list(dict(choose(*args, 4)))
    with pytest.raises(ValueError, match="Only 4"):
        list(choose(*args, 3, skip=2))


def test_effect_paired_by_song_and_checks_inputs(tmp_path):
    a, b = tmp_path / "plain", tmp_path / "augmented"
    for folder, changed in ((a, 0), (b, 0.25)):
        base, played = {}, {}
        for i in (0, 1):
            trial = {"digest": str(i), "first": i, "n": 2, "lengths": {}}
            trial["predictions"] = {}
            played[i] = {"program": 0, "candidates": 1}
            for mode, value in (("original", 0.75), ("pitched", 0.25 + i * changed)):
                metrics = {
                    "reuse": value,
                    "distant": value,
                    "bits": 3,
                    "brier": (value - i) ** 2,
                }
                trial["predictions"][mode] = {"first": metrics, "next_four": metrics}
                played[i][mode] = {
                    "attacks": value,
                    "exact": value,
                    "conditional_attacks": 0,
                }
            base[i] = trial
        path = folder / "expansion.json"
        write(
            path,
            {"step": 4000, "audit": "test", "weights": str(changed), "trials": base},
        )
        write(
            folder / "sounding-return.json",
            {
                "probe": sha(path),
                "weights": str(changed),
                "draws": 16,
                "trials": played,
            },
        )
    result = compare(a, b)
    assert result["all"]["first"]["reuse"]["gap"]["change"]["mean_change"] == -0.125
    assert result["reused"]["sound"]["attacks"]["gap"]["change"]["mean_change"] == -0.25
    assert result["new"]["first"]["bits"]["gap"]["change"]["mean_change"] == 0
    base[1]["digest"] = "other"
    write(
        path, {"step": 4000, "audit": "test", "weights": str(changed), "trials": base}
    )
    with pytest.raises(ValueError, match="Sounding"):
        compare(a, b)
    with pytest.raises(ValueError, match="Pair identical"):
        compare(a, b, sound=False)


def test_remap_performance_roots_and_subsequent_uses(excerpt):
    codec, x = excerpt
    before = x.copy()
    controls, query = masks(x)
    y, pos = expand(x, controls["both"])
    assert len(pos) == len(x)
    assert len(y) == len(x) + 32
    assert np.array_equal(before, x)
    assert x[:, sc.COUNT].sum() == y[:, sc.COUNT].sum()
    assert np.array_equal(y[pos[query], :5], x[query, :5])
    verify(y, codec)
    i = pos[np.flatnonzero(query)[0]]
    origin = y[i, sc.LINK]
    assert y[origin, sc.MEASURE] == 16 and y[origin, sc.A] == 2
    assert list(y[origin + 1 : origin + 3, sc.LINK]) == [origin, origin]
    assert np.array_equal(codec.decode(y, partial=True), codec.decode(x, partial=True))
    assert np.array_equal(expand(x, np.zeros(len(x), bool))[0], x)
    with pytest.raises(ValueError):
        expand(x, x[:, sc.KIND] == sc.NOTE)


def test_no_future_information_changes_first_forecast(excerpt):
    codec, raw = excerpt
    controls, query = masks(raw)
    labels = [r[0] for r in versions(raw, codec, controls)]
    assert tuple(labels) == MODES
    torch.manual_seed(61)
    net = ScoreModel(len(codec.meters) - 1, 512, 64, 1).eval()
    clean = trial(net, codec, raw)
    assert clean["lengths"]["position"] == clean["lengths"]["original"]
    assert clean["lengths"]["both"] - clean["lengths"]["original"] == 32
    assert clean["first"] == 1
    rows = raw.copy()
    i = np.flatnonzero(query)[1]
    rows[i + 1, sc.B] += 1
    changed = trial(net, codec, rows)
    for key in MODES:
        assert (
            clean["predictions"][key]["first"] == changed["predictions"][key]["first"]
        )
    assert clean["predictions"] != changed["predictions"]


def test_training_rewrite_preserves_every_original_target(excerpt):
    codec, raw = excerpt
    before = raw.copy()
    alt, trace = ex.variant(raw, len(raw) + 16, 43)
    assert trace == {"spans": 1, "references": 8, "input_notes": 16}
    assert np.array_equal(before, raw)
    assert np.array_equal(ex.variant(raw, 512, 43)[0], alt)
    assert ex.variant(raw, len(raw) + 15, 43) == (None, {"overflow": 1})
    assert ex.variant(raw[:20], 512, 43) == (None, {"empty": 1})
    changed = alt[:, -1] > 0
    assert set(alt[changed, sc.A]) == {2}
    start = int(alt[changed, sc.MEASURE].min())
    assert 5 <= start <= 9
    assert list(alt[changed, sc.MEASURE]) == list(range(start, start + 8))
    data = alt[:, : sc.COLUMNS]
    verify(data, codec)
    assert np.array_equal(
        codec.decode(raw, partial=True), codec.decode(data, partial=True)
    )
    torch.manual_seed(18)
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 1)
    batch = torch.tensor(alt[None], dtype=torch.long)
    idx = np.flatnonzero(~(alt[:, -1] < 0))[1:] - 1
    original = torch.tensor(raw[None, 1:], dtype=torch.long)
    targets = ex.targets(batch)
    assert torch.equal(targets[:, idx, :5], original[:, :, :5])
    assert targets[:, alt[1:, -1] < 0].count_nonzero() == 0
    assert torch.equal(torch.tensor(alt), batch[0])
    # Score the hidden states *before* each original event directly, with
    # the untouched recording as labels. This also catches an off-by-one.
    h = model.hidden(batch[:, :-1, : sc.COLUMNS])
    expected = sum(model.losses(h[:, idx], original))
    actual = ex.loss(model, batch)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(model.event_head.weight.grad).all()


def test_unmodified_rows_have_identical_loss_with_padding(excerpt):
    codec, raw = excerpt
    x = torch.tensor(raw, dtype=torch.long)
    batch = torch.nn.utils.rnn.pad_sequence([x, x[:40]], batch_first=True)
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 1).eval()
    tagged = torch.nn.functional.pad(batch, (0, 1))
    torch.testing.assert_close(ex.loss(model, tagged), model(batch)[0], atol=0, rtol=0)


def test_repeat_paths_cover_real_endpoints_and_interaction(excerpt):
    codec, raw = excerpt
    torch.manual_seed(29)
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 1).eval()
    old = trial(model, codec, raw)
    preds = repeat_path.trial(model, codec, raw)
    assert len(preds) == 8
    for bit, expected in ((7, "original"), (0, "pitched")):
        assert preds[repeat_path.name(bit)] == pytest.approx(
            old["predictions"][expected]["first"], abs=1e-5
        )
    for field in ("reuse", "distant", "bits"):
        effects = repeat_path.credit(preds, field)
        total = preds["lag+pool+short"][field] - preds["written"][field]
        assert sum(effects.values()) == pytest.approx(total)
    joint = {repeat_path.name(i): {"p": float(i & 3 == 3)} for i in range(8)}
    assert repeat_path.credit(joint, "p") == pytest.approx(
        {"lag": 0.5, "pool": 0.5, "short": 0.0}
    )


def test_a_written_copy_counts_when_every_attack_agrees():
    old = {((1, 3, 5, 1), (2, 11, 2, 4))}
    patterns = sounding.patterns(old)
    rows = [[sc.NOTE, *r] for r in next(iter(old))]
    stop = [[sc.BAR, 1, 0, 0, 0]]
    assert sounding.outcome(rows + stop, old, *patterns) == (1, 1)
    assert sounding.outcome(rows[:1] + stop, old, *patterns) == (0, 0)
    rows[-1][-1] += 1
    assert sounding.outcome(rows + stop, old, *patterns) == (0, 1)
    rows[-1][sc.B] -= 1
    assert sounding.outcome(rows, old, *patterns) == (0, 0)
    e = sounding.estimate(0.4, [(1, 1), (0, 1), (0, 0), (0, 0)])
    assert e["exact"] == pytest.approx(0.55)
    assert e["attacks"] == pytest.approx(0.7)


def test_shared_suffix_cache_and_given_new_resampling(excerpt):
    codec, raw = excerpt
    torch.manual_seed(29)
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 1).eval()
    prior = trial(model, codec, raw)
    row = sounding.trial(model, codec, raw, prior, [21, 21, 32])
    assert row["candidates"] == 1
    for k in ("original", "pitched"):
        assert row[k]["sign"] <= row[k]["exact"] <= row[k]["attacks"] <= 1
    # Force the same deterministic pitch and fields every time. Verify
    # successful multi-token matches after repeated cache truncations.
    prefix = raw[: np.flatnonzero(masks(raw)[1])[0]]

    def fixed(self):
        state = self.state
        hidden, self.cache = model.step(state.rows[-1], self.cache)
        full = model.hidden(torch.tensor([state.rows], dtype=torch.long))[0, -1]
        torch.testing.assert_close(hidden, full, atol=1e-5, rtol=1e-4)
        if not state.position:
            return state.push(sc.NOTE, 1, 3, 5, 1)
        if state.pitch == 3:
            return state.push(sc.NOTE, 1, 11, 2, 4)
        return state.push(sc.BAR, 1)

    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(sounding.ScoreSampler, "advance", fixed)
        _, outcomes = sounding.given_new(model, codec, prefix, 2, [1, 2, 3])
        assert outcomes == [(1, 1)] * 3
