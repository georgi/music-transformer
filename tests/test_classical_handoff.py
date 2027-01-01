"""A short score where two identical bars lead to different music."""

import json
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.classical_aliases import count, example
from experiments.classical_alignment import ReferenceHistory, align
from experiments.classical_build import codec, pack
from experiments.classical_contexts import summarize
from experiments.classical_curves import build
from experiments.classical_evaluate import ENSEMBLES, ensemble_prefix, generate
from experiments.classical_examples import shifted_example
from experiments.classical_handoff import agreement, bars, intervene, relabel
from experiments.classical_maps import passage
from experiments.classical_maps import summarize as summarize_maps
from experiments.classical_openings import statistics
from experiments.classical_relabel import first_part_root
from experiments.score_panel import verify
from src import classical as cl
from src import score_codec as sc
from src.score_model import ScoreModel


def test_attention_map_pairs_the_intervention_by_exact_rows():
    meta = {"group": "work", "rows_sha256": "same"}
    h = {
        **meta,
        "modes": {"full": {"bpn": 3.2}, "attention_16": {"bpn": 3.4}},
    }
    layer = {
        "distant": [0.6] * 8,
        "recent": [0.3] * 8,
        "header": [0.1] * 8,
        "self": [0.0] * 8,
        "peak": [0.45] * 8,
        "entropy_bits": [5.0] * 8,
    }
    a = {**meta, "meters": 4, "layers": [layer] * 8}
    row = passage(a, h)
    stats = summarize_maps([row, {**row, "hidden": 3.8}])
    assert len(stats) == 3 and stats[0]["hidden"] == 3.6
    assert stats[0]["heads"][0][5][7] == 0.6
    with pytest.raises(ValueError, match="Different passages"):
        passage(a, {**h, "rows_sha256": "different"})
    with pytest.raises(ValueError, match="meter queries"):
        passage({**a, "meters": 3}, h)
    layer["distant"][0] = 0.0
    with pytest.raises(ValueError, match="regions"):
        passage(a, h)


def synthetic(next_bar):
    # Bars 2, 6 and 16 match. The score names bar 6 but both paths are possible.
    block = list(range(1, 19))
    block[5] = block[15] = 2
    block[16] = next_bar
    events = [
        (96 * j, p, 39 + pitch + 12 * p, 3, 6, j, 0)
        for j, pitch in enumerate(block)
        for p in (1, 2)
    ]
    packed = pack([(4, 4)] * len(block), np.array(events))
    return next(codec().windows(packed))


def test_count_ambiguous_nearest_source_without_selecting_on_the_answer():
    forks = []
    for answer, label in [(3, "older_only"), (7, "recent"), (15, "neither")]:
        raw = synthetic(answer)
        result = defaultdict(Counter)
        count(raw, result)
        for group in ("first_part", "full_bar"):
            assert (
                result[group]["fork"]
                == result[group]["distant"]
                == result[group][label]
                == 1
            )
        decision = example(raw)
        assert decision is not None
        pos, target, distance, near, far = decision
        assert (raw[pos, sc.MEASURE], raw[target, sc.MEASURE], distance) == (16, 17, 14)
        assert (raw[near, sc.MEASURE], raw[far, sc.MEASURE]) == (7, 3)
        forks.append(decision)
    assert forks[0] == forks[1] == forks[2]


def test_relabel_only_changes_the_lag_field():
    c = codec()
    original = synthetic(3)
    assert first_part_root(original) == 2
    changed, indices = relabel(original, c, bar=16, source=2)
    assert len(indices) == 2
    assert (original[indices, sc.B] == sc.NEW + 10).all()
    assert (changed[indices, sc.B] == sc.NEW + 14).all()
    assert np.array_equal(c.decode(original), c.decode(changed))
    assert np.count_nonzero(original != changed) == 2
    for bar, src in [(16, 7), (15, 2), (16, 16), (16, 0)]:
        with pytest.raises(ValueError):
            relabel(original, c, bar=bar, source=src)
    with pytest.raises(ValueError):
        bars(c.decode(original), c)
    with pytest.raises(ValueError):
        agreement([1] * 32, [2] * 32)


def test_input_relabeling_is_online_and_preserves_every_note():
    c = codec()
    x = synthetic(7)
    original = x.copy()
    y = align(x)
    assert np.array_equal(x, original)
    changed = np.flatnonzero((y != x).any(1))
    assert len(changed) == 2 and (x[changed, sc.MEASURE] == 16).all()
    assert (y[changed, sc.B] == sc.NEW + 14).all()
    assert np.array_equal(c.decode(x), c.decode(y))
    history = ReferenceHistory()
    z = np.array([history.consume(i, r) for i, r in enumerate(x.tolist())])
    assert np.array_equal(y, z)
    for i in range(len(x)):
        assert np.array_equal(y[:i], align(x[:i]))
    with pytest.raises(ValueError):
        align(y)


def test_input_relabeling_prefers_the_longer_match_to_the_oldest_copy():
    c = codec()

    # 7 -> 8 -> 9 matches the second (4 -> 5 -> 6) pattern, whereas
    # changing just bar 7 removes that evidence.
    def sequence(extra):
        pitches = [41, 50, 45, 43, 50, 48, extra, 50, 40]
        notes = np.array([(96 * i, 1, p, 3, 6, i, 0) for i, p in enumerate(pitches)])
        score = next(c.windows(pack([(4, 4)] * 9, notes)))
        return (
            int(
                align(score)[
                    (score[:, sc.MEASURE] == 8) & (score[:, sc.KIND] == sc.TRACK), sc.B
                ][0]
            )
            - sc.NEW
        )

    assert sequence(43) == 3
    assert sequence(46) == 6


@pytest.mark.parametrize("backbone", ["llama", "qwen3"])
def test_first_part_probability_and_cache_intervention(backbone):
    c = codec()
    a, b = synthetic(7), synthetic(3)
    model = ScoreModel(
        len(cl.METERS),
        context=256,
        layers=1,
        width=128,
        positions=cl.POSITIONS,
        backbone=backbone,
    ).eval()
    result = intervene(model, a, b, c)
    assert result["lags"] == {"generated": [10, 10], "score": [14, 14]}
    alias = result["alias"]
    assert alias["original_lags"] == [10, 10] and alias["new_lag"] == 14
    assert alias["probabilities"]["original"] == pytest.approx(
        result["first"], abs=2e-6
    )
    for p in [
        result["first"],
        *result["second"].values(),
        *alias["probabilities"].values(),
    ]:
        assert sum(p.values()) == pytest.approx(1.0)
        assert set(p) >= {"0", "10", "14"}
        assert "11" not in p  # bar 6's part was heard again in bar 16
    with pytest.raises(ValueError):
        intervene(model, a, a, c)


def test_paired_plot_uses_common_steps_and_checks_denominators(tmp_path):
    with pytest.raises(ValueError):
        build(tmp_path)
    for model in ["score-v1", "qwen3-v1"]:
        folder = tmp_path / model
        folder.mkdir()
        entries = [
            {
                "step": i,
                "full": True,
                "validation_loss": 4.0,
                "validation_notes": 227273,
            }
            for i in ([250, 500] if model == "score-v1" else [250])
        ]
        (folder / "metrics.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in entries)
        )
    build(tmp_path)
    html = (tmp_path / "qwen3-curves.html").read_text()
    assert '"37": [[250, 4.0, 4.0]]' in html and "__DATA__" not in html
    entries[0]["validation_notes"] -= 1
    (folder / "metrics.jsonl").write_text(json.dumps(entries[0]) + "\n")
    with pytest.raises(ValueError):
        build(tmp_path)


def test_reading_matching_histories_separates_recent_cues_and_validates_pairs():
    a = np.array([[0, 1, 0.3, 1.0, 2], [1, 0, 0.7, 1.0, 3], [0, 0, 0.1, 1.0, 2]])
    b = a.copy()
    b[:, 2] += 0.1
    data = {
        name: SimpleNamespace(rows=[x], groups=[1, 1, 2])
        for name, x in [("qwen3", b), ("baseline", a)]
    }
    out = summarize(data)
    assert out["no_cue"]["choices"] == 2 and out["cue"]["choices"] == 1
    assert out["no_cue"]["actual"][0] == 0.5
    assert out["all"]["paired"] == pytest.approx([0.1] * 3)
    b[1, 4] += 1
    with pytest.raises(ValueError):
        summarize(data)


def test_opening_returns_must_cross_the_handoff_and_retain_the_instrument():
    def music(*parts):
        line = [60, 64, 62, 69, 67, 65, 66, 68]
        notes = []
        for b, p, offset in parts:
            for i, n in enumerate(line):
                notes.append((96 * b + 12 * i, p, n + offset, 3, 6, b, 12 * i))
        return statistics(pack([(4, 4)] * 32, np.array(notes)), codec())

    piano = music((0, 0, 0), (16, 0, 5))
    assert (piano["return"], piano["non_piano"], piano["shifted"]) == (1, 0, 1)
    voice = music((0, 4, 0), (16, 4, 0))
    assert (voice["return"], voice["non_piano"], voice["shifted"]) == (1, 1, 0)
    assert not music((0, 0, 0), (4, 0, 5), (16, 0, 0))["shifted"]
    assert not music((0, 0, 0), (16, 4, 0))["return"]
    assert not music((0, 0, 0), (8, 0, 0))["return"]
    assert not music((15, 0, 0), (16, 0, 0))["return"]
    assert not music((16, 0, 0), (24, 0, 0))["return"]
    assert (
        music(*[(i, 0, i % 4) for i in [0, 1, 2, 3, 16, 17, 18, 19]])["four_bars"] == 1
    )


def test_listening_example_preserves_attack_times_and_identifies_an_octave():
    melody = [64, 62, 61, 62, 64, 62, 64, 65]
    packed = pack(
        [(4, 4)] * 24,
        np.array(
            [
                (b * 96 + 12 * i, 1, pitch + jump, 3, 6, b, 12 * i)
                for b, jump in [(4, 0), (17, 12)]
                for i, pitch in enumerate(melody)
            ]
        ),
    )
    info = shifted_example(packed, codec())
    assert (info["source"], info["target"], info["shift"]) == (5, 18, 12)
    assert info["from"] == melody
    assert info["to"] == [x + 12 for x in melody]
    assert info["spacing"] == [12] * 7
    assert info["times"][0] < info["handoff"] < info["times"][1]


@pytest.mark.parametrize("name", ENSEMBLES)
def test_ensemble_prompt_is_a_legal_header_without_music(name):
    c = codec()
    prefix = ensemble_prefix(c, 48, name, "3/4")
    verify(prefix, c)
    declared = prefix[prefix[:, sc.KIND] == sc.DECLARE, sc.A]
    assert tuple(cl.SLOTS[p - 2][1] for p in declared) == ENSEMBLES[name]
    assert prefix[-1, sc.KIND] == sc.BAR and prefix[-1, sc.MEASURE] == 1
    assert c.limits[prefix[-1, sc.A]] == 3 * cl.TPQ
    assert not (prefix[:, sc.KIND] == sc.NOTE).any()
    for length, ensemble, meter in [
        (None, name, "4/4"),
        (257, name, "4/4"),
        (2, name, "33/4"),
        (2, "unknown", "4/4"),
    ]:
        with pytest.raises(ValueError):
            ensemble_prefix(c, length, ensemble, meter)


def test_qwen_ensemble_generation_exports_only_requested_instruments(tmp_path):
    c = codec()
    model = ScoreModel(
        len(cl.METERS),
        context=160,
        layers=1,
        width=64,
        positions=cl.POSITIONS,
        backbone="qwen3",
    ).eval()
    options = {
        "index": (set(), None),
        "ensemble": "string-quartet",
        "first_meter": "3/4",
    }
    result = generate(
        model, c, None, tmp_path, [23, 24], 4, 0.95, "cpu", None, **options
    )
    assert result["ensemble"] == "string-quartet" and result["first_meter"] == "3/4"
    prefix = ensemble_prefix(c, 4, "string-quartet", "3/4")
    for entry in result["outputs"]:
        with np.load(
            tmp_path / f"sample-{entry['seed']}.npz", allow_pickle=False
        ) as data:
            rows = data["score"]
        assert np.array_equal(rows[: len(prefix)], prefix)
        assert set(entry["parts"]) <= set(ENSEMBLES["string-quartet"])
        assert entry["notes"] > 0
