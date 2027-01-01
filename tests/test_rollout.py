"""Fixed-arrangement and free suffixes share the exact same prefix."""

import json

import numpy as np
import pytest
import torch

from experiments.rollout import (
    MODES,
    bounds,
    branch,
    exclusions,
    resample_profile,
    score,
    summarize,
)
from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy


def test_replication_excludes_openings_and_augmented_matches(tmp_path):
    cache, old, screen = [
        tmp_path / f for f in ("cache.npz", "result.json", "screen.json")
    ]
    np.savez(cache, source_sha256="music", validation_lengths=[1, 2, 3])
    old.write_text(json.dumps({"manifest": {"cache": "a"}, "songs": {"1": {}}}))
    audit = {
        "split": "validation",
        "corpus": "music",
        "songs": 3,
        "potential_songs": [1, 2],
    }
    screen.write_text(json.dumps(audit))
    assert exclusions(cache, "a", None, None) == set()
    assert exclusions(cache, "a", old, screen) == {"1", "2"}
    with pytest.raises(ValueError, match="another cache"):
        exclusions(cache, "b", old, screen)
    for k, v in (("split", "test"), ("corpus", "other"), ("songs", 2)):
        screen.write_text(json.dumps({**audit, k: v}))
        with pytest.raises(ValueError, match="validation screen"):
            exclusions(cache, "a", old, screen)


@torch.inference_mode()
def test_supply_only_chosen_roles_preserving_all_entrances():
    from experiments import section_cues as cue

    torch.manual_seed(311)
    codec, rows = song(False)
    model = ScoreModel(len(codec.meters) - 1, 512, 64, 2).eval()
    (where,) = bounds(rows, 4, 6)
    at, end = where
    raw = rows[:end]
    assert cue.clip_indices(raw, 4, 6) == at
    expected = raw[raw[:, sc.KIND] == sc.TRACK, sc.B]
    policy = Policy()
    trial = {}
    for mode in cue.MODES:
        counts = {}
        if mode in ("notes", "recorded"):
            x = branch(model, codec, rows, at, end, mode, 743, policy)
        else:
            x, counts = cue.generate(model, codec, raw, at, mode, 743, policy)
            if mode == "choices":
                regular = branch(model, codec, rows, at, end, mode, 743, policy)
                np.testing.assert_array_equal(x, regular)
            mult = {"drums": 1, "first": 1, "choices": 0, "both": 2}
            assert counts["supplied"] == 6 * mult[mode]
        assert cue.aligned(raw, x, at)
        roles = cue.roles(x, 4)
        assert all(m.sum() == 6 for m in roles.values())
        for role in ("drums", "first"):
            if mode in (role, "both"):
                lags = x[x[:, sc.KIND] == sc.TRACK, sc.B]
                np.testing.assert_array_equal(lags[roles[role]], expected[roles[role]])
        trial[mode] = {**cue.measure(model, codec, x, raw, at, policy), **counts}
    out = cue.summarize({"s": trial})
    assert out["paired"] == 1 and out["later"]["parts"] == 6
    assert out["later"]["both"]["vs_choices"]["far_mass"]["n"] == 1
    changed = raw.copy()
    changed[at, sc.A] += 1
    with pytest.raises(ValueError, match="entrances"):
        cue.aligned(changed, raw, at)
    assert not cue.aligned(raw, raw[:-1], at)


def test_resolving_a_supplied_choice_uses_the_same_generated_part():
    from experiments.section_cues import Supplied

    codec, _ = song(False)
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 2).eval()
    decoder = Supplied(model, codec, 37, Policy())
    decoder.fixed_roles = {"first"}
    decoder.header = (sc.TRACK, 2, sc.NEW + 8)
    decoder.supplied = decoder.remapped = 0
    decoder.fixed = False
    s = decoder.state
    s.bar = 10
    s.meter = 1
    s.history = {(2, 2, 1): 10, (5, 2, 1): 10}
    options = [sc.NEW, sc.NEW + 5]
    assert (
        decoder.draw(torch.ones(129), options, kind=sc.TRACK, field=sc.B, program=2)
        == sc.NEW + 5
    )
    assert decoder.supplied == decoder.remapped == 1
    del s.history[2, 2, 1]
    with pytest.raises(ValueError, match="equivalent"):
        decoder.draw(torch.ones(129), options, kind=sc.TRACK, field=sc.B, program=2)


def song(combined):
    v = tokenizer().vocab
    codec = (ol.OutlineCodec if combined else sc.ScoreCodec)(v, profile=combined)
    rows = []
    for i in range(10):
        for name in ("Bar_None", "TimeSig_4/4"):
            rows.append([v[name]] + [0] * 5)
        for pg, pitch in [
            (-1, "PitchDrum_40"),
            (0, f"Pitch_{60 + i % 3}"),
            (31, f"Pitch_{42 + i % 5}"),
        ]:
            rows.append(
                [
                    v[k]
                    for k in (
                        "MASK_None",
                        "Position_0",
                        f"Program_{pg}",
                        pitch,
                        "Velocity_63",
                        "Duration_0.2.4",
                    )
                ]
            )
    (raw,) = codec.windows(np.array(rows, dtype=np.int16))
    return codec, raw


@pytest.mark.parametrize("combined", [False, True])
@torch.inference_mode()
def test_arranged_replay_and_reference_prediction(combined):
    torch.manual_seed(854)
    c, raw = song(combined)
    model = ScoreModel(
        len(c.meters) - 1,
        512,
        64,
        2,
        profile=combined,
        outline=combined,
        binding=combined,
        vertical=True,
        pointer=combined,
        rotary="pitch",
    ).eval()
    (indices,) = bounds(raw, 4, 6)
    at, stop = indices
    policy = Policy()
    a = {}
    for mode in MODES:
        x = branch(model, c, raw, at, stop, mode, 296, policy)
        np.testing.assert_array_equal(x[:at], raw[:at])
        assert x[-1, sc.MEASURE] == 10
        a[mode] = score(model, c, x, policy, 4, 6)
        assert a[mode]["complete"]
        if mode in ("notes", "choices"):
            n = 3 if mode == "notes" else 2

            def structure(y, n=n):
                return y[np.isin(y[:, sc.KIND], (sc.BAR, sc.TRACK)), :n]

            np.testing.assert_array_equal(structure(x), structure(raw[:stop]))
    assert a["notes"]["all"]["use"] == a["recorded"]["all"]["use"]
    assert a["choices"]["all"]["pitch_parts"] == 2
    assert a["choices"]["1-2"]["far"] == 0
    assert a["notes"]["all"]["mass"] != a["recorded"]["all"]["mass"]
    result = summarize({"one": a, "two": a}, 6)
    assert result["notes"]["all"]["use"]["vs_recorded"]["mean_change"] == 0
    assert result["free"]["complete"] == 2
    assert list(bounds(raw, 4, 7)) == []


def test_new_profile_depends_only_on_header_and_seed():
    codec, rows = song(True)
    model = ScoreModel(
        len(codec.meters) - 1, 128, 64, 2, profile=True, outline=True
    ).eval()
    a = resample_profile(model, codec, rows, 831, Policy())
    altered = rows.copy()
    altered[1, sc.B] = 1
    altered[2:] = 0
    b = resample_profile(model, codec, altered, 831, Policy())
    assert a[1, sc.B] == b[1, sc.B] > 0
    np.testing.assert_array_equal(a[2:], rows[2:])
