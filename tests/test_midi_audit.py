"""Small deterministic MIDI fixtures. None of the large archives is needed."""

import io
import struct
import tarfile

import numpy as np
import pytest
from symusic import Score

from experiments import midi_audit as audit
from experiments import midi_distributions as population
from experiments import midi_explorer as explorer
from experiments import midi_grid as grid
from experiments import midi_raw as raw
from experiments import midi_replay as replay
from experiments import midi_report as report
from src.music_corpus import tokenizer
from src.score_codec import ScoreCodec


def smf(*tracks, tpq=120):
    header = b"MThd" + struct.pack(">IHHH", 6, int(len(tracks) > 1), len(tracks), tpq)
    body = bytearray()
    for data in tracks:
        b = bytes.fromhex(data) + b"\x00\xff\x2f\x00"
        body.extend(b"MTrk" + struct.pack(">I", len(b)) + b)
    return header + body


@pytest.fixture(scope="module")
def reader():
    with raw.compiled_reader() as lib:
        yield raw.Reader(lib)


def test_played_changes_ignore_setup_repeats_silent_switches_and_drum_kits(reader):
    blob = smf(
        "00 c0 02 00 c0 02 00 90 3c 60 08 3c 00 01 c0 07 00 02 "
        "00 90 3f 50 05 3f 00 00 c0 18 08 90 44 60 18 44 00 "
        "00 c9 12 00 99 24 7f 01 24 00 00 c9 30 00 99 24 7f 01 24 00",
        "00 c0 10 00 90 41 70 0a 41 00",
    )
    x = reader.scan(blob)
    assert x["status"] == "ok"
    assert x["program_events"] == 8 and x["initial_programs"] == 3
    assert x["repeated_programs"] == 1 and x["drum_program_events"] == 2
    assert x["played_changes"] == x["family_changes"] == x["short_runs"] == 1
    assert x["note_ons"] == 6 and x["drum_ons"] == 2
    assert x["melodic_channels"] == 2 and x["programs_used"] == 3
    assert x["unpaired_ons"] == x["extra_offs"] == 0


def test_running_status_after_meta_is_reported(reader):
    x = reader.scan(smf("00 90 3c 40 02 ff 01 01 41 02 3c 00"))
    assert x["resumed_status"] == 1 and x["unpaired_ons"] == 0
    assert reader.scan(smf("00 3c 50")) == {"status": "no_running_status"}


def test_malformed_tracks_do_not_reuse_prior_measurements(reader):
    valid = smf("00 90 3c 40 0a 3c 00")
    assert reader.scan(valid)["note_ons"] == 1
    for i in range(len(valid)):
        row = reader.scan(valid[:i])
        assert row["status"] != "ok" and "note_ons" not in row
    assert reader.scan(smf("ff ff ff ff 07 80 20 01"))["status"] == "bad_vlq"
    assert reader.scan(smf("00 90 3c ff"))["status"] == "bad_data"
    assert reader.scan(smf("", tpq=0))["status"] == "unsupported_division"
    assert reader.scan(valid)["note_ons"] == 1


def test_mute_bend_pedal_and_unpaired_notes(reader):
    row = reader.scan(
        smf(
            "00 b0 07 00 00 40 7f 00 e0 00 41 00 90 3c 60 "
            "10 b0 07 64 00 40 00 00 e0 00 40 00 90 3d 30 08 3d 00"
        )
    )
    assert row["pedaled_ons"] == row["bent_ons"] == row["muted_ons"] == 1
    assert row["unpaired_ons"] == 1 and row["note_ons"] == 2


def test_pitch_limits_and_preexisting_duplicates_match_parser(reader):
    blob = smf(
        "00 90 14 60 00 15 60 00 6d 60 00 6e 60 1e 14 00 00 15 00 00 6d 00 00 6e 00",
        "00 90 15 60 1e 15 00",
        "00 99 1a 30 00 1b 30 00 58 30 00 59 30 1e 1a 00 00 1b 00 00 58 00 00 59 00",
    )
    r = reader.scan(blob)
    p = raw.parsed_metrics(blob)
    assert r["note_ons"] == p["parsed_notes"] == 9
    assert r["pitched_oob"] == r["drum_oob"] == 2 and p["parsed_oob"] == 4
    assert r["same_tick_duplicates"] == p["parsed_duplicates"] == 1
    assert p["merged_tracks"] == 1
    tok = tokenizer()
    ids = np.asarray(tok(Score.from_midi(blob)).ids, dtype=np.uint16)
    row, hist = audit.score_metrics(ids, ScoreCodec(tok.vocab), 8192)
    assert row["remi_notes"] == 5 and row["notes"] == 4
    assert row["collapsed"] == 1 and row["conflicts"] == 0
    assert hist["pitch"].sum() == hist["drum_pitch"].sum() == 2


def test_bin_boundaries_can_create_new_mergers_when_grid_is_doubled():
    score = Score.from_midi(smf("0c 90 3c 40 01 3c 00 05 3c 40 01 3c 00"))
    x = grid.grid_metrics(score)
    assert x["lost_4"] == 0
    assert x["new_8"] == x["lost_8"] == 1
    assert x["new_12"] == x["lost_12"] == 0
    assert grid.grid_metrics(Score.from_midi(smf("00 ff 58 04 06 03 18 08"))) is None


def test_grid_separates_original_duplicates_from_rounded_notes():
    blob = smf("00 90 3c 40 02 3c 00 06 3c 70 02 3c 00", "00 90 3c 40 02 3c 00")
    x = grid.grid_metrics(Score.from_midi(blob))
    assert x["same_tick"] == 1 and x["lost_4"] == 1 and x["lost_12"] == 0
    for steps in replay.GRIDS:
        tok, codec = replay.configuration(steps)
        ids = np.asarray(tok(Score.from_midi(blob)).ids, dtype=np.uint16)
        row, _ = audit.score_metrics(ids, codec, 8192)
        assert row["collapsed"] == x["same_tick"] + x[f"lost_{steps}"]
        assert row["conflicts"] == int(steps == 4)


def test_reference_and_silence_accounting():
    v = tokenizer().vocab
    bar = [v["Bar_None"], v["TimeSig_4/4"]]
    attack = [
        v[k]
        for k in [
            "Position_0",
            "Program_0",
            "Pitch_60",
            "Velocity_79",
            "Duration_1.0.4",
        ]
    ]
    ids = np.array((bar + attack) * 2 + bar * 530 + bar + attack, dtype=np.uint16)
    row, hist = audit.score_metrics(ids, ScoreCodec(v), 8192)
    assert row["windows"] == 2 and row["silent_windows"] == 1
    assert row["empty_run"] == 530 and row["bars"] == 533
    assert row["notes"] == 3 and row["direct"] == 2 and row["copied"] == 1
    assert hist["duration"].sum() == 3 and hist["direct_duration"].sum() == 2
    assert hist["velocity"].sum() == 3 and hist["direct_velocity"].sum() == 2
    assert hist["program"].sum() == 3 and hist["direct_program"].sum() == 2
    assert (
        row["targets"]
        == row["direct"]
        + row["tracks"]
        + row["declarations"]
        + row["bars"]
        - 256
        + 2 * row["windows"]
    )


def test_archive_scan_does_not_extract_links_or_non_midi(tmp_path):
    path = tmp_path / "archive.tar.gz"
    data = smf("00 c0 30")
    with tarfile.open(path, "w:gz") as t:
        for name in ("clean_midi/x.MID", "ignore.txt", "clean_midi/y.midi"):
            m = tarfile.TarInfo(name)
            m.size = len(data)
            t.addfile(m, io.BytesIO(data))
        link = tarfile.TarInfo("copy.mid")
        link.type = tarfile.SYMTYPE
        link.linkname = "clean_midi/x.MID"
        t.addfile(link)
    assert list(raw.midi_members(path, "clean", {"x.MID"})) == [
        ("x.MID", len(data), data)
    ]
    assert list(tmp_path.iterdir()) == [path]


def test_statistics_keep_missing_separate_from_zero_and_use_correct_denominators():
    x = population.ratio(np.array([1, 0, 1]), np.array([2, 1, 0]))
    assert np.isnan(x[-1])
    row = population.distribution("all", "training", "x", x)
    assert (row["n"], row["nonzero"], row["p50"]) == (2, 1, 0.25)
    d = {k: np.ones(3) for k in ("notes", "targets", "grid_added", "conflicts")}
    d["played_changes"] = x
    summary = explorer.bins(d, "played_changes", [0, 0.5, 1], np.ones(3, bool))
    assert summary["totals"][0] == 3
    assert [b[0] for b in summary["bins"]] == [1, 1, 0]
    assert all(
        default in cuts and cuts == sorted(set(cuts))
        for _, default, cuts, _ in explorer.METRICS.values()
    )


def test_review_does_not_use_message_count_as_a_filter():
    d = {
        k: np.zeros(3)
        for k in [
            "unpaired_share",
            "oob_share",
            "muted_share",
            "played_changes",
            "changes_per_1k",
            "family_changes",
            "small_programs",
            "programs",
            "grid_share",
            "conflict_share",
            "unsupported_meter",
            "empty_run",
        ]
    }
    d.update(
        {
            "program_events": np.array([3100, 100, 0]),
            "status": np.array(["ok"] * 3),
            "pitched": np.ones(3),
        }
    )
    for k in ("played_changes", "changes_per_1k", "family_changes"):
        d[k][1] = 100
    d["small_programs"][1] = 6
    d["grid_share"][2] = d["oob_share"][2] = 0.25
    f = report.flags(d)
    assert f["any_review"].tolist() == [False, True, True]
    assert f["import_review"].tolist() == [False, False, True]
    assert f["encoding_only"].tolist() == [False, True, False]


def test_matched_comparison_uses_only_same_source_and_excludes_other_flags():
    from experiments.midi_loss import comparisons, pairs

    d = {
        k: np.zeros(6)
        for k in (
            "unpaired_share",
            "oob_share",
            "muted_share",
            "played_changes",
            "changes_per_1k",
            "family_changes",
            "small_programs",
            "programs",
            "grid_share",
            "conflict_share",
            "unsupported_meter",
            "empty_run",
            "drum_share",
        )
    }
    d.update(
        {
            "program_events": np.array([100, 0, 1, 1, 1, 1]),
            "status": np.array(["ok"] * 6),
            "pitched": np.ones(6),
            "notes": np.array([500, 500, 500, 500, 630, 550]),
            "bars": np.full(6, 80),
            "source": np.array(["lmd-full", "clean", *(["lmd-full"] * 4)]),
            "digest": np.array(list("abcdef")),
        }
    )
    d["played_changes"][2] = 2
    d["oob_share"][3] = 0.15
    match = [r for r in pairs(d) if r["group"] == "messages_no_switch"]
    assert len(match) == 1 and match[0]["case"] == "a" and match[0]["control"] == "f"
    scores = {
        "a": {"bits": 1000, "notes": 500, "targets": 400},
        "f": {"bits": 550, "notes": 550, "targets": 220},
    }
    row = next(comparisons(match, scores))
    assert row["bpn_delta"] == 1 and row["bpt_delta"] == 0
    assert row["bpn_from_density"] == 1 and row["bpn_from_cost"] == 0
    scores["a"]["bits"] = 400
    row = next(comparisons(match, scores))
    assert row["bpn_delta"] == -0.2
    assert row["bpn_from_density"] == 0.7 and row["bpn_from_cost"] == -0.9


def test_program_probe_separates_program_from_position():
    import torch

    from experiments.midi_program_loss import PARTS, split_losses, summarize
    from src import score_codec as sc

    target = torch.tensor(
        [
            [
                [sc.PLAN, 1, 0, 0, 0],
                [sc.DECLARE, 2, 0, 0, 0],
                [sc.BAR, 1, 0, 0, 0],
                [sc.TRACK, 2, 1, 0, 0],
                [sc.NOTE, 2, 3, 1, 1],
                [sc.NOTE, 3, 4, 1, 2],
                [sc.EOS, 0, 0, 0, 0],
            ]
        ]
    )
    outputs = [(torch.zeros(1, 7, n), None) for n in (16, 8, 4, 2, 2)]
    values = split_losses(outputs, target)
    by_role = {part[0]: v for part, v in zip(PARTS, values, strict=True)}
    np.testing.assert_allclose(by_role["row_kind"], [28, 7])
    np.testing.assert_allclose(by_role["part_program"], [3, 1])
    np.testing.assert_allclose(by_role["declared_program"], [3, 1])
    np.testing.assert_allclose(by_role["note_position"], [6, 2])
    np.testing.assert_allclose(by_role["pitch"], [4, 2])
    np.testing.assert_allclose(values[:, 0].sum(), 56)
    control = values.copy()
    control[[i for i, part in enumerate(PARTS) if part[0] == "note_position"]] = 0
    pairs = [{"case": "a", "control": "b"}]
    rows = {r["role"]: r for r in summarize(pairs, {"a": values, "b": control})}
    assert rows["note_position"]["delta"] == pytest.approx(6 / 7, abs=1e-6)
    assert rows["note_position"]["control_bits_per_occurrence"] == ""
    assert rows["note_position"]["occurrence_pairs"] == 0
    assert rows["note_position"]["occurrence_delta"] == ""
    assert rows["part_program"]["delta"] == 0
    assert rows["part_program"]["occurrence_pairs"] == 1
    assert rows["part_program"]["occurrence_delta"] == 0


def test_paired_interval_is_reproducible_and_paired():
    a = np.arange(1, 31)
    assert report.bootstrap_delta(a, 2 * a) == [100, 100]
    assert report.bootstrap_delta(a, a[::-1], draws=150) == report.bootstrap_delta(
        a, a[::-1], draws=150
    )


def test_merge_priority_is_observable_and_not_controlled_by_track_order():
    from experiments.midi_choices import variants
    from experiments.midi_conflicts import conflicts

    # The short, quiet note shares an exact key with a loud quarter note.
    # A new attack after half a quarter makes the longer option overlap.
    short = "00 90 3c 11 1e 3c 00 1e 3c 40 1e 3c 00"
    loud = "00 90 3c 6e 78 3c 00"
    tok = tokenizer()
    codec = ScoreCodec(tok.vocab)
    for parts in ((short, loud), (loud, short)):
        ids = np.asarray(tok(Score.from_midi(smf(*parts))).ids, dtype=np.uint16)
        counts = conflicts(ids, codec)["pitched"]
        assert (
            counts["both"]
            == counts["keys_4x_longer"]
            == counts["keys_3_bins_louder"]
            == 1
        )
        packed = audit.cc.encode(ids, codec.vocab)
        results = {name: stats for name, _, stats in variants(packed, codec)}
        assert results["longest"]["new_overlaps"] == 1
        assert results["loudest"]["longer"] == 1
        assert results["bounded"]["changed"] == 0


def test_bounded_choice_uses_an_observed_pair_and_retains_percussion():
    from experiments.midi_choices import variants

    tok = tokenizer()
    codec = ScoreCodec(tok.vocab)
    a = "00 90 3c 11 00 99 24 11 1e 90 3c 00 00 99 24 00"
    b = "00 90 3c 6e 00 99 24 6e 78 90 3c 00 00 99 24 00"
    ids = np.asarray(tok(Score.from_midi(smf(a, b))).ids, dtype=np.uint16)
    packed = audit.cc.encode(ids, codec.vocab)
    base = codec.prepare(packed)
    _, rows, stats = next(variants(packed, codec, ("bounded",)))
    assert stats["notes"] == 2 and stats["changed"] == 1 and stats["longer"] == 1
    assert stats["louder"] == 1 and stats["new_overlaps"] == 0
    assert np.array_equal(rows[:, :4], base[:, :4])
    assert np.array_equal(rows[-1], base[-1])
    assert all(any(np.array_equal(row, old) for old in packed) for row in rows)


def test_disjoint_program_bins_exclude_missing_counts():
    d = {
        "source": np.full(5, "clean"),
        "program_events": np.array([0, 1, 100, 1000, np.nan]),
        "played_changes": np.array([0, 0, 50, 0, np.nan]),
        "programs": np.array([1, 1, 18, 3, 2]),
        "targets": np.arange(5) + 10,
    }
    rows = [row for row in report.program_counts(d) if row["source"] == "all"]
    assert sum(r["songs"] for r in rows) == 4
    assert sum(r["no_switch"] for r in rows) == 3
    assert sum(r["at_least_17_programs"] for r in rows) == 1
    assert sum(r["targets"] for r in rows) == 46
    assert rows[-1]["songs"] == 1


def test_playback_control_detects_explicit_velocity_gain_in_both_orders(monkeypatch):
    from experiments import midi_playback as audio

    monkeypatch.setattr(audio, "RATE", 32)

    class Player:
        def __init__(self, linear):
            self.linear = linear

        def render(self, score):
            result = np.zeros((2, 32 * 30))
            for track in score.tracks:
                for n in track.notes:
                    start = round(n.time * 16 / score.tpq)
                    result[:, start : start + 8] += (
                        n.velocity / 127 if self.linear else 1
                    )
            return result

    score = Score.from_midi(smf("00 90 40 6e 78 40 00"))
    for reverse in [True, False]:
        assert audio.probe(Player(False), score, 0, reverse) == (0.0, 0.0)
        gain, check = audio.probe(Player(True), score, 0, reverse)
        assert np.isclose(gain, 20 * np.log10(127 / 15)) and check == 0
        assert audio.probe(Player(True), score, 10, reverse) is None


def test_audition_pair_changes_only_attributes(tmp_path):
    from experiments.midi_choices import variants
    from experiments.midi_examples import write_comparison

    tok = tokenizer()
    codec = ScoreCodec(tok.vocab)
    source = Score.from_midi(
        smf("00 c0 3e 00 90 40 0a 3c 40 00", "00 c0 3e 00 90 40 5a 3c 40 00")
    )
    packed = audit.cc.encode(np.asarray(tok(source).ids, dtype=np.uint16), tok.vocab)
    _, new, _ = next(variants(packed, codec, ("bounded",)))
    destination = tmp_path / "pair.mid"
    write_comparison(tok, codec.prepare(packed), new, destination)
    score = Score(destination)
    assert score.tpq == 480
    notes = score.tracks[0].notes
    assert [n.pitch for n in notes] == [64, 64]
    assert [n.time for n in notes] == [0, 4800]
    assert [n.velocity for n in notes] == [15, 95]
