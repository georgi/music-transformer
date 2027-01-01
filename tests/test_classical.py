"""Small score fixtures for the classical-only pretraining path."""

import json
from collections import defaultdict
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import torch
from symusic import Score

from experiments import classical_build as build
from experiments import classical_dataset as dataset
from experiments import openscore as xml
from experiments.colab import plan
from experiments.score_panel import verify
from src import classical as cl
from src import compound_codec as cc
from src import score_codec as sc
from src import score_train as st
from src.music_corpus import LAKH_SHA
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def voices():
    return ET.fromstring("""<score-partwise>
    <part-list>
    <score-part id="A"><part-name>Violin 1</part-name><midi-instrument><midi-program>41</midi-program></midi-instrument></score-part>
    <score-part id="B"><part-name>Violin 2</part-name><midi-instrument><midi-program>41</midi-program></midi-instrument></score-part>
    </part-list>
    <part id="A"><measure number="1"/></part>
    <part id="B"><measure number="1"/></part>
    </score-partwise>""")


def test_separate_same_patch_and_preserve_unison():
    players = xml.parts(voices(), "StringQuartets")
    x = np.array([[0, slot, 65, 4, 11, 0, 0] for slot, _ in players])
    c = build.codec()
    packed = build.pack([(2, 2)], x)
    w = next(c.windows(packed))
    assert len(set(x[:, 1])) == 2 and w[:, sc.COUNT].sum() == 2
    verify(w, c)
    assert c.limits[w[w[:, sc.KIND] == sc.BAR][0, sc.A]] == 96
    restored = Score.from_midi(cl.midi(c.decode(w), c).dumps_midi())
    assert [
        (t.program, t.notes[0].pitch, t.notes[0].duration) for t in restored.tracks
    ] == [(40, 65, 240)] * 2
    assert (
        restored.time_signatures[0].numerator,
        restored.time_signatures[0].denominator,
    ) == (2, 2)


def test_voice_and_oboe_have_independent_meaning():
    root = voices()
    for i, entry in enumerate(root.findall("part-list/score-part")):
        entry.find("part-name").text = "Voice" if i == 0 else "Oboe"
        entry.find("midi-instrument/midi-program").text = "69"
    assert [cl.SLOTS[s][0] for s, _ in xml.parts(root, "Lieder")] == [53, 68]


def test_musicxml_polyphony_ties_pickup_and_transposition():
    bars = ET.fromstring("""<part>
     <measure number="0">
      <attributes><divisions>12</divisions><time><beats>2</beats><beat-type>2</beat-type></time>
      <transpose><chromatic>-2</chromatic></transpose></attributes>
      <direction><sound dynamics="80"/></direction>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>12</duration><tie type="start"/></note>
     </measure>
     <measure number="1">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>6</duration><tie type="stop"/></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>6</duration></note>
      <note><pitch><step>E</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration></note>
      <backup><duration>10</duration></backup>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>48</duration></note>
     </measure>
     </part>""")
    stats = defaultdict(int)
    aligned = xml.align([(5, list(bars))], 0, 2, stats)
    meters, events = xml.perform(aligned, [0, 1], stats)
    assert meters == [(2, 2)] * 2 and stats["tied"] == 1
    assert events[0][:5] == [72, 5, 60, 72, 36]
    assert sorted((e[0], e[2], e[4]) for e in events[1:]) == [
        (96, 57, 96),
        (96, 65, 12),
        (108, 61, 8),
    ]


def test_repeats_skip_first_ending_on_return():
    bars = ET.fromstring("""<part>
    <measure/><measure><barline><repeat direction="forward"/></barline></measure>
    <measure/>
    <measure><barline><ending type="start" number="1"/></barline><barline><repeat direction="backward"/></barline></measure>
    <measure><barline><ending type="start" number="2"/></barline></measure></part>""")
    assert xml.repeat_order(bars) == [0, 1, 2, 3, 1, 2, 4]
    bars[3].find("barline/repeat").set("times", "4")
    with pytest.raises(xml.Exclude, match="complex_repeats"):
        xml.repeat_order(bars)


def test_late_position_in_9_4_and_reference():
    c = build.codec()
    p = build.pack(
        [(9, 4)] * 2, np.array([[215 + 216 * i, 3, 75, 3, 0, i, 215] for i in range(2)])
    )
    rows = next(c.windows(p))
    assert rows[:, sc.COUNT].sum() == 2 and (rows[:, sc.KIND] == sc.NOTE).sum() == 1
    verify(rows, c)
    np.testing.assert_array_equal(p, c.decode(rows))
    net = ScoreModel(
        meters=len(cl.METERS), positions=cl.POSITIONS, width=32, layers=1, context=128
    )
    loss, notes = net(torch.from_numpy(rows).long()[None])
    assert notes == 2 and torch.isfinite(loss) and loss / notes < 100
    assert not net.a_invalid[sc.NOTE, 215] and net.a_invalid[sc.NOTE, 216]
    state = ScoreState(c)
    assert list(state.options_a(sc.DECLARE)) == list(range(2, len(cl.SLOTS) + 2))
    broken = rows.copy()
    broken[2, sc.A] = sc.DRUM
    with pytest.raises(ValueError):
        c.decode(broken)


def test_unison_priority_and_overlap():
    data = []
    for i in range(100):
        data.append([i * 12, 0, 60, 60, 12, i // 8, i % 8 * 12])
    data.append([0, 0, 60, 98, 36, 0, 0])
    x = build.normalize(data, defaultdict(int))
    assert len(x) == 100
    assert cl.VELOCITIES[x[0, 3]] == 96 and cl.DURATIONS[x[0, 4]] == 12


def test_distinct_works_are_grouped_without_leakage():
    rows = [
        {
            "source": "Lieder",
            "group": str(i),
            "work": str(i),
            "file": str(i),
            "digest": str(i),
            "notes": 300,
            "targets": 400,
            "windows": 1,
        }
        for i in range(60)
    ]
    dataset.partition(rows)
    dataset.verify(rows, {})
    a, b = [next(r for r in rows if r["split"] == k) for k in ("train", "test")]
    with pytest.raises(ValueError, match="Phrase"):
        dataset.verify(rows, {"x": [a["digest"], b["digest"]]})
    b["work"] = a["work"]
    with pytest.raises(ValueError, match="composition"):
        dataset.verify(rows, {})


def test_phrase_matches_transposed_reorchestration():
    notes = np.array(
        [[i * 12, 5, 45 + i % 12, 3, 11, i // 8, i % 8 * 12] for i in range(96)]
    )
    a = dataset.fingerprints(build.pack([(4, 4)] * 12, notes))
    notes[:, 1] += 2
    notes[:, 2] += 4
    notes[:, 3] += 1
    assert a[1] and a == dataset.fingerprints(build.pack([(4, 4)] * 12, notes))


def test_guard_against_mixed_data(tmp_path):
    p = tmp_path / "mistake.npz"
    np.savez(p, source=LAKH_SHA, vocab=json.dumps(cl.vocabulary()), version=cc.VERSION)
    with pytest.raises(ValueError, match="Incompatible"):
        st.load(p, build.codec(), 8192)
    with pytest.raises(ValueError, match="cannot mix"):
        st.load(p, build.codec(), 8192, supplement=p)


def test_colab_plan_selects_classical():
    from argparse import Namespace

    args = Namespace(
        view="score",
        classical="dataset.npz",
        seed=37,
        micro=4,
        steps=250,
        effective=8,
        width=512,
        layers=8,
        lr=3e-4,
        transpose=4,
        full_every=250,
        parts=True,
        references=True,
        form=True,
    )
    files, command = plan(args)
    assert "src/classical.py" in files
    assert command[command.index("--data") + 1] == "classical.npz"
    assert "--supplement" not in command
    assert command[command.index("--full-every") + 1] == "250"


def test_large_orchestra_has_independent_channels_and_ports():
    from symusic import Note, Track

    from experiments.classical_audit import verify_routing

    score = Score(480)
    for i in range(24):
        t = Track(program=i, name=f"Player {i}")
        t.notes.append(Note(0, 120, 60, 84))
        score.tracks.append(t)
    with pytest.raises(ValueError, match="shared"):
        verify_routing(score.dumps_midi())
    blob = dataset.midi_bytes(score)
    channels = verify_routing(blob)
    assert len(channels) == 24 and (1, 8) in channels
    assert all(channel != 9 for port, channel in channels)
    assert Score.from_midi(blob).note_num() == 24


def test_same_player_retrigger_keeps_other_unisons():
    from symusic import Note, Track

    from experiments.classical_evaluate import release_retriggers

    score = Score(480)
    for name in ("Violin 1", "Violin 2"):
        t = Track(program=40, name=name)
        t.notes.append(Note(0, 960, 60, 84))
        score.tracks.append(t)
    score.tracks[0].notes.append(Note(480, 960, 60, 84))
    assert release_retriggers(score) == 1
    saved = Score.from_midi(score.dumps_midi())
    assert [n.duration for t in saved.tracks for n in t.notes] == [480, 960, 960]
    assert release_retriggers(saved) == 0


def test_classical_melodic_diagnostics():
    from experiments.classical_diagnostics import features, lines, sequences

    scale = np.array([60, 62, 64, 65, 67, 69, 71, 72])
    bars = np.r_[np.arange(8) // 4, np.arange(8) // 4 + 8]
    pitch = np.r_[scale, scale + 12]
    events = np.column_stack(
        (
            bars * 96 + np.arange(16) % 4 * 24,
            np.zeros(16),
            pitch,
            np.full(16, 24),
            np.full(16, 72),
        )
    ).astype(int)
    stats, runs = features(events, bars)
    assert not runs  # The long rest breaks the 16-note line.
    assert stats["diatonic"] == stats["notes"] == 16
    assert stats["motifs"] == 2 and stats["returns"] == 1
    assert stats["leaps"] == 0 and stats["pairs"] == 14
    events[8, 0] += 1
    assert features(events, bars)[0]["returns"] == 0
    # A two-note attack must break the line even if one of its pitches matches.
    events[1, 0] = events[0, 0]
    assert len(list(sequences(next(lines(events, bars)), 8))) == 1


def test_batched_sampler_and_native_midi(tmp_path, monkeypatch):
    from symusic import Score

    from experiments import classical_evaluate as evaluate
    from experiments.classical_evaluate import generate

    monkeypatch.setattr(evaluate, "songs", lambda *args: iter(()))
    c = build.codec()
    torch.manual_seed(77)
    net = ScoreModel(
        meters=len(cl.METERS), positions=cl.POSITIONS, width=32, layers=1, context=144
    ).eval()
    result = generate(net, c, None, tmp_path, [21, 72], 4, 0.9, "cpu", None)
    assert len(result["outputs"]) == 2
    for row in result["outputs"]:
        assert row["plan"] == 4 and row["exact_training_phrases"] == 0
        assert Score(tmp_path / row["midi"]).note_num() == row["notes"]


def test_meter_penalty_corrects_the_joint_note_and_position_probability():
    from experiments.classical_limits import log_onset_mass

    logits = torch.full((cl.POSITIONS,), -1000.0)
    logits[48] = 0.0
    logits[60] = np.log(99.0)
    # The next eighth note would be outside 5/8 and inside 6/8.
    short = log_onset_mass(logits, 48, 60, 1)
    long = log_onset_mass(logits, 48, 72, 1)
    assert float(short.exp()) == pytest.approx(0.01)
    assert float(long.exp()) == pytest.approx(1.0)
    # With equal note and stop logits the resulting odds should be 1 to 100.
    assert float(short.sigmoid()) == pytest.approx(1 / 101)


@pytest.mark.parametrize("meter", [True, False])
def test_part_limits_pool_range_but_separate_simultaneous_players(
    tmp_path, monkeypatch, meter
):
    from experiments import classical_evaluate as evaluate
    from experiments.classical_limits import observe, verify_limits

    slots = [slot for slot, _ in xml.parts(voices(), "StringQuartets")]
    x = np.array([[0, slot, 65 + i, 4, 11, 0, 0] for i, slot in enumerate(slots)])
    c = build.codec()
    packed = build.pack([(2, 2)], x)
    stats = {}
    observe(packed, c, stats)
    assert stats == {40: {"low": 65, "high": 66, "attacks": 1, "notes": 2}}
    x[1, 1] = slots[0]
    with pytest.raises(ValueError, match="training limits"):
        verify_limits(build.pack([(2, 2)], x), c, stats)

    def samples(root, codec, split):
        assert split == "train"
        yield {}, packed

    monkeypatch.setattr(evaluate, "songs", samples)
    torch.manual_seed(18)
    net = ScoreModel(
        meters=len(cl.METERS), positions=cl.POSITIONS, width=32, layers=1, context=144
    ).eval()
    result = evaluate.generate(
        net,
        c,
        None,
        tmp_path,
        [5, 6],
        4,
        0.9,
        "cpu",
        None,
        part_limits=True,
        meter_mass=meter,
    )
    for r in result["outputs"]:
        assert r["first_change"] is not None
        score = Score(tmp_path / r["midi"])
        for track in score.tracks:
            assert track.program == 40
            assert all(65 <= n.pitch <= 66 for n in track.notes)
            assert len({n.time for n in track.notes}) == len(track.notes)


def test_part_limit_can_close_at_final_tick():
    from experiments.classical_limits import LimitedSampler

    c = build.codec()
    net = ScoreModel(
        meters=len(cl.METERS), positions=cl.POSITIONS, width=32, layers=1, context=144
    ).eval()
    sampler = LimitedSampler(
        net, c, 18, stats={40: {"low": 60, "high": 66, "attacks": 1}}, reserve=False
    )
    s = sampler.state
    program = cl.SLOTS.index((40, "Violin 1")) + 2
    s.push(sc.PLAN, 1)
    s.push(sc.DECLARE, program)
    s.push(sc.BAR, 1)
    s.push(sc.TRACK, program, sc.NEW)
    s.push(sc.NOTE, c.limits[1], 40, 4, 4)
    scores = torch.zeros(10)
    scores[sc.NOTE] = 10000
    assert sc.NOTE in s.kinds()
    assert sampler.draw(scores, s.kinds()) in (sc.EOS, sc.MORE)
    assert sampler.rejections["last_tick"] == 1
