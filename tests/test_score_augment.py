import json
from argparse import Namespace
from itertools import islice

import numpy as np
import pytest
import torch

from experiments import colab
from experiments.answer_demo import performance
from experiments.answers import audit
from experiments.handoff_audit import audit as handoff_audit
from experiments.score_panel import verify
from src import compound_codec
from src import score_augment as aug
from src import score_codec as sc
from src import score_train as st
from src.event_data import normalize
from src.music_corpus import LAKH_SHA, tokenizer
from src.pretraining import read_checkpoint
from src.score_answers import Reorchestrate, hooks


@pytest.fixture
def codec():
    return sc.ScoreCodec(tokenizer().vocab)


def corpus(codec, root):
    song = performance(codec)
    cache = root / "toy.npz"
    np.savez(
        cache,
        source=LAKH_SHA,
        version=compound_codec.VERSION,
        source_sha256="fixture",
        vocab=json.dumps(codec.vocab),
        train=np.tile(song, (4, 1)),
        train_lengths=[len(song)] * 4,
        validation=song,
        validation_lengths=[len(song)],
        # Deliberately omit test. Neither audit nor training should need it.
    )
    return cache


def test_training_edit_is_recognizable_in_expanded_lines(codec, tmp_path):
    cache = corpus(codec, tmp_path)
    saved = audit(cache)
    report = handoff_audit(cache, saved)
    assert report["windows"] == 4 and report["counts"]["gained_12"] == 4
    assert report["groups"]["existing"]["gained_8"] == 4
    limited = handoff_audit(cache, saved, 8)
    assert limited["counts"] == {"edits": 4}
    old = {i: {"song": x["song"], **x["answers"]} for i, x in saved["choices"].items()}
    assert handoff_audit(cache, dict(saved, choices=old)) == report
    with pytest.raises(ValueError, match="variants changed"):
        handoff_audit(cache, dict(saved, sha256="wrong"))


def test_hook_requires_contrast_and_clean_onsets():
    pitches = np.tile([60, 62, 64, 67, 69, 72] * 2, 2)
    a = np.arange(0, 24, 2)
    at = np.r_[a, a + 8 * 16]
    assert list(hooks(at, pitches)) == [(0, 12)]
    assert not list(hooks(at, pitches * 0 + 65))
    assert not list(hooks(np.r_[a, a + 7 * 16], pitches))
    assert not list(hooks(np.r_[0, at], np.r_[55, pitches]))
    assert not list(hooks(np.r_[at, at[-1]], np.r_[pitches, 76]))
    # No fresh return if the line was played every four bars.
    assert not list(hooks(np.r_[a, a + 64, a + 128], np.tile(pitches[:12], 3)))


def test_answer_keeps_the_ending_and_rebuilds_every_link(codec):
    original = performance(codec)
    saved = original.copy()
    ((block, section),) = codec.sections(original)
    op = aug.Augment(codec, ["answers"])
    edited, trace = op.edit(section, 37)
    assert trace["answers"] == {
        "source": 0,
        "start": 8,
        "stop": 12,
        "program": 25,
        "soloist": 66,
        "existing": True,
        "attacks": 21,
        "offset": 0,
        "changed_tail": True,
    }
    diff = np.where(edited != section)
    assert len(diff[0]) == 21 and np.all(diff[1] == 2)
    assert np.all(section[diff] == codec.vocab["Program_25"])
    assert np.all(edited[diff] == codec.vocab["Program_66"])
    other, _ = op.variant(block, section, 8192, 37)
    verify(other, codec)
    assert op.variant(block, section, len(other) - 1, 37) == (None, None)
    np.testing.assert_array_equal(
        codec.decode(other[:, :5]), normalize(edited, codec.vocab, "ordered")
    )
    np.testing.assert_array_equal(saved, original)


def test_held_note_and_busy_voice_avoid_collisions(codec):
    x = performance(codec)
    sax = np.flatnonzero(x[:, 2] == codec.vocab["Program_66"])[-1]
    x[sax, 5] = codec.durations[12]
    op = Reorchestrate(codec)
    choice = op.choose(x, 37)
    assert not choice.existing and choice.soloist not in (4, 25, 33, 66)
    x[sax, 2] = codec.vocab["Program_25"]
    assert op.choose(x, 37) is None


@pytest.mark.parametrize("modes", [(k,) for k in aug.MODES] + [aug.MODES])
def test_repeatable_lossless_coding_for_all_edits(codec, modes):
    ((block, section),) = codec.sections(performance(codec))
    original = section.copy()
    op = aug.Augment(codec, modes)
    alt, trace = op.variant(block, section, 8192, 37)
    replay, second = aug.Augment(codec, reversed(modes)).variant(
        block, section, 8192, 37
    )
    assert trace == second and set(trace) == set(modes)
    np.testing.assert_array_equal(alt, replay)
    np.testing.assert_array_equal(original, section)
    verify(alt, codec)
    played = codec.decode(alt[:, :5])
    np.testing.assert_array_equal(codec._encode(played, False, False, True)[0], alt)
    drum = codec.vocab["Program_-1"]
    np.testing.assert_array_equal(
        played[played[:, 2] == drum], section[section[:, 2] == drum]
    )
    assert alt[:, sc.COUNT].sum() == 372 - 48 * ("thin" in modes)
    if "thin" in modes:
        assert trace["thin"] == {"program": 4, "start": 4, "stop": 8, "notes": 48}
    if modes == ("dynamics",):
        assert np.all(np.where(played != section)[1] == 4)
        assert (
            np.max(abs(codec.velocity[played[:, 4]] - codec.velocity[section[:, 4]]))
            == 1
        )
    if modes == ("articulation",):
        assert np.all(np.where(played != section)[1] == 5)


def test_articulation_extension_never_spills_into_next_attack(codec):
    class Stretch:
        def shuffle(self, items):
            items.sort(reverse=True)

        def choice(self, choices):
            return 1

    x = performance(codec)
    idx = np.flatnonzero(x[:, 2] == codec.vocab["Program_25"])
    x[idx[:2], 2] = codec.vocab["Program_75"]
    # First note fills the available space. The second can lengthen by 1.
    x[idx[0], 5] = codec.durations[3]
    x[idx[1], 5] = codec.durations[4]
    y, _ = aug.articulation(x, codec, Stretch())
    assert codec.duration[y[idx[:2], 5]].tolist() == [3, 5]
    assert codec.duration[y[idx[-1], 5]] == 10


def test_training_only_alternation_order_and_resume(tmp_path, codec):
    cache = corpus(codec, tmp_path)
    base, _ = st.load(cache, codec, 1024, transpose=4)
    views, _ = st.load(cache, codec, 1024, augment=aug.MODES, transpose=4)
    train = views["train"]
    assert len(train.variants) == 4 and not views["validation"].variants
    torch.testing.assert_close(base["validation"][0], views["validation"][0])
    control = list(islice(base["train"].indices(37, 0, 2), 8))
    seq = list(islice(train.indices(37, 0, 2), 8))
    assert control == [key[:2] for key in seq]
    assert seq[3:] == list(islice(train.indices(37, 3, 2), 5))
    assert sorted(k[0] for k in seq if len(k) == 3) == list(range(4))
    report = aug.schedule_stats(train, iter(seq), 8)
    assert (
        report["synthetic_windows"] == 4 and report["affected_notes"]["answers"] == 84
    )
    assert (
        report["variants_sha256"]
        == audit(cache, context=1024, modes=aug.MODES)["sha256"]
    )
    for k in seq:
        raw = train[k].numpy()
        verify(raw, codec)
        assert raw[:, sc.COUNT].sum() == (324 if len(k) == 3 else 372)
    assert train[0, 2, True].shape == train[0, -2, True].shape
    with pytest.raises(ValueError, match="distinct"):
        aug.canonical(["thin", "thin"])
    with pytest.raises(ValueError, match="references"):
        st.load(cache, codec, 1024, augment=["thin"], references=False)


def test_pretrain_resume_and_cli(tmp_path, codec):
    cache = corpus(codec, tmp_path)
    kwargs = {
        "device": "cpu",
        "seed": 37,
        "context": 1024,
        "layers": 1,
        "width": 32,
        "steps": 4,
        "micro": 1,
        "effective": 2,
        "save_every": 1,
        "full_every": 2,
        "augment": aug.MODES,
        "transpose": 2,
        "lr": 3e-4,
    }
    args = Namespace(view="score", references=True, parts=True, form=True, **kwargs)
    files, command = colab.plan(args)
    assert "src/score_answers.py" in files and "src/score_augment.py" in files
    assert command[-5:] == ["--augment", *aug.MODES]
    a, b = tmp_path / "partial", tmp_path / "full"
    st.train(a, cache, stop_at=1, **kwargs)
    with pytest.raises(ValueError, match="Incompatible"):
        st.train(a, cache, **{**kwargs, "augment": ["answers"]})
    st.train(a, cache, **kwargs)
    st.train(b, cache, **kwargs)
    x, y = [read_checkpoint(p / "last.pt") for p in (a, b)]
    assert x["run"]["synthetic_windows"] == 4
    assert x["history"] == y["history"]
    for k in x["model"]:
        torch.testing.assert_close(x["model"][k], y["model"][k], rtol=0, atol=0)
