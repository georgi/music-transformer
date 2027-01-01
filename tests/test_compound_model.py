"""Causality, field factorization, and grammar regressions on small CPU models."""

import math
from itertools import pairwise

import pytest
import torch

from src.compound_model import CompoundModel
from src.music_corpus import tokenizer


@pytest.fixture
def vocab():
    return tokenizer().vocab


def song(vocab):
    def event(name):
        return [vocab[name]] + [vocab["PAD_None"]] * 5

    note = [
        vocab[k]
        for k in (
            "MASK_None",
            "Position_1",
            "Program_0",
            "Pitch_61",
            "Velocity_63",
            "Duration_0.2.4",
        )
    ]
    return torch.tensor(
        [
            event("BOS_None"),
            event("Bar_None"),
            event("TimeSig_4/4"),
            note,
            event("Bar_None"),
            event("TimeSig_4/4"),
            note,
            event("EOS_None"),
        ],
        dtype=torch.int16,
    )


def test_field_losses_padding_and_continuation(vocab):
    model = CompoundModel(vocab, context=16, width=32, layers=1)
    # Zero logits give a closed-form NLL for all valid targets.
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    rows = song(vocab)
    rows[0, 0] = len(vocab)
    loss, notes = model(torch.nn.functional.pad(rows[None], (0, 0, 0, 5)))
    expected = 7 * math.log(len(model.fields[0])) + 2 * sum(
        math.log(len(f)) for f in model.fields[1:]
    )
    assert loss.item() == pytest.approx(expected)
    assert notes.item() == 2


def test_nested_causality(vocab):
    model = CompoundModel(vocab, context=16, width=32, layers=1)
    target = song(vocab)[None, 3:4].long()
    hidden = torch.randn(1, 1, 32)
    before = list(model._note_logits(hidden, target))
    for field in range(1, 6):
        altered = target.clone()
        altered[..., field] = model.fields[field][-1]
        after = list(model._note_logits(hidden, altered))
        for index in range(field):
            torch.testing.assert_close(before[index], after[index])
        if field < 5:
            assert not torch.equal(before[field], after[field])


@pytest.mark.parametrize("form", [False, True])
def test_backward_and_cached_prefix_equivalence(vocab, form):
    model = CompoundModel(vocab, context=16, width=32, layers=1, form=form)
    x = song(vocab)[None].long()
    loss, notes = model(x)
    loss.backward()
    assert notes.item() == 2
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    model.eval()
    with torch.no_grad():
        emb = model._embed(x)
        if form:
            emb = model.form(emb, x[..., 0])
        full = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state
        cache = memory = None
        states = []
        for row in x.split(1, dim=1):
            emb = model._embed(row)
            if form:
                emb, memory = model.form.step(emb, row[..., 0], memory)
            out = model.backbone(
                inputs_embeds=emb, past_key_values=cache, use_cache=True
            )
            states.append(out.last_hidden_state)
            cache = out.past_key_values
        torch.testing.assert_close(torch.cat(states, dim=1), full, atol=1e-5, rtol=1e-5)


def test_meter_chords_drum_grammar_and_eos(vocab):
    model = CompoundModel(vocab, context=16, width=32, layers=1, form=True).eval()

    def prefer(head, field, name):
        head.bias.data[model.fields[field].index(vocab[name])] = 100

    # Prefer the last position in the vocabulary. In 3/8 the final possible
    # position is 11, and subsequent notes there must remain simultaneous.
    prefer(model.event_head, 0, "TimeSig_3/8")
    prefer(model.event_head, 0, "MASK_None")
    prefer(model.heads[0][1], 1, "Position_47")
    prefer(model.heads[0][1], 1, "Position_11")
    prefer(model.heads[1][1], 2, "Program_-1")
    prefer(model.heads[2][1], 3, "Pitch_60")
    rows = model.generate(10, seed=5, max_simultaneous=None)
    assert rows == model.generate(10, seed=5, max_simultaneous=None)
    assert len(rows) == 10
    assert [r[0] for r in rows[:3]] == [
        vocab["BOS_None"],
        vocab["Bar_None"],
        vocab["TimeSig_3/8"],
    ]
    drums = {i for k, i in vocab.items() if k.startswith("PitchDrum_")}
    assert all(
        r[1] == vocab["Position_11"] and r[2] == vocab["Program_-1"] and r[3] in drums
        for r in rows[3:]
    )
    model.event_head.bias.data[model.fields[0].index(vocab["EOS_None"])] = 200
    rows = model.generate(10, seed=5, top_p=1)
    assert len(rows) == 5 and rows[-1][0] == vocab["EOS_None"]


def test_time_advances_even_if_nucleus_sampling_would_freeze(vocab):
    model = CompoundModel(vocab, context=32, width=32, layers=1).eval()
    model.event_head.bias.data[model.fields[0].index(model.note)] = 100
    model.heads[0][1].bias.data[model.fields[1].index(vocab["Position_0"])] = 100
    rows = model.generate(28, seed=12, top_p=0.95, max_simultaneous=3)
    assert rows[3][1] == vocab["Position_0"]
    assert rows[6][1] != vocab["Position_0"]
    legacy = model.generate(28, seed=12, top_p=0.95, max_simultaneous=None)
    assert all(r[1] == vocab["Position_0"] for r in legacy[3:])


def test_no_identical_onsets(vocab):
    model = CompoundModel(vocab, context=32, width=32, layers=1).eval()
    for i, token in enumerate(("MASK_None", "Position_0", "Program_0", "Pitch_60")):
        head = model.event_head if i == 0 else model.heads[i - 1][1]
        head.bias.data[model.fields[i].index(vocab[token])] = 100
    rows = model.generate(28, seed=12)
    onsets = set()
    for row in rows:
        if row[0] == model.bar:
            onsets.clear()
        if row[0] == model.note:
            assert tuple(row[1:4]) not in onsets
            onsets.add(tuple(row[1:4]))
    assert rows[4][1] != rows[3][1]


@pytest.mark.parametrize("drums", [False, True])
def test_ordered_sampling_cannot_revisit_a_lower_pitch_or_program(vocab, drums):
    model = CompoundModel(vocab, context=128, width=32, layers=1).eval()
    pg = "Program_-1" if drums else "Program_0"
    pitch = max(model.fields[3]) if drums else vocab["Pitch_60"]
    assert not drums or model.drum_pitches[model.fields[3].index(pitch)]
    for i, token in enumerate((model.note, vocab["Position_0"], vocab[pg], pitch)):
        head = model.event_head if i == 0 else model.heads[i - 1][1]
        head.bias.data[model.fields[i].index(token)] = 100
    rows = model.generate(128, seed=82, top_p=0.95, ordered=True)
    assert rows[3][2:4] == [vocab[pg], pitch]
    assert (rows[4][1] != rows[3][1]) == drums
    for a, b in pairwise(rows):
        if a[0] == b[0] == model.note:
            assert tuple(a[1:4]) < tuple(b[1:4])
