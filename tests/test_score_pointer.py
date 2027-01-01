import numpy as np
import pytest
import torch

from experiments.score_playback import measure
from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_pointer import PartPointer, sources
from src.score_sampling import ScoreSampler


def fixture(guide=False):
    v = tokenizer().vocab
    codec = (ol.OutlineCodec if guide else sc.ScoreCodec)(v)
    rows = []
    for i, pitch in enumerate([60, 63, 60, 60, 62]):
        rows.extend([[v[k]] + [0] * 5 for k in ("Bar_None", "TimeSig_4/4")])
        for pos, pg, key in [(0, 0, pitch), (0, 5, 45 + i), (5, 0, pitch + 4)]:
            if pg == 5 and i == 3:
                continue
            rows.append(
                [
                    v[k]
                    for k in (
                        "MASK_None",
                        f"Position_{pos}",
                        f"Program_{pg}",
                        f"Pitch_{key}",
                        "Velocity_63",
                        "Duration_0.2.4",
                    )
                ]
            )
    (raw,) = codec.windows(np.array(rows, dtype=np.int16))
    return raw, codec


@pytest.mark.parametrize("guide", [False, True])
def test_content_keys_are_past_last_notes_and_references(guide):
    raw, _ = fixture(guide)
    x = torch.tensor(raw, dtype=torch.long)
    # Pad the first song and include a shorter, unfinished second song.
    padded = torch.nn.utils.rnn.pad_sequence([x, x[:-8]], batch_first=True)
    target = padded[:, 1:]
    starts, ends, lookup = sources(target)
    flat = target.flatten(0, 1)
    assert (flat[starts, sc.KIND] == sc.TRACK).all()
    for i, t in enumerate(starts.tolist()):
        bar, program = flat[t, [sc.MEASURE, sc.A]].tolist()
        seen = {}
        for j in range((t // target.size(1)) * target.size(1), t):
            if flat[j, sc.KIND] == sc.TRACK and flat[j, sc.A] == program:
                b = int(flat[j, sc.MEASURE])
                seen[bar - b] = j
        assert torch.where(lookup[i] > 0)[0].add(1).tolist() == sorted(seen)
        for lag, header in seen.items():
            pos = int(lookup[i, lag - 1]) - 1
            assert int(starts[pos]) == header
            stop = header + 1
            while flat[stop, sc.KIND] == sc.NOTE:
                stop += 1
            assert int(ends[pos]) == stop and stop < t
    altered = target.clone()
    altered[..., sc.B] = 0
    altered[..., sc.LINK :] = 0
    for a, b in zip(sources(altered), (starts, ends, lookup)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("guide", [False, True])
@torch.inference_mode()
def test_sampler_and_prefix_use_the_identical_content_bank(guide):
    raw, codec = fixture(guide)
    model = ScoreModel(
        len(codec.meters) - 1,
        128,
        64,
        2,
        outline=guide,
        pointer=True,
        vertical=True,
        rotary="pitch",
    ).eval()
    x = torch.tensor(raw, dtype=torch.long)
    h = model.hidden(x[None, :-1])
    logits = list(model.logits(h, x[None, 1:]))[sc.B][0]
    cache = None
    for j, row in enumerate(raw[:-1].tolist()):
        hidden, cache = model.step(row, cache)
        if raw[j + 1, sc.KIND] != sc.TRACK:
            continue
        state = model.project(hidden)
        for i, token in enumerate(model._ids(x[j + 1])[:2]):
            state, base = model.attribute_step(state, i, token)
        pg, bar = x[j + 1, [sc.A, sc.MEASURE]].tolist()
        stepped = model.pointer.step(base, state, cache[2], bar, pg)
        torch.testing.assert_close(stepped, logits[j], atol=2e-6, rtol=1e-5)
        if bar == 1:
            torch.testing.assert_close(stepped, base)
        truncated = list(model.logits(h[:, : j + 1], x[None, 1 : j + 2]))[sc.B][0, -1]
        torch.testing.assert_close(truncated, logits[j])
    b = np.where(raw[:, sc.KIND] == sc.BAR)[0][-1]
    memory = model.prefill(raw[:b])[2]
    for key in cache[2]:
        if isinstance(key, tuple) and key[0] < 5:
            torch.testing.assert_close(memory[key], cache[2][key])
    replay = measure(model, codec, raw, ScoreSampler(model, codec, 37).policy)
    assert "no_pointer" in replay["decisions"][-1]["reuse"]


def test_pointer_backpropagates_only_through_closed_tracks():
    raw, codec = fixture()
    model = ScoreModel(len(codec.meters) - 1, 128, 32, 1, pointer=True)
    targets = torch.tensor(raw[1:], dtype=torch.long)[None]
    n = targets.size(1)
    h = torch.randn(1, n, 32, requires_grad=True)
    state = torch.randn_like(h, requires_grad=True)
    base = torch.zeros(1, n, sc.MAX_LAG + 1)
    start, end, links = sources(targets)
    logits = model.pointer(base, state, h, targets)
    t = int(start[-2])
    logits[0, t, 1].backward()
    used = int(end[links[-2, 0] - 1])
    assert h.grad[0].abs().sum(1).nonzero().flatten().tolist() == [used]
    assert used < t
    assert state.grad[0].abs().sum(1).nonzero().flatten().tolist() == [t]


def test_repeated_pointer_keys_have_reproducible_cpu_gradients():
    # Several later queries use the same earlier key. This batch is large
    # enough to exercise threaded accumulation even with a small hidden size.
    batch, n = 1, 32
    targets = torch.zeros(batch, n, sc.COLUMNS, dtype=torch.long)
    targets[..., sc.KIND] = sc.TRACK
    targets[..., sc.MEASURE] = torch.arange(1, n + 1)
    targets[..., sc.A] = 2
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(173)
            pointer = PartPointer(32, 32)
            h = torch.randn(batch, n, 32, requires_grad=True)
            states = torch.randn_like(h)
            base = torch.zeros(batch, n, sc.MAX_LAG + 1)
            loss = (pointer(base, states, h, targets) * torch.randn_like(base)).sum()
            expected = torch.autograd.grad(loss, h, retain_graph=True)[0]
            assert expected.abs().sum() > 0
            for _ in range(5):
                actual = torch.autograd.grad(loss, h, retain_graph=True)[0]
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    finally:
        torch.set_num_threads(original)
