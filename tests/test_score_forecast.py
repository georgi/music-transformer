import numpy as np
import torch

from experiments.forecast_probe import average, measure, summarize
from src import score_codec as sc
from src import score_forecast as sf
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def music(length=10):
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, length)
    for p in (sc.DRUM, 2, 28):
        state.push(sc.DECLARE, p)
    for b in range(length):
        state.push(sc.BAR, 1)
        if b == 1:
            state.push(sc.TRACK, sc.DRUM, sc.NEW)
            state.push(sc.NOTE, 1, 16, 5, 1)
        if b in (0, 2, 3):
            state.push(sc.TRACK, 2, {0: 1, 2: 3, 3: 2}[b])
            if b == 0:
                for pitch in (48, 55, 60):
                    code = int(codec.pitch[codec.vocab[f"Pitch_{pitch}"]])
                    state.push(sc.NOTE, 1, code, 6, 1)
            if b == 2:
                state.push(sc.TRACK, 28, sc.NEW)
                state.push(sc.NOTE, 1, int(codec.pitch[codec.vocab["Pitch_64"]]), 6, 1)
    state.push(sc.EOS)
    return codec, torch.tensor(state.rows)


def test_future_targets_include_references_and_silent_bars():
    _, a = music()
    _, b = music(4)
    batch = torch.nn.utils.rnn.pad_sequence([a, b], batch_first=True)
    unchanged = batch.clone()
    pos = sf.bars(batch)
    assert (pos > 0).sum(-1).tolist() == [10, 4]
    parts, pitch, density = sf.labels(batch)
    for t, size in zip((parts, pitch, density), sf.SIZES, strict=True):
        assert t.shape == (2, sc.MAX_BARS, size)
        torch.testing.assert_close(t.sum(-1), torch.ones_like(t[..., 0]))
        torch.testing.assert_close(t[0, :4], t[1, :4])
    assert parts[0, :4].argmax(-1).tolist() == [1, 0, 1, 2]
    assert parts[0, 2, [1, 3]].tolist() == [0.5, 0.5]
    assert density[0, :5].argmax(-1).tolist() == [1, 0, 2, 1, 0]
    assert pitch[0, 2, [1, 5, 8]].tolist() == [0.5, 0.25, 0.25]
    torch.testing.assert_close(pitch[0, 0], pitch[0, 3])
    assert torch.equal(batch, unchanged)


def test_forecast_does_not_read_current_notes_or_charge_padding():
    torch.manual_seed(77)
    codec, x = music()
    model = ScoreModel(len(codec.meters) - 1, 128, 32, 1)
    f = sf.Forecast(32)
    y = x.clone()
    first = torch.where(y[:, 0] == sc.NOTE)[0][0]
    y[first, sc.B] += 1
    pair = torch.stack((x, y))
    h = model.hidden(pair[:, :-1])
    h.retain_grad()
    idx = sf.bars(pair)
    for values in f.readout(h, idx):
        torch.testing.assert_close(values[0, 0], values[1, 0])
    assert not torch.equal(sf.labels(pair)[1][0, 0], sf.labels(pair)[1][1, 0])
    costs, counts = f.costs(h, pair)
    assert counts.tolist() == [20, 18, 14, 6]
    loss = f(h, pair)
    torch.testing.assert_close(loss, sf.WEIGHT * costs.sum())
    loss.backward()
    assert torch.isfinite(h.grad).all()
    assert torch.equal(h.grad.abs().sum(-1) > 0, pair[:, :-1, 0] == sc.BAR)
    assert model.backbone.embed_tokens.weight.grad.abs().sum() > 0
    assert f.net[-1].weight.grad.abs().sum() > 0
    padded = torch.nn.functional.pad(pair, (0, 0, 0, 15))
    pad_h = torch.nn.functional.pad(h.detach(), (0, 0, 0, 15))
    torch.testing.assert_close(f(pad_h, padded), loss)


def test_forecast_horizons_clip_at_last_bar():
    _, raw = music(sc.MAX_BARS)
    f = sf.Forecast(16)
    h = torch.zeros(1, len(raw) - 1, 16)
    for param in f.parameters():
        torch.nn.init.zeros_(param)
    loss, counts = f.costs(h, raw[None])
    expected = sc.MAX_BARS - np.array(sf.OFFSETS)
    np.testing.assert_array_equal(counts.numpy(), expected)
    np.testing.assert_allclose(
        loss.detach().numpy(), np.log(sf.SIZES)[:, None] * expected[None], rtol=2e-6
    )


def test_forecast_baseline_and_alignment():
    codec, x = music()
    torch.manual_seed(19)
    plain = ScoreModel(len(codec.meters) - 1, 128, 32, 1)
    torch.manual_seed(19)
    model = ScoreModel(len(codec.meters) - 1, 128, 32, 1, forecast=True).eval()
    for key, w in plain.state_dict().items():
        assert torch.equal(w, model.state_dict()[key])
    prior = average(codec, [codec.decode(x.numpy())])
    assert prior["bars"] == 10 and prior["pitched_notes"] == 10
    assert prior["sounding_notes"] == 11
    costs = measure(model, model.forecast, x.numpy(), prior["mean"])
    summary = summarize({"one": costs})
    assert len(summary) == len(sf.OFFSETS) * len(sf.SIZES)
    # The eighth-bar target is silent at both eligible starts. The
    # previous bar has a new pitched part once and is silent once.
    assert summary["lag_7"]["previous"] == 1
    assert summary["chroma_7"]["against_average"]["n"] == 1
