import numpy as np
import pytest
import torch

from experiments.branch_cache import SharedPrefix
from experiments.countdown import variants
from experiments.duet import clips, eligible, intervention, matched_draw, replay
from experiments.ensemble import predict
from experiments.score_panel import verify
from src import score_codec as sc
from src import score_vertical as sv
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler, ScoreState


def example():
    codec = sc.ScoreCodec(tokenizer().vocab)
    state = ScoreState(codec)
    state.push(sc.PLAN, 4)
    for program in (4, 9):
        state.push(sc.DECLARE, program)
    for i, pitch in enumerate([20, 33, 20, 20]):
        state.push(sc.BAR, codec.meter[codec.vocab["TimeSig_4/4"]])
        state.push(sc.TRACK, 4, sc.NEW)
        state.push(sc.NOTE, 1, pitch, 3 + i, 4)
        state.push(sc.TRACK, 9, sc.NEW)
        state.push(sc.NOTE, 1, pitch + 12, 4, 5)
    state.push(sc.EOS)
    return codec, np.asarray(state.rows, dtype=np.int16)


@pytest.mark.parametrize("vertical", [True, False])
@torch.inference_mode()
def test_duet_hook_matches_independent_kv_patch(vertical):
    torch.manual_seed(0)
    codec, raw = example()
    (trial,) = eligible(raw)
    q = trial["query"]
    model = ScoreModel(
        len(codec.meters) - 1, width=128, layers=2, vertical=vertical, rotary="pitch"
    ).eval()
    x = torch.tensor(raw[:q], dtype=torch.long).repeat(2, 1, 1)
    x[1, trial["source"], sc.B] += 1
    y = torch.tensor(raw[q], dtype=torch.long)
    actual, change = intervention(model, x, y, 1, 2, 0.95)
    assert change > 0
    h, keys, _ = variants(model, x)
    masks = sv.query_context(x, y)[[0, 1, 1]] if vertical else None
    expected = predict(
        model, h[[0, 1, keys.index("1.2")]], y, masks=masks, temperature=0.95
    )
    torch.testing.assert_close(actual, expected)
    clean = torch.tensor(raw, dtype=torch.long)[None]
    cache = SharedPrefix(model, model.contextualize(clean), clean)
    patched, norm = intervention(
        model, x, y, 1, 2, 0.95, prefix=cache, compare_interval=vertical
    )
    torch.testing.assert_close(patched[:3], actual)
    assert norm == pytest.approx(change, abs=1e-5)
    if vertical:
        held = predict(
            model,
            h[[1, keys.index("1.2")]],
            y,
            masks=masks[[0, 0]],
            temperature=0.95,
        )
        torch.testing.assert_close(patched[3:], held)
    with pytest.raises(ValueError, match="head"):
        intervention(model, x, y, 1, 3, 0.95)
    unchanged, zero = intervention(model, x[[0, 0]], y, 1, 1, 0.95)
    torch.testing.assert_close(unchanged, unchanged[:1].expand_as(unchanged))
    assert zero == 0
    assert (
        len(set(matched_draw(unchanged, torch.Generator().manual_seed(7).get_state())))
        == 1
    )
    original = int(y[sc.B])
    trial.update(delta=-1, sampled_pitch=[original, original - 1, original])
    sample, changed, restored = clips(raw, trial)
    assert len(sample) < len(raw)
    for take in [sample, changed, restored]:
        verify(take, codec)
    assert np.argwhere(sample != changed).tolist() == [
        [trial["source"], sc.B],
        [q, sc.B],
    ]
    assert np.argwhere(changed != restored).tolist() == [[q, sc.B]]


def test_replay_checks_every_original_generation_step():
    torch.manual_seed(10)
    codec, _ = example()
    model = ScoreModel(len(codec.meters) - 1, width=32, layers=1, context=80).eval()
    policy = Policy(length=5)
    sampler = ScoreSampler(model, codec, 128, policy)
    rows = sampler.generate()
    indices = [
        i
        for i in range(1, len(rows))
        if rows[i, sc.KIND] == sc.NOTE
        and rows[i, sc.PROGRAM] != sc.DRUM
        and rows[i - 1, sc.KIND] == sc.TRACK
    ]
    assert indices
    assert replay(model, codec, 128, policy, rows, indices).keys() == set(indices)
    rows[1, sc.A] += 1
    with pytest.raises(ValueError, match="reproduce"):
        replay(model, codec, 128, policy, rows, indices)
