"""A shared attention call must not mix musical history between songs."""

import numpy as np
import pytest
import torch

from experiments.score_batch import BatchedDecoder
from experiments.score_panel import verify
from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import Policy, ScoreSampler


@pytest.mark.parametrize(
    "guides,backbone", [(False, "llama"), (True, "llama"), (False, "qwen3")]
)
@torch.inference_mode()
def test_batched_song_replay_including_ended_slots_and_compound_fields(
    guides, backbone
):
    torch.manual_seed(3437)
    codec = (ol.OutlineCodec if guides else sc.ScoreCodec)(
        tokenizer().vocab, profile=guides
    )
    model = ScoreModel(
        len(codec.meters) - 1,
        160,
        128 if backbone == "qwen3" else 64,
        2,
        backbone=backbone,
        outline=guides,
        vertical=guides,
        pointer=guides,
        binding=guides,
        echo=guides,
        profile=guides,
        rotary="pitch" if guides else "token",
    ).eval()
    if model.echo:
        for layer in model.echo.read:
            layer[-1].bias.fill_(2.0)
    policy = Policy(length=5)
    seeds = [7, 42, 123, 42]
    decoder = BatchedDecoder(model, codec)
    results = decoder.generate(seeds, policy, 145, capture=145)
    assert np.array_equal(results[1][0], results[-1][0])
    assert len({len(raw) for raw, _, _ in results}) > 1
    for seed, (raw, s, history) in zip(seeds, results, strict=True):
        verify(raw, codec)
        assert len(history) == len(raw) - 1
        h = model.hidden(torch.tensor(raw[None, :-1], dtype=torch.long))[0]
        torch.testing.assert_close(h, torch.stack(history), rtol=2e-5, atol=2e-5)
        single = ScoreSampler(model, codec, seed, policy, trace=True)
        actual = single.generate(145)
        assert np.array_equal(actual, raw)
        np.testing.assert_allclose(s.trace, single.trace, atol=5e-6, rtol=5e-5)


def test_batch_requires_an_eval_checkpoint_and_a_valid_limit():
    model = ScoreModel(1, 64, 32, 1)
    with pytest.raises(ValueError):
        BatchedDecoder(model, None)
    with pytest.raises(ValueError):
        BatchedDecoder(model.eval(), None).generate([3], Policy(), 65)
