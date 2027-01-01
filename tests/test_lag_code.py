import numpy as np
import pytest
import torch

from experiments import lag_code
from experiments.part_cue import readout
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_sampling import ScoreState


def phrase():
    codec = sc.ScoreCodec(tokenizer().vocab)
    s = ScoreState(codec)
    s.push(sc.PLAN, 17)
    for pg in [2, 3]:
        s.push(sc.DECLARE, pg)
    for bar in range(1, 18):
        s.push(sc.BAR, 1)
        if bar in (1, 9, 17):
            for pg in [2, 3]:
                s.push(sc.TRACK, pg, sc.NEW)
                s.push(sc.NOTE, 1, 18 + bar + pg, 2, 2)
                if bar == 9 and pg == 2:
                    s.push(sc.NOTE, 3, 33, 3, 2)
    s.push(sc.EOS)
    return codec, np.array(s.rows, dtype=np.int16)


def test_paired_legal_histories_use_only_the_cue_and_supplied_program():
    codec, raw = phrase()
    trial = lag_code.candidate(raw)
    assert trial["legal"] == [0, 8, 16]
    assert trial["bar"] == 17
    x = lag_code.inputs(raw, trial, codec)
    np.testing.assert_array_equal(x[0, :-1], x[1, :-1])
    assert x[:, -1, sc.COUNT].tolist() == [2, 1]
    assert x[:, -1, sc.B].tolist() == [9, 17]
    raw[-2, sc.B] += 11
    assert lag_code.candidate(raw) == trial
    np.testing.assert_array_equal(lag_code.inputs(raw, trial, codec), x)
    # Reusing bar one's part in bar nine makes the sixteen-bar name illegal.
    i = trial["roots"][0]
    raw[i, sc.LINK] = trial["roots"][1]
    assert lag_code.candidate(raw) is None


@pytest.mark.parametrize("arranger", [False, True])
@torch.inference_mode()
def test_one_direction_matches_full_activation_hook(arranger):
    from experiments.cue_audio import TRANSFER, transfer_states

    torch.manual_seed(741)
    codec, raw = phrase()
    t = lag_code.candidate(raw)
    x = torch.tensor(lag_code.inputs(raw, t, codec, arranger), dtype=torch.long)
    model = ScoreModel(len(codec.meters) - 1, 128, 64, 3, parts=not arranger).eval()
    encoded = lag_code.encode(model, x)
    v = encoded[0]
    offsets, rank = lag_code.direction(model, [v * 0.4, v * 0.6])
    torch.testing.assert_close(offsets["donor"].norm(), offsets["random"].norm())
    assert abs(float(offsets["donor"].dot(offsets["random"]))) < 1e-5
    assert len(set(rank.tolist())) == len(v)
    patches, cos = lag_code.swap_vectors(model, v, offsets)
    torch.testing.assert_close(patches["component"], patches["whole"])
    torch.testing.assert_close(2 * patches["donor"], patches["whole"])
    names, out, error, _ = lag_code.intervene(model, encoded, offsets)
    assert cos == pytest.approx(1, abs=1e-5) and error < 1e-4
    rows = out.reshape(len(names), 2, -1)
    for i, lag in enumerate(lag_code.DELAYS):
        fixed, error = transfer_states(model, x[i], lag, offsets)
        assert error < 1e-4
        torch.testing.assert_close(
            fixed, rows[[names.index(k) for k in TRANSFER], i], atol=2e-5, rtol=2e-5
        )
    with pytest.raises(ValueError, match="direction"):
        transfer_states(model, x[1], 8, offsets)
    for key in ["original", "donor", "component", "random", "channels_8", "whole"]:

        def one_hook(module, args, output, key=key):
            result = output.clone()
            result[0, -1] += patches[key]
            result[1, -1] -= patches[key]
            return result

        with model.backbone.layers[0].mlp.register_forward_hook(one_hook):
            expected = model.hidden(x)[:, -1]
        torch.testing.assert_close(
            expected, rows[names.index(key)], atol=2e-5, rtol=2e-5
        )
    result = lag_code.measure(model, t, encoded, offsets)
    p = readout(model, out[:2], t)
    assert result["choices"]["original"]["requested"] == pytest.approx(
        float((p[0, 2] + p[1, 1]) / 2)
    )
