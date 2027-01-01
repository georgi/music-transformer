"""Cross-check the pitch residual against full teacher forcing."""

import math

import numpy as np
import pytest
import torch

from experiments import vertical_response as vr
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel
from src.score_vertical import VerticalHead


def test_intervals_wrap_and_can_coexist():
    same, close = vr.classes(torch.tensor([[1, 0], [1, 2]]))
    assert same[0, :15].nonzero().flatten().tolist() == [0, 12]
    assert close[0, :15].nonzero().flatten().tolist() == [1, 11, 13]
    assert same[1, 0] and close[1, 0]


def test_intervals_report_candidate_above_sounding_pitch():
    head = VerticalHead(16)
    state, base = torch.randn(4, 16), torch.zeros(4, sc.PITCHES)
    r = vr.responses(head, state, base)
    for k, masks in [("attack", [4, 0]), ("held", [0, 4])]:
        result = head(base, state, torch.tensor(masks)[None].expand(4, -1))
        torch.testing.assert_close(
            r[k][:, 7] - r[k][:, 4], (result[:, 9] - result[:, 6]) / math.log(2)
        )
        torch.testing.assert_close(r[k].mean(1), torch.zeros(4))


@torch.inference_mode()
def test_all_queries_match_full_logits_even_after_references():
    v = tokenizer().vocab
    codec = sc.ScoreCodec(v)
    packed = []
    for bar in range(3):
        packed.extend([[v[k]] + [0] * 5 for k in ("Bar_None", "TimeSig_4/4")])
        for pos, pg, pitch in [(0, 0, 60), (bar, 33, 47 + bar), (bar, 33, 57)]:
            keys = (
                "MASK_None",
                f"Position_{pos}",
                f"Program_{pg}",
                f"Pitch_{pitch}",
                "Velocity_63",
                "Duration_0.2.4",
            )
            packed.append([v[k] for k in keys])
    (rows,) = codec.windows(np.array(packed, dtype=np.int16))
    (selection,) = vr.windows(rows)
    indices, masks = selection
    assert len(indices) == 2  # simultaneous then held, third comes after release
    assert masks[0, 0] and masks[1, 1]
    model = ScoreModel(
        len(codec.meters) - 1, 128, 64, 2, vertical=True, pointer=True
    ).eval()
    result = vr.measure(model, rows, selection)
    x = torch.tensor(rows, dtype=torch.long)[None]
    pitch = list(model.logits(model.hidden(x[:, :-1]), x[:, 1:]))[2]
    targets = x[0, indices, sc.B] - 1
    bits = torch.nn.functional.cross_entropy(pitch[0, indices - 1], targets) / math.log(
        2
    )
    assert result["gains"]["1"]["bits"] == pytest.approx(float(bits), abs=3e-6)
    assert result["gains"]["0"]["tv"] < 1e-6
    stats = vr.summarize({"a": result, "b": result})
    assert stats["queries"] == 4
    assert stats["gains"]["1"]["bits_change"]["mean"] == 0
