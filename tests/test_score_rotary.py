import pytest
import torch

from src import score_codec as sc
from src.score_rotary import ScoreRotary


@pytest.mark.parametrize("mode", ["clock", "pitch"])
def test_relative_coordinates_and_interleaving(mode):
    rows = torch.zeros(2, 2, sc.COLUMNS, dtype=torch.long)
    rows[..., sc.KIND] = sc.NOTE
    rows[..., sc.PROGRAM] = 2
    rows[0, :, sc.A] = torch.tensor([2, 8])
    rows[0, :, sc.B] = torch.tensor([36, 41])
    rows[0, :, sc.MEASURE] = torch.tensor([3, 5])
    rows[1] = rows[0]
    rows[1, :, sc.A] += 1
    rows[1, :, sc.B] += 4
    rows[1, :, sc.MEASURE] += 8
    rope = ScoreRotary(64, mode)
    h = torch.zeros(2, 2, 512)
    c, s = rope(h, torch.tensor([0, 5]), rows)
    # Differences are invariant to a transposition or a common time shift.
    z = torch.complex(c, s)
    relative = z[:, 1] * z[:, 0].conj()
    torch.testing.assert_close(relative[0], relative[1], rtol=0, atol=6e-6)
    torch.testing.assert_close(c[..., :32], c[..., 32:])
    # Changing token distance alone does not affect the musical axes.
    c2, s2 = rope(h, torch.tensor([0, 61]), rows)
    assert not torch.equal(c[..., :16], c2[..., :16])
    torch.testing.assert_close(s[..., 16:32], s2[..., 16:32])
    rows[..., sc.PROGRAM] = sc.DRUM
    cdrum, _ = rope(h, torch.tensor([0, 5]), rows)
    rows[..., sc.B] += 4
    other, _ = rope(h, torch.tensor([0, 5]), rows)
    torch.testing.assert_close(cdrum, other)
    assert (not torch.equal(c, cdrum)) == (mode == "pitch")
