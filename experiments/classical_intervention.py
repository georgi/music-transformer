"""Does the motif readout direction affect the player's next copy decision?

Perturb only the final hidden state at the meter. Hold the first instrument
fixed and measure the probability mass of legal references at least eight bars
back. This is a local output intervention, not an intervention on the music.
"""

import numpy as np
import torch

from experiments.classical_motif_probe import interval
from src import score_codec as sc
from src.score_motif import MIN_LAG
from src.score_sampling import ScoreState


def first_choices(c, window, eligible):
    """Replay the causal sampler before each first instrument enters the bar."""
    state = ScoreState(c, continuation=window[0, sc.KIND] == sc.CONT)
    for i, row in enumerate(window[1:].tolist(), 1):
        if (
            row[sc.KIND] == sc.TRACK
            and window[i - 1, sc.KIND] == sc.BAR
            and eligible[state.bar - 1]
        ):
            legal = np.asarray(state.options_b(sc.TRACK, row[sc.A])) - sc.NEW
            if row[sc.B] - sc.NEW not in legal:
                raise ValueError("Sampler would forbid this reference")
            if legal.max() >= MIN_LAG:
                yield i, state.bar - 1, legal
        out = state.push(*row[:5])
        if out[sc.LINK] != row[sc.LINK]:
            raise ValueError("Mismatched reference history")


class Intervention:
    def __init__(self, model, controls=16):
        self.model = model
        w = model.motif.head.weight[0].detach().float()
        if w.norm() < 1e-6:
            raise ValueError("Untrained readout")
        # A symmetric change of half a logit on each side. Compare with
        # fixed, equal-norm directions orthogonal to the learned readout.
        rng = torch.Generator().manual_seed(971)
        rand = torch.randn(controls, len(w), generator=rng).to(w)
        axis = w / w.norm()
        rand -= (rand @ axis)[:, None] * axis
        unit = torch.cat((axis[None], torch.nn.functional.normalize(rand)))
        self.delta = unit * (0.5 / w.norm())
        self.records = []
        self.groups = []

    @torch.inference_mode()
    def observe(self, group, c, window, states, eligible, onset, recent):
        choices = list(first_choices(c, window, eligible))
        if not choices:
            return
        rows, bars, options = zip(*choices, strict=True)
        rows, bars = np.array(rows), np.array(bars)
        target = torch.as_tensor(window[rows], device=states.device, dtype=torch.long)
        h = states[0, torch.as_tensor(rows - 1, device=states.device)].float()
        allow = np.zeros((len(rows), sc.MAX_LAG + 1), dtype=bool)
        for i, ids in enumerate(options):
            allow[i, ids] = True
        allow = torch.as_tensor(allow, device=states.device)
        move = self.delta
        batch = torch.cat((h[None], h + move[:, None], h - move[:, None]))
        args = target.expand(len(batch), -1, -1)
        # B depends only on the kind and instrument, before the lag is chosen.
        logits = self.model.logits(batch, args)
        for _ in range(sc.B + 1):
            z = next(logits)
        legal = (z[..., : sc.MAX_LAG + 1].float() / 0.95).masked_fill(
            ~allow, -torch.inf
        )
        p = legal.softmax(-1)[..., MIN_LAG:].sum(-1)
        up, down = p[1:].chunk(2)
        heard = self.model.motif.head(h).squeeze(-1).sigmoid()
        copied = target[:, sc.B] - sc.NEW >= MIN_LAG
        values = (
            torch.column_stack(
                (
                    heard,
                    copied,
                    p[0],
                    up[0],
                    down[0],
                    move[0].norm() / h.norm(dim=1),
                    (up[1:] - down[1:]).T,
                )
            )
            .cpu()
            .numpy()
        )
        self.records.append(np.column_stack((onset[bars], recent[bars], values)))
        self.groups.extend([group] * len(bars))

    def report(self):
        if not self.records:
            return {}
        # Aggregate probabilities and their paired differences in the same
        # precision. Float32 means can erase a small but measurable contrast.
        data = np.concatenate(self.records, dtype=np.float64)
        groups = np.asarray(self.groups)
        out = {}
        for name, mask in (
            ("all", np.ones(len(data), bool)),
            ("no_recent_return", data[:, 1] == 0),
            ("recent_return", data[:, 1] == 1),
            ("actual_onset", data[:, 0] == 1),
        ):
            x = data[mask]
            if not len(x):
                continue
            effect = x[:, 5] - x[:, 6]
            control = x[:, 8:].mean(0)
            out[name] = {
                "bars": len(x),
                "groups": len(set(groups[mask])),
                "head_estimate": float(x[:, 2].mean()),
                "onset_rate": float(x[:, 0].mean()),
                "actual_copy": float(x[:, 3].mean()),
                "expected_copy": float(x[:, 4].mean()),
                "up": float(x[:, 5].mean()),
                "down": float(x[:, 6].mean()),
                "difference": interval(effect, groups[mask]),
                "median_relative_norm": float(np.median(x[:, 7])),
                "control_differences": control.tolist(),
            }
        return out
