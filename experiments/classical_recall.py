"""Separate entering an exact reprise from choosing its source, given real music."""

import math

import numpy as np
import torch

from experiments.classical_intervention import first_choices
from experiments.classical_motif_probe import interval
from experiments.classical_motifs import recent_return
from src import score_codec as sc
from src.score_motif import MIN_LAG, expected_events, matches


class Recall:
    """Score only the part-reference decision. The instrument is supplied."""

    def __init__(self, model):
        self.model = model
        self.rows = []
        self.groups = []
        self.lag_bits = 0.0
        self.parts = 0

    @torch.inference_mode()
    def collect(self, c, group, section, window, states):
        track = np.flatnonzero(window[:, sc.KIND] == sc.TRACK)
        if not len(track):
            return
        target = torch.as_tensor(window[track], device=states.device, dtype=torch.long)
        idx = torch.as_tensor(track - 1, device=states.device)
        logits = self.model.logits(states.index_select(1, idx), target[None])
        for _ in range(sc.B + 1):
            scores = next(logits)
        z = scores[0, :, : sc.MAX_LAG + 1].double()
        truth = target[:, sc.B] - sc.NEW
        self.lag_bits += float(
            torch.nn.functional.cross_entropy(z, truth, reduction="sum")
        ) / math.log(2)
        self.parts += len(track)

        # As in the original intervention, restrict to meter queries where
        # repetition is possible and a legal distant part is available.
        n = int((window[:, sc.KIND] == sc.BAR).sum())
        bars = (section[:, 0] == c.bar).cumsum()[section[:, 0] == c.note] - 1
        possible, _, _, completed = matches(expected_events(section, c)[0], bars, n)
        choices = list(first_choices(c, window, possible.any(1)))
        if not choices:
            return
        indices, bars, options = zip(*choices, strict=True)
        pos = np.searchsorted(track, indices)
        observed = truth[pos].cpu()
        legal = torch.zeros((len(pos), sc.MAX_LAG + 1), dtype=torch.bool)
        for j, available in enumerate(options):
            legal[j, available] = True
        # Same temperature and legal actions as the generation study.
        logp = (z[pos].cpu() / 0.95).masked_fill(~legal, -torch.inf).log_softmax(-1)
        old = observed >= MIN_LAG
        distant = logp[:, MIN_LAG:]
        mass = distant.logsumexp(-1)
        gate = torch.where(old, mass, logp[:, :MIN_LAG].logsumexp(-1))
        chosen = logp.gather(1, observed[:, None]).flatten()
        conditional = (mass - chosen) / math.log(2)
        exact = distant.argmax(-1) + MIN_LAG == observed
        count = legal[:, MIN_LAG:].sum(-1)
        recent = recent_return(completed, window)[np.array(bars)]
        self.groups.extend([group] * len(pos))
        self.rows.append(
            np.column_stack(
                (
                    recent,
                    old,
                    mass.exp(),
                    -gate / math.log(2),
                    count,
                    conditional,
                    exact,
                )
            )
        )

    def report(self, stats):
        result = {
            "parts": self.parts,
            "lag_bits_per_note": self.lag_bits / stats["notes"],
            "groups": {},
        }
        result["pitch_bits_per_note"] = (
            stats["fields"]["lag_or_pitch"] - result["lag_bits_per_note"]
        )
        if not self.rows:
            return result
        recent, old, prob, bits, count, source_bits, correct = np.concatenate(
            self.rows
        ).T
        labels = np.asarray(self.groups)
        for key, selected in (("no_cue", recent == 0), ("cue", recent == 1)):
            if not selected.any():
                continue
            source = selected & (old == 1) & (count > 1)
            info = {
                "choices": int(selected.sum()),
                "observed": float(old[selected].mean()),
                "predicted": float(prob[selected].mean()),
                "decision_bits": interval(bits[selected], labels[selected]),
                "multiple_sources": int(source.sum()),
            }
            if source.any():
                info["correct_source"] = interval(correct[source], labels[source])
                info["source_bits"] = interval(source_bits[source], labels[source])
            result["groups"][key] = info
        return result
