"""Optional sampling constraints measured from the untransposed training split."""

from collections import Counter

import numpy as np
import torch

from src import classical as cl
from src import score_codec as sc
from src.score_sampling import ScoreSampler


def observe(packed, codec, stats):
    """Pool pitch by instrument, count simultaneous attacks per individual player."""
    mask = packed[:, 0] == codec.note
    player = codec.program[packed[mask, 2]].astype(np.int64)
    pitches = codec.pitch[packed[mask, 3]].astype(np.int64) + 20
    bars = (packed[:, 0] == codec.bar).cumsum()[mask]
    tick = bars * (cl.POSITIONS + 1) + codec.position[packed[mask, 1]]
    for k in np.unique(player):
        patch = cl.SLOTS[k - 2][0]
        same = player == k
        played = pitches[same]
        _, width = np.unique(tick[same], return_counts=True)
        p = stats.setdefault(patch, {"low": 128, "high": -1, "attacks": 0, "notes": 0})
        p["low"] = min(p["low"], int(played.min()))
        p["high"] = max(p["high"], int(played.max()))
        p["attacks"] = max(p["attacks"], int(width.max()))
        p["notes"] += len(played)


def verify_limits(packed, codec, stats):
    played = {}
    observe(packed, codec, played)
    for patch, entry in played.items():
        bounds = stats[patch]
        if (
            entry["low"] < bounds["low"]
            or entry["high"] > bounds["high"]
            or entry["attacks"] > bounds["attacks"]
        ):
            raise ValueError(f"Outside the training limits for program {patch}")


def log_onset_mass(positions, start, end, temperature):
    """Log fraction of the forward onset probability inside [start, end)."""
    scores = positions[start : cl.POSITIONS].float() / temperature
    return scores[: end - start].logsumexp(0) - scores.logsumexp(0)


class MeterSampler(ScoreSampler):
    """Give an impossible next onset less weight when deciding to play another note."""

    def __init__(self, *args, meter_mass=False, **kwargs):
        super().__init__(*args, **kwargs)
        if meter_mass and self.state.codec.vocab != cl.vocabulary():
            raise ValueError("The duration grid is for the classical model")
        self.meter_mass = meter_mass
        self.hidden = None

    def choose(self, hidden):
        self.hidden = hidden
        return super().choose(hidden)

    def draw(self, scores, allowed, **kwargs):
        s = self.state
        if (
            self.meter_mass
            and not kwargs.get("field")
            and sc.NOTE in allowed
            and len(allowed) > 1
            and s.writing
            and s.position
        ):
            _, positions = self.model.attribute_step(
                self.model.project(self.hidden),
                0,
                torch.tensor(sc.NOTE, device=self.device),
            )
            # The normal decoder samples the event before it masks out late
            # positions. Account for that discarded probability at the event
            # head, then sample the position exactly as in the normal decoder.
            start = s.position - 1 + int(s.pitch == s.pitch_limit)
            t = self.policy.temperature
            log_mass = log_onset_mass(
                positions,
                start,
                s.codec.limits[s.meter],
                self.policy.note_temperature or t,
            )
            scores = scores.float().clone()
            scores[sc.NOTE] += t * log_mass
        return super().draw(scores, allowed, **kwargs)


class LimitedSampler(MeterSampler):
    """Only redraw an illegal choice. Keep the original RNG path up to that point."""

    def __init__(self, *args, stats, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            not stats
            or self.state.codec.vocab != cl.vocabulary()
            or self.trace is not None
        ):
            raise ValueError(
                "Use the plain classical decoder with trained limits and no trace"
            )
        self.bounds = {
            i: stats[p] for i, (p, _) in enumerate(cl.SLOTS, 2) if p in stats
        }
        self.last = max(self.bounds)
        self.rejections = Counter()
        self.first_change = None

    def full(self):
        s = self.state
        if not s.position or not s.writing:
            return False
        rule = self.bounds[s.program]
        if s.pitch + 20 >= rule["high"]:
            return True
        count = 0
        for r in reversed(s.rows):
            if r[sc.KIND] != sc.NOTE or r[sc.A] != s.position:
                break
            count += 1
        return count >= rule["attacks"]

    def draw(self, scores, allowed, **kwargs):
        choice = super().draw(scores, allowed, **kwargs)
        s = self.state
        kind, field = kwargs.get("kind"), kwargs.get("field", sc.KIND)
        if field == sc.KIND:
            if choice == sc.DECLARE and s.palette and s.palette[-1] >= self.last:
                reason = "last_instrument"
            elif (
                choice == sc.NOTE
                and self.full()
                and s.position == s.codec.limits[s.meter]
            ):
                reason = "last_tick"
            else:
                return choice
            keep = [k for k in allowed if k != choice]
        elif kind == sc.DECLARE and field == sc.A and choice not in self.bounds:
            keep = [k for k in allowed if k in self.bounds]
            reason = "instrument"
        elif kind == sc.NOTE and field == sc.A and choice == s.position and self.full():
            keep = [a for a in allowed if a > s.position]
            reason = "chord"
        elif kind == sc.NOTE and field == sc.B:
            rule = self.bounds[s.program]
            if rule["low"] <= choice + 20 <= rule["high"]:
                return choice
            keep = [b for b in allowed if rule["low"] <= b + 20 <= rule["high"]]
            reason = "pitch"
        else:
            return choice
        if self.first_change is None:
            self.first_change = len(s.rows)
        self.rejections[reason] += 1
        return super().draw(scores, keep, **kwargs)
