"""Incremental, constrained sampling for the track-wise score model."""

from dataclasses import dataclass

import numpy as np
import torch
from transformers.cache_utils import Cache, DynamicLayer

from . import outline as ol
from . import score_binding as sb
from . import score_codec as sc
from . import score_echo as se
from . import score_onsets as so
from . import score_profile as sr
from . import score_vertical as sv
from .score_reprise import RepriseCodec


class _AppendLayer(DynamicLayer):
    """Keep contiguous capacity but expose only written keys and values.

    The ordinary dynamic cache copies the entire prefix on each step. This
    layer is private to one run at a fixed batch size, with no beam search,
    batch changes, truncation or device transfers.
    """

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def update(self, key_states, value_states, cache_kwargs=None):
        begin = self.get_seq_length()
        end = begin + key_states.size(-2)
        if end > self.limit:
            raise ValueError("Exceeded the score context")
        if not self.is_initialized:
            self.lazy_initialization(key_states)
            shape = (*key_states.shape[:-2], self.limit, key_states.size(-1))
            self._keys = key_states.new_empty(shape)
            self._values = value_states.new_empty(shape)
        self._keys[..., begin:end, :].copy_(key_states)
        self._values[..., begin:end, :].copy_(value_states)
        self.keys = self._keys[..., :end, :]
        self.values = self._values[..., :end, :]
        return self.keys, self.values

    def reset(self):
        if self.is_initialized:
            self.keys = self._keys[..., :0, :]
            self.values = self._values[..., :0, :]


def append_cache(model, limit=None):
    return Cache(
        layers=[_AppendLayer(limit or model.context) for _ in model.backbone.layers]
    )


class ScoreState:
    """Derive all side information solely from already sampled fields."""

    def __init__(self, codec, *, references=True, continuation=False, vertical=False):
        self.codec = codec
        self.references = references
        self.rows = [[sc.CONT if continuation else sc.BOS] + [0] * (sc.COLUMNS - 1)]
        self.palette = []
        self.outline = isinstance(codec, ol.OutlineCodec)
        self.passage = sb.Passage() if isinstance(codec, sb.PassageCodec) else None
        self.reprise = isinstance(codec, RepriseCodec)
        self.pattern = 0
        self.guide = []
        self.profile = 0
        self.reuse = [0, 0, 0]
        self.length = self.bar = self.meter = self.program = 0
        self.root = self.notes = self.position = self.pitch = 0
        self.writing = False
        self.history = {}
        self.sizes = {}
        self.returns = {}
        self.active = sv.ActiveNotes() if vertical else None

    @property
    def ended(self):
        return self.rows[-1][sc.KIND] in (sc.EOS, sc.MORE)

    @property
    def pitch_limit(self):
        return sc.DRUMS if self.program == sc.DRUM else sc.PITCHES

    def borrowed(self):
        if self.pattern:
            played = self.sizes[self.root]
            if played < self.sizes[self.pattern]:
                return self.rows[self.pattern + 1 + played]
        return None

    def kinds(self):
        previous = self.rows[-1][sc.KIND]
        if self.ended:
            return []
        if not self.length:
            return [sc.PLAN]
        if previous in (sc.PLAN, sc.DECLARE):
            out = [ol.OUTLINE if self.outline else sc.BAR] if self.palette else []
            if not self.palette or self.palette[-1] < self.codec.last_program:
                out.append(sc.DECLARE)
            return out
        if previous == ol.OUTLINE:
            return [ol.OUTLINE] if len(self.guide) < self.length else [sc.BAR]
        if self.pattern and self.borrowed() is not None:
            return [sc.NOTE]
        if self.writing and self.position == 0:
            return [sc.NOTE]
        kinds = []
        if (
            self.writing
            and not self.pattern
            and (
                self.position < self.codec.limits[self.meter]
                or self.pitch < self.pitch_limit
            )
        ):
            kinds.append(sc.NOTE)
        if self.program < self.palette[-1]:
            kinds.append(sc.TRACK)
        if self.bar < self.length:
            kinds.append(sc.BAR)
        elif self.notes:
            kinds.extend((sc.EOS, sc.MORE))
        return sorted(kinds)

    def options_a(self, kind):
        if kind == sc.PLAN:
            return range(1, sc.MAX_BARS + 1)
        if kind == sc.DECLARE:
            return range(
                self.palette[-1] + 1 if self.palette else self.codec.first_program,
                self.codec.last_program + 1,
            )
        if kind == sc.BAR:
            return range(1, len(self.codec.meters))
        if kind == sc.TRACK:
            return [p for p in self.palette if p > self.program]
        if kind == sc.NOTE:
            if self.pattern:
                return [self.borrowed()[sc.A]]
            lo = max(1, self.position + (self.pitch == self.pitch_limit))
            return range(lo, self.codec.limits[self.meter] + 1)
        if kind == ol.OUTLINE:
            return [sc.NEW] + [
                sc.NEW + i
                for i, r in enumerate(reversed(self.guide[-sc.MAX_LAG :]), 1)
                if r[sc.B] != ol.NO_TONE
            ]
        raise ValueError("This event has no first attribute")

    def options_b(self, kind, a):
        if kind == sc.BAR and self.passage:
            return self.passage.options(self.length, a)
        if kind == sc.PLAN and self.codec.profile:
            return range(1, len(sr.PAIRS) + 1)
        if kind == ol.OUTLINE:
            if self.palette == [sc.DRUM]:
                return [ol.NO_TONE]
            return range(1 if a == sc.NEW else 2, ol.HARMONIES + 1)
        if kind == sc.NOTE:
            if self.pattern:
                return [self.borrowed()[sc.B]]
            return range(
                self.pitch + 1 if a == self.position else 1, self.pitch_limit + 1
            )
        if kind != sc.TRACK:
            raise ValueError("This event has no second attribute")
        # Each distinct part can be named only by its latest occurrence.
        result = [sc.NEW]
        if self.references:
            used = set()
            for lag in range(1, min(self.bar - 1, sc.MAX_LAG) + 1):
                old = self.history.get((self.bar - lag, a, self.meter))
                if old is not None and old not in used:
                    result.append(sc.NEW + lag)
                    used.add(old)
        return result

    def instrument_options(self, harmony):
        if harmony == ol.NO_TONE:
            return [1, 2] if sc.DRUM in self.palette else [1]
        return range(2, min(len(self.palette) + 1, sc.DYNAMICS) + 1)

    @staticmethod
    def density_options(instruments):
        if instruments == 1:
            return [1]
        low = int(np.searchsorted(ol.DENSITY_EDGES, instruments - 1, side="right")) + 1
        return range(low, ol.DENSITIES + 1)

    def allows(self, kind, a, b, velocity, duration):
        """Check all five fields against the same support used by the sampler."""
        if kind not in self.kinds():
            return False
        if kind in (sc.EOS, sc.MORE):
            return not any((a, b, velocity, duration))
        if a not in self.options_a(kind):
            return False
        if (
            kind in (ol.OUTLINE, sc.NOTE, sc.TRACK)
            or (kind == sc.BAR and self.passage)
            or (kind == sc.PLAN and self.codec.profile)
        ):
            if b not in self.options_b(kind, a):
                return False
        elif b:
            return False
        if kind == ol.OUTLINE:
            return velocity in self.instrument_options(
                b
            ) and duration in self.density_options(velocity)
        if kind == sc.NOTE:
            return 1 <= velocity <= sc.DYNAMICS and 1 <= duration <= sc.DURATIONS
        if self.reprise and kind == sc.TRACK and b == sc.NEW and a != sc.DRUM:
            return velocity in self.options_b(kind, a) and not duration
        return not (velocity or duration)

    def reference_features(self, program, choices, *, min_lag=1):
        """Return counts and outline matches for *already written* parts.

        If the planned source was itself a reference, the legal choice is
        its most recent occurrence. Match on the part's root. The threshold
        is on the planned distance, before resolving aliases.
        """
        goal = None
        if self.outline or self.passage:
            lag = (
                self.passage.lag
                if self.passage
                else self.guide[self.bar - 1][sc.A] - sc.NEW
            )
            if lag >= min_lag:
                goal = self.history.get((self.bar - lag, program, self.meter))
        out = np.zeros((len(choices), 2), dtype=np.int16)
        for i, choice in enumerate(choices):
            lag = choice - sc.NEW
            if lag:
                root = self.history[self.bar - lag, program, self.meter]
                out[i] = self.returns.get(root, 0), int(root == goal)
        return out

    def push(self, kind, a=0, b=0, velocity=0, duration=0):
        """Append one legal event. The caller chooses from the options above."""
        row = [kind, a, b, velocity, duration] + [0] * (sc.COLUMNS - 5)
        if kind == sc.PLAN:
            self.length = a
            self.profile = b
        elif kind == sc.DECLARE:
            self.palette.append(a)
        elif kind == ol.OUTLINE:
            self.guide.append(row)
            row[sc.MEASURE] = len(self.guide)
            row[sc.LEFT] = min(sc.FINAL_BARS + 1, self.length - len(self.guide) + 1)
        elif kind == sc.BAR:
            self.bar += 1
            if self.passage:
                self.passage.start_bar(a, b)
            self.pattern = 0
            if self.active is not None:
                self.active.clear()
            self.meter = a
            self.program = 0
            self.writing = False
        elif kind == sc.TRACK:
            self.pattern = 0
            if self.reprise and velocity > sc.NEW:
                self.pattern = self.history[
                    self.bar - (velocity - sc.NEW), a, self.meter
                ]
            if a != sc.DRUM:
                self.reuse[0] += 1
                if b > sc.NEW:
                    self.reuse[1 + int(b - sc.NEW >= 8)] += 1
            row[sc.PROGRAM] = self.program = a
            self.position = self.pitch = 0
            self.writing = b == sc.NEW
            if self.writing:
                self.root = len(self.rows)
                self.sizes[self.root] = 0
            else:
                self.root = self.history[self.bar - (b - sc.NEW), a, self.meter]
                row[sc.LINK] = self.root
                row[sc.COUNT] = self.sizes[self.root]
                if self.active is not None and a != sc.DRUM:
                    self.active.restore(self.rows, self.root, row[sc.COUNT])
                if b - sc.NEW >= 8:
                    self.returns[self.root] = 1 + self.returns.get(self.root, 0)
            self.history[self.bar, a, self.meter] = self.root
        elif kind == sc.NOTE:
            self.position, self.pitch = a, b
            if self.active is not None and self.program != sc.DRUM:
                self.active.add(a, b, duration)
            row[sc.PROGRAM] = self.program
            row[sc.LINK] = self.root
            row[sc.COUNT] = 1
            self.sizes[self.root] += 1
        if kind in (sc.BAR, sc.TRACK, sc.NOTE):
            row[sc.MEASURE] = self.bar
            row[sc.LEFT] = min(sc.FINAL_BARS + 1, self.length - self.bar + 1)
        self.notes += row[sc.COUNT]
        self.rows.append(row)
        return row


def latest_lags(history, bar, program, meter):
    """Resolve each earlier occurrence to its most recent legal name."""
    names = [-1] * (sc.MAX_LAG + 1)
    names[0] = 0
    latest = {}
    for lag in range(1, min(bar, sc.MAX_LAG + 1)):
        root = history.get((bar - lag, program, meter))
        if root is not None:
            names[lag] = latest.setdefault(root, lag)
    return names


def merge_lags(logits, names, temperature):
    """Sum the tempered mass of aliases of the very same part.

    Absent instruments and meter mismatches contribute no probability. The
    emitted reference remains the canonical lag used by the training codec.
    """
    group = names.clamp_min(0)
    z = (logits / temperature).masked_fill(names < 0, -torch.inf)
    top = torch.full_like(z, -torch.inf).scatter_reduce_(-1, group, z, "amax")
    extra = (z - top.gather(-1, group)).masked_fill(~z.isfinite(), -torch.inf).exp()
    sums = torch.zeros_like(z).scatter_add_(-1, group, extra)
    # Keep one-member classes bit-identical to the ordinary sampler.
    merged = temperature * (top + sums.log())
    count = torch.zeros_like(names).scatter_add_(-1, group, (names >= 0).long())
    return torch.where(count == 1, logits, merged)


@dataclass(frozen=True)
class Policy:
    temperature: float = 0.95
    note_temperature: float | None = None
    # Positive biases increase copy probability relative to a newly written part.
    copy_bias: float = 0.0
    references: bool = True
    length: int | None = None
    distant_bias: float = 0.0
    revisit_cost: float = 0.0
    alignment_bias: float = 0.0
    alignment_min_lag: int = 1
    lag_pooling: str | None = None
    # Limit only the distant bonus and its repeated-use cost by instrument.
    distant_scope: str | None = None
    chord_tail: str | None = None
    passage_bias: float = 0.0

    def __post_init__(self):
        if self.chord_tail not in (None, "lakh", "lakh-beat"):
            raise ValueError("Unknown onset width distribution")
        if not self.temperature > 0 or (
            self.note_temperature is not None and not self.note_temperature > 0
        ):
            raise ValueError("Temperatures must be positive")
        if self.length is not None and not 1 <= self.length <= sc.MAX_BARS:
            raise ValueError("Unsupported score length")
        for value in (
            self.temperature,
            self.note_temperature,
            self.copy_bias,
            self.distant_bias,
            self.revisit_cost,
            self.alignment_bias,
            self.passage_bias,
        ):
            if value is not None and not np.isfinite(value):
                raise ValueError("Sampling settings must be finite")
        if self.revisit_cost < 0:
            raise ValueError("Revisit cost must not be negative")
        if not 1 <= self.alignment_min_lag <= sc.MAX_LAG:
            raise ValueError("Invalid minimum planned distance")
        if self.lag_pooling is not None and (
            self.lag_pooling != "aliases" or not self.references
        ):
            raise ValueError("Use aliases with a reference-capable checkpoint")
        if self.distant_scope is not None and (
            self.distant_scope not in ("drums", "pitched")
            or not self.references
            or not (self.distant_bias or self.revisit_cost)
        ):
            raise ValueError("Choose drums or pitched for a distant adjustment")

    @property
    def needs_history(self):
        return bool(self.revisit_cost or self.alignment_bias)

    def adjust_references(self, logits, lag, features=None, *, program=None):
        logits = logits + (lag > 0) * self.copy_bias
        distant = lag >= 8 if self.distant_bias or self.revisit_cost else None
        if self.distant_scope is not None:
            if program is None:
                raise ValueError("Supply the current instrument for a scoped bias")
            apply = (
                (program == sc.DRUM)
                if self.distant_scope == "drums"
                else (program > sc.DRUM)
            )
            if torch.is_tensor(apply):
                if apply.shape != logits.shape[:-1]:
                    raise ValueError("Expected one program per reference decision")
                apply = apply[..., None]
            distant = distant & apply
        if self.distant_bias:
            logits = logits + distant * self.distant_bias
        if self.needs_history:
            if features is None:
                raise ValueError("Supply the history of allowed references")
            counts, matched = features.unbind(-1)
            if self.revisit_cost:
                logits = logits - distant * counts.clamp(max=3) * self.revisit_cost
            if self.alignment_bias:
                logits = logits + matched * self.alignment_bias
        return logits


class ScoreSampler:
    def __init__(
        self, model, codec, seed, policy=Policy(), *, trace=False, reserve=True
    ):
        self.model = model
        self.policy = policy
        self.device = model.a_start.device
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        if model.vertical:
            sv.verify_vocabulary(codec)
        self.state = ScoreState(
            codec, references=policy.references, vertical=bool(model.vertical)
        )
        if self.state.outline != (model.outline is not None):
            raise ValueError("Outline mismatch between checkpoint and codec")
        if bool(self.state.passage) != model.passage:
            raise ValueError("Passage mismatch between checkpoint and codec")
        if policy.passage_bias and not (self.state.passage and policy.references):
            raise ValueError("A passage bonus needs a player with four-bar cues")
        if self.state.reprise != (model.reprise is not None):
            raise ValueError("Reprise mismatch between checkpoint and codec")
        if codec.profile != (model.profile is not None):
            raise ValueError("Profile mismatch between checkpoint and codec")
        if policy.alignment_bias and not (self.state.outline or self.state.passage):
            raise ValueError("An outline or passage is required to align a reference")
        if policy.chord_tail and (model.onsets or model.echo or model.reprise):
            raise ValueError("Use the chord tail only with the ordinary position head")
        self.cache = (append_cache(model), None, {}) if reserve else None
        self.trace = [] if trace else None
        self.pending = 0
        self.limit = model.context

    def prime(self, prefix):
        """Continue a fixed score through its latest BAR with fresh suffix RNG.

        Include the meter row of the first bar to be generated. For an outline
        checkpoint include its complete original outline. This does not sample,
        and any requested traces start with the first new decision.
        """
        x = np.asarray(prefix)
        if (
            len(self.state.rows) != 1
            or x.ndim != 2
            or x.shape[1] != sc.COLUMNS
            or not 4 <= len(x) < self.model.context
            or x[-1, sc.KIND] != sc.BAR
            or not np.issubdtype(x.dtype, np.integer)
        ):
            raise ValueError("Use a fresh sampler and an integer prefix through BAR")
        codec = self.state.codec
        codec.decode(x, partial=True)
        state = ScoreState(
            codec,
            references=self.policy.references,
            continuation=x[0, 0] == sc.CONT,
            vertical=bool(self.model.vertical),
        )
        if x[0].tolist() != state.rows[0]:
            raise ValueError("Unexpected start row")
        for i, row in enumerate(x[1:].tolist(), 1):
            if not state.allows(*row[:5]) or state.push(*row[:5]) != row:
                raise ValueError(f"Unreachable event or inconsistent state at {i}")
        if self.policy.length is not None and self.policy.length != state.length:
            raise ValueError("The fixed length disagrees with the prefix")
        past = self.cache[0] if self.cache is not None else None
        self.cache = self.model.prefill(x[:-1], past=past)
        self.state = state
        return self

    def draw(self, scores, allowed, *, kind=None, field=0, program=None, shift=None):
        # Event indices start at zero, attributes at one.
        if not len(allowed):
            raise ValueError(f"No valid output at event {len(self.state.rows)}")
        ids = torch.as_tensor(list(allowed), device=self.device)
        raw = scores.float()
        offset = int(field != 0)
        temp = self.policy.temperature
        if kind == sc.NOTE and self.policy.note_temperature is not None:
            temp = self.policy.note_temperature
        source = raw
        if (
            self.policy.lag_pooling
            and field == sc.B
            and kind == sc.TRACK
            and program != sc.DRUM
        ):
            s = self.state
            names = latest_lags(s.history, s.bar, program, s.meter)
            source = merge_lags(raw, torch.tensor(names, device=self.device), temp)
        logits = source[ids - offset]
        if field == sc.B and kind == sc.BAR and self.policy.passage_bias:
            logits = logits + (ids > sc.NEW) * self.policy.passage_bias
        if field == sc.B and kind == sc.TRACK:
            features = None
            if self.policy.needs_history:
                features = torch.as_tensor(
                    self.state.reference_features(
                        program, allowed, min_lag=self.policy.alignment_min_lag
                    ),
                    device=self.device,
                )
            logits = self.policy.adjust_references(
                logits, ids - sc.NEW, features, program=program
            )
        scaled = logits / temp
        if shift is not None:
            if torch.is_tensor(shift):
                scaled = scaled + shift
            else:
                index, change = shift
                scaled = scaled + (ids == index) * change
        probs = scaled.softmax(-1)
        choice = (
            int(torch.multinomial(probs, 1, generator=self.rng))
            if len(allowed) > 1
            else 0
        )
        if self.trace is not None:
            # Compare constrained sampling with the same class support as
            # the training logits. Untrained padding classes have no mass.
            if field == sc.A:
                raw = raw.masked_fill(self.model.a_invalid[kind], -1e4)
            if field == sc.B:
                group = (
                    3
                    if kind == ol.OUTLINE
                    else (
                        1 + int(self.state.program == sc.DRUM) if kind == sc.NOTE else 0
                    )
                )
                raw = raw.masked_fill(
                    self.model.b_invalid[4 if kind == sc.PLAN else group], -1e4
                )
            if field == sc.DURATION and kind == ol.OUTLINE:
                raw = raw[: ol.DENSITIES]
            legal = raw.softmax(-1)[ids - offset].sum()
            self.trace.append(
                (
                    len(self.state.rows),
                    field,
                    int(allowed[choice]),
                    float(legal),
                    float(probs[choice]),
                    float(-torch.special.xlogy(probs, probs).sum() / np.log(2)),
                )
            )
        return int(allowed[choice])

    def chord_adjustment(self, hidden, event, kinds):
        s = self.state
        if sc.NOTE not in kinds:
            return None
        exhausted = s.pitch == s.pitch_limit
        extra = -1 if exhausted else so.excess_width(s.rows)
        beat = so.excess_beat(s.rows) if self.policy.chord_tail == "lakh-beat" else -1
        first = s.position + int(exhausted)
        slots = 4 * ((s.position - 1) // 4 + 1) - first + 1
        if extra < 0 and (beat < 0 or slots <= 0):
            return None
        # A rare decision. Evaluate just the first field conditional on NOTE,
        # before drawing whether to write another note at all.
        token = torch.tensor(sc.NOTE, device=self.device)
        _, scores = self.model.attribute_step(self.model.project(hidden), 0, token)
        t = self.policy.temperature
        event = event.float() / t
        others = [k for k in kinds if k != sc.NOTE]
        position = scores[first - 1 : s.codec.limits[s.meter]].float()
        position = position / (self.policy.note_temperature or t)
        note, stop = event[sc.NOTE], event[others].logsumexp(0)
        if extra >= 0:
            a, b = so.tail_shift(
                note,
                stop,
                position[0],
                position[1:].logsumexp(0),
                torch.tensor(extra, device=self.device),
            )
            if beat < 0:
                return a, b
        # First limit a single chord, then the larger set of positions.
        # This second projection preserves the odds within each set, so it
        # can only decrease the mass of the already bounded single chord.
        change = torch.zeros_like(position)
        if extra >= 0:
            change[0] = b
            note = note + a
            position = position + change
        beat_a, beat_b = so.tail_shift(
            note,
            stop,
            position[:slots].logsumexp(0),
            position[slots:].logsumexp(0),
            torch.tensor(beat, device=self.device),
            decay=2,
        )
        change[:slots] += beat_b
        return (a + beat_a if extra >= 0 else beat_a), change

    @torch.inference_mode()
    def advance(self):
        s, model = self.state, self.model
        if s.ended:
            raise ValueError("Score is complete")
        hidden, self.cache = model.step(s.rows[-1], self.cache)
        return self.choose(hidden)

    @torch.inference_mode()
    def choose(self, hidden):
        """Draw one event given the state after the last realized row."""
        s, model = self.state, self.model
        if s.ended:
            raise ValueError("Score is complete")
        kinds = s.kinds()
        if model.onsets and s.writing and s.position:
            if self.pending:
                kinds = [sc.NOTE]
            elif s.position == s.codec.limits[s.meter]:
                kinds = [k for k in kinds if k != sc.NOTE]
        event = model.event_head(hidden)
        tail = (
            self.chord_adjustment(hidden, event, kinds)
            if self.policy.chord_tail
            else None
        )
        if tail is None:
            kind = self.draw(event, kinds)
        else:
            kind = self.draw(event, kinds, shift=(sc.NOTE, tail[0]))
        if kind in (sc.EOS, sc.MORE):
            return s.push(kind)
        state = model.project(hidden)
        source = se.SuggestedPart(s) if kind == sc.NOTE and model.echo else None

        def attribute(i, value, options, program=None):
            nonlocal state
            token = torch.tensor(value, device=self.device, dtype=torch.long)
            state, scores = model.attribute_step(state, i, token)
            if i == 2 and kind == sc.TRACK and model.reprise:
                scores = model.reprise.choice(state)
            if source:
                hint = source.hint(i + 1, a if i else 0, b if i >= 2 else 0)
                scores = model.echo.step(scores, state, i + 1, hint)
            if i == 1 and model.pointer and kind == sc.TRACK:
                scores = model.pointer.step(scores, state, self.cache[2], s.bar, a)
            if i == 1 and model.binding and kind == sc.TRACK:
                scores = model.binding.step(scores, state, s, a, options)
            if i == 1 and model.profile and kind == sc.TRACK:
                scores = model.profile.step(scores, s, a)
            if i == 1 and model.vertical and kind == sc.NOTE and s.program != sc.DRUM:
                masks = torch.tensor(s.active.at(a), device=self.device)
                scores = model.vertical(scores, state, masks)
            if tail is not None and kind == sc.NOTE and i == 0:
                return self.draw(
                    scores,
                    options,
                    kind=kind,
                    field=sc.A,
                    shift=tail[1] if tail[1].ndim else (s.position, tail[1]),
                )
            return self.draw(scores, options, kind=kind, field=i + 1, program=program)

        allowed = s.options_a(kind)
        if kind == sc.NOTE and model.onsets:
            # A new group must advance in time. A committed group cannot
            # change instrument or position until all its pitches are played.
            allowed = (
                [s.position]
                if self.pending
                else range(s.position + 1, s.codec.limits[s.meter] + 1)
            )
        if kind == sc.PLAN and self.policy.length is not None:
            allowed = [self.policy.length]
        a = attribute(0, kind, allowed)
        if kind == sc.PLAN and model.profile:
            b = attribute(1, a + int(model.a_start[kind]), s.options_b(kind, a))
            return s.push(kind, a, b)
        if kind == sc.BAR and s.passage:
            options = s.options_b(kind, a)
            # Zero is the absence of a choice, not a sampled field.
            b = attribute(1, a + int(model.a_start[kind]), options) if options[0] else 0
            return s.push(kind, a, b)
        if kind not in (sc.NOTE, sc.TRACK, ol.OUTLINE):
            return s.push(kind, a)
        options = s.options_b(kind, a)
        if kind == sc.NOTE and model.onsets:
            if not self.pending:
                pos = torch.tensor(a + int(model.a_start[kind]), device=self.device)
                pg = torch.tensor(model.pg + s.program, device=self.device)
                sizes = model.onsets.predict(
                    state,
                    model.attribute(pos),
                    model.attribute(pg),
                    torch.tensor(s.program, device=self.device),
                )
                maximum = min(s.pitch_limit, self.limit - len(s.rows))
                self.pending = self.draw(
                    sizes, range(1, maximum + 1), kind=kind, field=so.SIZE
                )
            state = model.onsets(state, torch.tensor(self.pending, device=self.device))
            self.pending -= 1
            # Sorted pitches must leave enough headroom to complete the group.
            options = range(options.start, options.stop - self.pending)
        b = attribute(1, a + int(model.a_start[kind]), options, program=a)
        if kind == sc.TRACK:
            if model.reprise and b == sc.NEW and a != sc.DRUM:
                source = attribute(2, model.ref + b, options, program=a)
                return s.push(kind, a, b, source)
            return s.push(kind, a, b)
        if kind == ol.OUTLINE:
            instruments = attribute(2, model.harmony + b, s.instrument_options(b))
            density = attribute(
                3, model.instruments + instruments, s.density_options(instruments)
            )
            return s.push(kind, a, b, instruments, density)
        pitch_base = model.drum if s.program == sc.DRUM else model.melodic
        velocity = attribute(2, pitch_base + b, range(1, sc.DYNAMICS + 1))
        duration = attribute(3, model.velocity + velocity, range(1, sc.DURATIONS + 1))
        return s.push(kind, a, b, velocity, duration)

    def generate(self, limit=None):
        limit = self.model.context if limit is None else limit
        if not max(3, len(self.state.rows)) <= limit <= self.model.context:
            raise ValueError("Invalid generation budget")
        self.limit = limit
        while not self.state.ended and len(self.state.rows) < limit:
            self.advance()
        return np.asarray(self.state.rows, dtype=np.int16)
