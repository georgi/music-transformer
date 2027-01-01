"""Hierarchical score language model with an explicit, causal part dictionary."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaModel, Qwen3Config, Qwen3Model

from . import outline as ol
from . import score_codec as sc
from . import score_echo as se
from . import score_forecast as sf
from . import score_motif as sm
from . import score_onsets as so
from . import score_profile as sr
from . import score_reprise as rp
from . import score_vertical as sv
from .compound_form import BarMemory
from .compound_model import FieldUpdate
from .score_binding import OutlineBinding
from .score_pointer import PartPointer
from .score_rotary import ScoreBackbone


class PartMemory(nn.Module):
    """Feed back the sound of the referenced part along with the lag.

    Notes identify their own track header. Only a later reference to a closed
    track can read its pooled features. New track headers never read a pool.
    """

    def __init__(self, width):
        super().__init__()
        dim = min(width, 96)
        self.encode = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, dim), nn.SiLU()
        )
        self.out = nn.Linear(dim, width, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def mix(self, means):
        return self.out(means) * self.gate.sigmoid()

    def forward(self, inputs, rows, *, memory=None):
        kind, link = rows[..., sc.KIND], rows[..., sc.LINK]
        notes = kind == sc.NOTE
        references = (kind == sc.TRACK) & (rows[..., sc.B] > sc.NEW)
        features = self.encode(inputs).float()
        dest = torch.where(notes, link, 0)
        totals = torch.zeros_like(features)
        totals.scatter_add_(
            1, dest[..., None].expand_as(features), features * notes[..., None]
        )
        sizes = features.new_zeros(kind.shape)
        sizes.scatter_add_(1, dest, notes.float())
        if memory is not None:
            if len(inputs) != 1:
                raise ValueError("Cache a single stream at a time")
            for root in torch.nonzero(sizes[0]).flatten().tolist():
                memory[root] = (
                    totals[:, root : root + 1].clone(),
                    int(sizes[0, root]),
                )
        means = totals / sizes[..., None].clamp_min(1)
        source = torch.where(references, link, 0)
        gathered = means.gather(1, source[..., None].expand_as(means))
        return inputs + self.mix(gathered).to(inputs.dtype)

    def step(self, inputs, row, memory):
        if row[sc.KIND] == sc.NOTE:
            key = row[sc.LINK]
            features = self.encode(inputs).float()
            total, count = memory.get(key, (0, 0))
            memory[key] = (total + features, count + 1)
        elif row[sc.KIND] == sc.TRACK and row[sc.B] > sc.NEW:
            total, count = memory[row[sc.LINK]]
            return inputs + self.mix(total / count).to(inputs.dtype)
        return inputs


class OutlineMemory(nn.Module):
    """Make the current bar's already generated outline visible to its events."""

    def __init__(self, width):
        super().__init__()
        dim = min(width, 96)
        self.mix = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, dim),
            nn.SiLU(),
            nn.Linear(dim, width, bias=False),
        )
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, inputs, rows):
        kind, measure = rows[..., sc.KIND], rows[..., sc.MEASURE]
        index = torch.arange(rows.shape[1], device=rows.device)
        # Index of the row preceding this window's contiguous outline.
        start = torch.where(kind == ol.OUTLINE, index - measure, 0).cummax(dim=1).values
        valid = ((kind == sc.BAR) | (kind == sc.TRACK) | (kind == sc.NOTE)) & (
            start > 0
        )
        pos = torch.where(valid, start + measure, 0)
        valid = valid & (pos < index)
        pos = torch.where(valid, pos, 0)
        source = inputs.gather(1, pos[..., None].expand_as(inputs))
        update = self.mix(source) * self.gate.sigmoid()
        return inputs + update.to(inputs.dtype) * valid[..., None]

    def step(self, inputs, row, memory):
        key = -row[sc.MEASURE]
        if row[sc.KIND] == ol.OUTLINE:
            memory[key] = (self.mix(inputs) * self.gate.sigmoid()).to(inputs.dtype)
        elif row[sc.KIND] in (sc.BAR, sc.TRACK, sc.NOTE):
            return inputs + memory[key]
        return inputs


def _backbone(name, rotary, size, width, layers, context):
    """Build a randomly initialized decoder over the score field vocabulary."""
    heads = max(1, width // 64)
    common = {
        "vocab_size": size,
        "hidden_size": width,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "max_position_embeddings": context,
        "pad_token_id": sc.PAD,
        "bos_token_id": sc.BOS,
        "eos_token_id": sc.EOS,
        "attn_implementation": "sdpa",
    }
    if name == "llama":
        config = LlamaConfig(**common, intermediate_size=width * 3)
        return (
            LlamaModel(config) if rotary == "token" else ScoreBackbone(config, rotary)
        )
    if name != "qwen3":
        raise ValueError(f"Unknown score backbone {name!r}")
    if rotary != "token":
        raise ValueError("Qwen3 requires token rotary positions")
    head_dim = width // heads
    kv_heads = heads // 2 if heads % 2 == 0 else 1
    # Keep the query width and parameter budget of the Llama control. Two
    # narrower KV projections pay for three wider SwiGLU projections.
    saved = 2 * (heads - kv_heads) * head_dim
    intermediate = max(8, 8 * round((3 * width + saved / 3) / 8))
    config = Qwen3Config(
        **common,
        head_dim=head_dim,
        num_key_value_heads=kv_heads,
        intermediate_size=intermediate,
        rope_theta=1_000_000.0,
        use_sliding_window=False,
    )
    return Qwen3Model(config)


class ScoreModel(nn.Module):
    """One decoder step per header, reference or new note, with conditional fields."""

    def __init__(
        self,
        meters,
        context=8192,
        width=512,
        layers=8,
        form=True,
        parts=True,
        outline=False,
        rotary="token",
        vertical=False,
        pointer=False,
        binding=False,
        profile=False,
        echo=False,
        onsets=False,
        reprise=False,
        forecast=False,
        motif=False,
        passage=False,
        positions=sc.POSITIONS,
        backbone="llama",
    ):
        super().__init__()
        if binding and not outline:
            raise ValueError("Binding requires a generated outline")
        if echo and not outline:
            raise ValueError("Editable sources require a generated outline")
        if reprise and (outline or pointer or profile or onsets or vertical):
            raise ValueError("Reprises require ordinary score heads")
        if forecast and (
            outline or pointer or profile or onsets or vertical or reprise
        ):
            raise ValueError("Forecasts require ordinary score heads")
        if motif and (
            outline
            or pointer
            or profile
            or onsets
            or vertical
            or reprise
            or forecast
            or passage
        ):
            raise ValueError("Motif prediction requires ordinary score heads")
        if passage and (
            outline or pointer or profile or onsets or vertical or reprise or forecast
        ):
            raise ValueError("Passage cues require ordinary score heads")
        if (
            context < 8
            or width < 2
            or width % 2
            or (width > 64 and width % 64)
            or not 1 <= meters <= sc.MAX_BARS
            or not 1 <= positions <= sc.MAX_BARS
        ):
            raise ValueError("Invalid score model dimensions")
        self.context, self.meters = context, meters
        self.form = BarMemory(width, sc.BAR) if form else None
        self.parts = PartMemory(width) if parts else None
        self.outline = OutlineMemory(width) if outline else None
        # Assign field-specific IDs. The identical program embedding is used in
        # declarations, track activations and all the notes within that track.
        kinds = ol.OUTLINE + 1 if outline else sc.MORE + 1
        size = kinds

        def block(n):
            nonlocal size
            base = size - 1
            size += n
            return base

        a_start = torch.zeros(kinds, dtype=torch.long)
        a_size = torch.full_like(a_start, sc.MAX_BARS)
        self.pg = block(sc.PROGRAMS)
        for k, n in [
            (sc.PLAN, sc.MAX_BARS),
            (sc.DECLARE, sc.PROGRAMS),
            (sc.BAR, meters),
            (sc.TRACK, sc.PROGRAMS),
            (sc.NOTE, positions),
        ]:
            a_start[k] = self.pg if k in (sc.DECLARE, sc.TRACK) else block(n)
            a_size[k] = n
        if outline:
            a_size[ol.OUTLINE] = sc.MAX_LAG + 1
            a_start[ol.OUTLINE] = block(sc.MAX_LAG + 1)
            self.harmony = block(ol.HARMONIES)
            self.instruments = block(sc.DYNAMICS)
            self.density = block(ol.DENSITIES)
        self.register_buffer("a_start", a_start, persistent=False)
        self.register_buffer(
            "a_invalid",
            torch.arange(sc.MAX_BARS)[None] >= a_size[:, None],
            persistent=False,
        )
        self.ref = block(sc.MAX_LAG + 1)
        if profile:
            self.rate = block(len(sr.PAIRS))
        self.melodic = block(sc.PITCHES)
        self.drum = block(sc.DRUMS)
        self.velocity = block(sc.DYNAMICS)
        self.duration = block(sc.DURATIONS)
        self.phase = block(16)
        self.left = block(sc.FINAL_BARS + 1)
        b_size = torch.tensor([sc.MAX_LAG + 1, sc.PITCHES, sc.DRUMS, ol.HARMONIES])
        if profile:
            b_size = F.pad(b_size, (0, 1), value=len(sr.PAIRS))
        self.register_buffer(
            "b_invalid",
            torch.arange(sc.MAX_LAG + 1)[None] >= b_size[:, None],
            persistent=False,
        )

        self.rotary = rotary
        self.backbone = _backbone(backbone, rotary, size, width, layers, context)
        self.event_head = nn.Linear(width, kinds)
        dim = min(width, 256)
        self.project = nn.Linear(width, dim, bias=False)
        self.attribute = nn.Embedding(size, dim, padding_idx=sc.PAD)
        self.updates = nn.ModuleList(FieldUpdate(dim) for _ in range(4))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, n))
            for n in (sc.MAX_BARS, sc.MAX_LAG + 1, sc.DYNAMICS, sc.DURATIONS)
        )
        self.vertical = sv.VerticalHead(dim) if vertical else None
        self.pointer = PartPointer(width, dim) if pointer else None
        self.passage = passage
        self.binding = (
            OutlineBinding(dim, passage=passage) if binding or passage else None
        )
        self.profile = sr.ProfileBias() if profile else None
        self.echo = se.EchoHead(dim) if echo else None
        self.onsets = so.OnsetHead(dim) if onsets else None
        self.reprise = rp.RepriseHead(dim) if reprise else None
        # Last so that the underlying player has identical initial weights.
        self.forecast = sf.Forecast(width) if forecast else None
        self.motif = sm.MotifOnset(width) if motif else None

    @staticmethod
    def _index(value, offset):
        return torch.where(value == 0, 0, value + offset)

    def _ids(self, rows):
        kind, a, b, vel, dur, pg, bar, left = rows[..., :8].unbind(-1)
        pitch = torch.where(pg == sc.DRUM, self.drum, self.melodic)
        b_offset = torch.where(kind == sc.TRACK, self.ref, pitch)
        if self.passage:
            b_offset = torch.where(kind == sc.BAR, self.ref, b_offset)
        if self.profile:
            b_offset = torch.where(kind == sc.PLAN, self.rate, b_offset)
        vel_offset, dur_offset = self.velocity, self.duration
        if self.reprise:
            # The lag uses the same embedding as an exact reference. Keep
            # NEW as well to signal that expression must be written.
            track = kind == sc.TRACK
            vel = torch.where(track & (vel == sc.NEW), 0, vel)
            vel_offset = torch.where(track, self.ref, self.velocity)
        if self.outline:
            guide = kind == ol.OUTLINE
            b_offset = torch.where(guide, self.harmony, b_offset)
            vel_offset = torch.where(guide, self.instruments, self.velocity)
            dur_offset = torch.where(guide, self.density, self.duration)
        return (
            kind,
            self._index(a, self.a_start[kind]),
            self._index(b, b_offset),
            self._index(vel, vel_offset),
            self._index(dur, dur_offset),
            torch.where(kind == sc.NOTE, self.pg + pg, 0),
            torch.where(bar > 0, self.phase + 1 + (bar - 1) % 16, 0),
            self._index(left, self.left),
        )

    def embed(self, rows):
        return self.backbone.embed_tokens(torch.stack(self._ids(rows), -1)).sum(-2)

    def contextualize(self, rows):
        x = self.embed(rows)
        if self.outline:
            x = self.outline(x, rows)
        if self.parts:
            x = self.parts(x, rows)
        if self.form:
            x = self.form(x, rows[..., sc.KIND])
        return x

    def attribute_step(self, state, i, token):
        state = self.updates[i](state, self.attribute(token))
        return state, self.heads[i](state)

    def outputs(self, hidden, target):
        """Teacher-forced logits and any extra cost paid at the same field."""
        event = self.event_head(hidden)
        if self.reprise:
            forced, done, source = rp.instructions(target)
            event = so.deterministic(event, forced, source[..., sc.KIND])
            event = event.masked_fill(
                done[..., None]
                & (torch.arange(event.size(-1), device=event.device) == sc.NOTE),
                -1e4,
            )
        if self.onsets:
            left = so.remaining(target)
            pending = so.carried(left)
            forced = pending > 0
            event = so.deterministic(event, forced, torch.full_like(left, sc.NOTE))
        yield event, None
        state = self.project(hidden)
        kind = target[..., sc.KIND]
        ids = self._ids(target)
        if self.echo:
            hints = se.suggestions(target)
        for i in range(4):
            extra = None
            state, scores = self.attribute_step(state, i, ids[i])
            if self.echo:
                scores = self.echo(scores, state, hints, i + 1)
            if i == 0:
                scores = scores.masked_fill(self.a_invalid[kind], -1e4)
                if self.onsets:
                    prior = F.pad(target[:, :-1, sc.A], (1, 0))
                    scores = so.deterministic(scores, forced, prior - 1)
                    sizes = self.onsets.predict(
                        state,
                        self.attribute(ids[1]),
                        self.attribute(ids[5]),
                        target[..., sc.PROGRAM],
                    )
                    extra = so.cost(sizes, left, pending)
                    state = self.onsets(state, left)
            if i == 1:
                if self.pointer:
                    scores = self.pointer(scores, state, hidden, target)
                if self.binding:
                    scores = self.binding(scores, state, target)
                if self.profile:
                    scores = self.profile(scores, target)
                if self.vertical:
                    scores = self.vertical(scores, state, sv.context(target))
                group = torch.where(
                    kind == sc.NOTE, 1 + (target[..., sc.PROGRAM] == sc.DRUM).long(), 0
                )
                if self.outline:
                    group = torch.where(kind == ol.OUTLINE, 3, group)
                if self.profile:
                    group = torch.where(kind == sc.PLAN, 4, group)
                scores = scores.masked_fill(self.b_invalid[group], -1e4)
            if self.reprise:
                if i < 2:
                    scores = so.deterministic(scores, forced, source[..., i + 1] - 1)
                elif i == 2:
                    scores = self.reprise(state, scores, target)
            if self.outline and i == 3:
                invalid = (
                    torch.arange(sc.DURATIONS, device=scores.device) >= ol.DENSITIES
                )
                scores = scores.masked_fill(
                    (kind == ol.OUTLINE)[..., None] & invalid, -1e4
                )
            yield scores, extra

    def logits(self, hidden, target):
        """Field logits for diagnostics. Use losses or outputs to score sizes."""
        for scores, _ in self.outputs(hidden, target):
            yield scores

    def decode_embeddings(self, embeddings, rows, *, past=None, cache=False):
        axes = {} if self.rotary == "token" else {"score_rows": rows}
        return self.backbone(
            inputs_embeds=embeddings,
            past_key_values=past,
            use_cache=cache,
            **axes,
        )

    def hidden(self, inputs):
        return self.decode_embeddings(
            self.contextualize(inputs), inputs
        ).last_hidden_state

    def losses(self, hidden, target):
        for i, (scores, extra) in enumerate(self.outputs(hidden, target)):
            truth = target[..., i] if i == sc.KIND else target[..., i] - 1
            loss = F.cross_entropy(
                scores.flatten(0, 1),
                truth.flatten(),
                ignore_index=0 if i == sc.KIND else -1,
                reduction="sum",
            )
            yield loss if extra is None else loss + extra.sum()

    def forward(self, rows):
        if (
            rows.ndim != 3
            or not (
                rows.size(-1) == sc.COLUMNS
                or (self.vertical and rows.size(-1) == sc.COLUMNS + sv.FIELDS)
            )
            or not 3 <= rows.size(1) <= self.context
        ):
            raise ValueError("Expected right-padded score rows")
        rows = rows.long()
        target = rows[:, 1:]
        hidden = self.hidden(rows[:, :-1])
        return sum(self.losses(hidden, target)), target[..., sc.COUNT].sum()

    @torch.inference_mode()
    def prefill(self, prefix, *, past=None):
        """Cache the header and completed bars preceding a bar to be sampled."""
        if self.training or not 1 <= len(prefix) < self.context:
            raise ValueError("Use an evaluation model and a nonempty prefix")
        if past is not None and past.get_seq_length():
            raise ValueError("Prefill requires an empty KV cache")
        rows = torch.as_tensor(prefix, device=self.a_start.device, dtype=torch.long)[
            None
        ]
        x = self.embed(rows)
        parts = {}
        if self.outline:
            selected = rows[0, :, sc.KIND] == ol.OUTLINE
            guide = self.outline.mix(x[:, selected]) * self.outline.gate.sigmoid()
            keys = rows[0, selected, sc.MEASURE].tolist()
            for i, key in enumerate(keys):
                parts[-key] = guide[:, i : i + 1].to(x.dtype)
            x = self.outline(x, rows)
        if self.parts:
            x = self.parts(x, rows, memory=parts)
        bars = None
        if self.form and (rows[..., sc.KIND] == sc.BAR).any():
            x, bars = self.form(x, rows[..., sc.KIND], return_state=True)
        result = self.decode_embeddings(x, rows, past=past, cache=True)
        if self.pointer:
            self.pointer.prefill(parts, result.last_hidden_state[0], rows[0])
        return result.past_key_values, bars, parts

    def contextualize_step(self, emb, x, row, bars, parts):
        """Update the memories belonging to just one stream."""
        if self.outline:
            emb = self.outline.step(emb, row, parts)
        if self.parts:
            emb = self.parts.step(emb, row, parts)
        if self.form:
            emb, bars = self.form.step(emb, x[..., sc.KIND], bars)
        return emb, bars

    @torch.inference_mode()
    def step(self, row, cache=None):
        """Incremental prediction after feeding back a single realized event."""
        past, bars, parts = cache if cache is not None else (None, None, {})
        x = torch.as_tensor(row, device=self.a_start.device, dtype=torch.long).view(
            1, 1, sc.COLUMNS
        )
        emb, bars = self.contextualize_step(self.embed(x), x, row, bars, parts)
        out = self.decode_embeddings(emb, x, past=past, cache=True)
        if self.pointer:
            self.pointer.remember(parts, out.last_hidden_state[0, 0], row)
        return out.last_hidden_state[0, 0], (out.past_key_values, bars, parts)
