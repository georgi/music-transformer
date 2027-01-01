"""One causal Llama step per event, with a nested decoder for each note."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import LlamaConfig, LlamaModel


class FieldUpdate(nn.Module):
    """Fold one realized attribute into the state for subsequent attributes."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gate = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, state, attribute):
        state = state + attribute
        gate, value = self.gate(self.norm(state)).chunk(2, dim=-1)
        return state + self.out(F.silu(gate) * value)


class CompoundModel(nn.Module):
    """Right-padded compound REMI, with raw token IDs in all six columns.

    The backbone sees completed rows through t. The event head predicts row
    t+1's type. Only a note activates the remaining heads, which condition on
    earlier fields of that note in position/program/pitch/velocity/duration order.
    """

    def __init__(self, vocab, context=8192, width=512, layers=8, form=False):
        super().__init__()
        if context < 4 or width < 2 or width % 2 or (width > 64 and width % 64):
            raise ValueError("Invalid context or attention head size")
        self.context = context
        self.pad = vocab["PAD_None"]
        self.bos = vocab["BOS_None"]
        self.eos = vocab["EOS_None"]
        self.note = vocab["MASK_None"]
        self.bar = vocab["Bar_None"]
        self.drum = vocab["Program_-1"]
        self.form = None
        if form:
            if __package__:
                from .compound_form import BarMemory
            else:
                from compound_form import BarMemory
            self.form = BarMemory(width, self.bar)

        # The extra ID represents a continuation and can only be an input.
        size = len(vocab) + 1
        config = LlamaConfig(
            vocab_size=size,
            hidden_size=width,
            intermediate_size=width * 3,
            num_hidden_layers=layers,
            num_attention_heads=max(1, width // 64),
            max_position_embeddings=context,
            pad_token_id=self.pad,
            bos_token_id=self.bos,
            eos_token_id=self.eos,
            attn_implementation="sdpa",
        )
        self.backbone = LlamaModel(config)

        def ids(*prefixes):
            return sorted(i for k, i in vocab.items() if k.startswith(prefixes))

        meters = ids("TimeSig_")
        self.fields = [
            [self.bar, self.note, self.eos, *meters],
            ids("Position_"),
            ids("Program_"),
            ids("Pitch_", "PitchDrum_"),
            ids("Velocity_"),
            ids("Duration_"),
        ]
        # CE receives field-local indices. A wrong token type should fail, not
        # disappear into the ignored padding class.
        labels = torch.full((6, size), -1, dtype=torch.long)
        labels[:, self.pad] = -100
        for index, field in enumerate(self.fields):
            labels[index, field] = torch.arange(len(field))
        self.register_buffer("labels", labels, persistent=False)
        names = {i: k for k, i in vocab.items()}
        self.meter_steps = {
            i: 4 * int(names[i].split("_")[1].split("/")[0]) for i in meters
        }
        self.register_buffer(
            "positions",
            torch.tensor([int(names[i].split("_")[1]) for i in self.fields[1]]),
            persistent=False,
        )
        self.register_buffer(
            "drum_pitches",
            torch.tensor([names[i].startswith("PitchDrum_") for i in self.fields[3]]),
            persistent=False,
        )
        self.event_head = nn.Linear(width, len(self.fields[0]))
        inner = min(256, width)
        self.project = nn.Linear(width, inner, bias=False)
        self.attribute = nn.Embedding(size, inner, padding_idx=self.pad)
        self.updates = nn.ModuleList(FieldUpdate(inner) for _ in range(4))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.RMSNorm(inner, eps=1e-6), nn.Linear(inner, len(field)))
            for field in self.fields[1:]
        )

    def _embed(self, x):
        # The six vocabularies are disjoint, so a shared embedding can be
        # summed without losing field identity. Padding embeds to zero.
        return self.backbone.embed_tokens(x).sum(dim=-2)

    def _note_logits(self, hidden, target):
        state = self.project(hidden)
        yield self.heads[0](state)
        for i, update in enumerate(self.updates):
            state = update(state, self.attribute(target[..., i + 1]))
            yield self.heads[i + 1](state)

    def forward(self, x):
        """Return summed negative log likelihood (nats) and target note count."""
        if x.ndim != 3 or x.size(-1) != 6 or not 2 <= x.size(1) <= self.context:
            raise ValueError("Expected [batch, 2..context, 6] rows")
        x = x.long()
        inputs, target = x[:, :-1], x[:, 1:]
        embeddings = self._embed(inputs)
        if self.form is not None:
            embeddings = self.form(embeddings, inputs[..., 0])
        hidden = self.backbone(
            inputs_embeds=embeddings, use_cache=False
        ).last_hidden_state
        event = target[..., 0]
        loss = F.cross_entropy(
            self.event_head(hidden).flatten(0, 1),
            self.labels[0, event].flatten(),
            reduction="sum",
        )
        for i, logits in enumerate(self._note_logits(hidden, target), 1):
            # Inactive fields are PAD, mapped to CE's ignore_index (-100).
            loss = loss + F.cross_entropy(
                logits.flatten(0, 1),
                self.labels[i, target[..., i]].flatten(),
                reduction="sum",
            )
        return loss, (event == self.note).sum()

    def _prefill_bars(self, history):
        """Recover exactly the cache needed before a new bar, without sampling."""
        x = torch.as_tensor(history, device=self.labels.device, dtype=torch.long)
        if (
            x.ndim != 2
            or x.shape[1] != 6
            or len(x) < 3
            or x[0, 0] != self.bos
            or x[1, 0] != self.bar
        ):
            raise ValueError("Expected complete bars following a BOS row")
        prev, after = x[:-1, 0], x[1:, 0]
        meter = torch.isin(after, torch.tensor(list(self.meter_steps), device=x.device))
        if (
            not torch.equal(prev == self.bar, meter)
            or x[-1, 0] == self.bar
            or not (meter | (after == self.note) | (after == self.bar)).all()
        ):
            raise ValueError(
                "History must contain complete bars with meters and no ending"
            )
        emb = self._embed(x[None])
        memory = None
        if self.form is not None:
            emb, memory = self.form(emb, x[None, :, 0], return_state=True)
        result = self.backbone(inputs_embeds=emb, use_cache=True)
        return x.tolist(), result.past_key_values, memory

    @torch.inference_mode()
    def generate(
        self,
        max_steps,
        seed,
        temperature=0.95,
        top_p=1.0,
        *,
        max_simultaneous=32,
        ordered=False,
        history=None,
        new_bars=None,
    ):
        """Generate at most max_steps rows including BOS and any natural EOS."""
        if not 4 <= max_steps <= self.context:
            raise ValueError("max_steps must be between 4 and context")
        if not temperature > 0 or not 0 < top_p <= 1:
            raise ValueError("Expected temperature > 0 and 0 < top_p <= 1")
        if max_simultaneous is not None and max_simultaneous < 1:
            raise ValueError("Expected a positive simultaneous note limit")
        if new_bars is not None and new_bars < 1:
            raise ValueError("Expected a positive number of bars")
        device = self.labels.device
        rng = torch.Generator(device=device).manual_seed(seed)
        tokens = [torch.tensor(f, device=device) for f in self.fields]
        if ordered:
            # Match event_data.normalize("ordered"). The drum program comes
            # last, and drum pitches use a separate set of token IDs.
            maximum = {
                drum: int(tokens[3][self.drum_pitches == drum].max())
                for drum in (False, True)
            }

        def draw(logits, field, allowed=None):
            scores = logits.reshape(-1).float() / temperature
            if allowed is not None:
                scores = scores.masked_fill(~allowed, -torch.inf)
            # Truncation can eliminate all chances of a bar change or an ending.
            # None reproduces the original unrestricted experiment.
            if top_p < 1 and (max_simultaneous is None or field >= 2):
                scores, order = scores.sort(descending=True)
                probs = scores.softmax(0)
                probs = probs.masked_fill(probs.cumsum(0) - probs >= top_p, 0)
                index = order[torch.multinomial(probs, 1, generator=rng)]
            else:
                index = torch.multinomial(scores.softmax(0), 1, generator=rng)
            return tokens[field][index].squeeze(0)

        def standalone(event):
            return [event] + [self.pad] * 5

        rows = [standalone(self.bos)]
        cache = memory = None
        if history is not None:
            if len(history) + 3 > max_steps:
                raise ValueError("No room to continue the history")
            rows, cache, memory = self._prefill_bars(history)
            rows.append(standalone(self.bar))
        generated_bars = 0
        last_position = 0
        limit = 0
        simultaneous = 0
        events = tokens[0]
        can_meter = (events != self.bar) & (events != self.eos) & (events != self.note)
        while len(rows) < max_steps:
            prev = rows[-1][0]
            if new_bars is not None and prev == self.bar:
                if generated_bars >= new_bars:
                    rows.pop()
                    break
                generated_bars += 1
            advance = bool(max_simultaneous and simultaneous >= max_simultaneous)
            if ordered and prev == self.note:
                pg, pitch = rows[-1][2:4]
                last_pitch = pitch == maximum[pg == self.drum]
                advance |= last_pitch and pg == self.fields[2][-1]
            x = torch.tensor([[rows[-1]]], device=device)
            embeddings = self._embed(x)
            if self.form is not None:
                embeddings, memory = self.form.step(embeddings, x[..., 0], memory)
            output = self.backbone(
                inputs_embeds=embeddings,
                past_key_values=cache,
                use_cache=True,
            )
            cache = output.past_key_values
            hidden = output.last_hidden_state
            if prev == self.bos:
                event = self.bar
            else:
                if prev == self.bar:
                    allowed = can_meter
                else:
                    # Reserve room for meter and at least one note if starting
                    # another bar. Permit rests (consecutive bar/meter pairs).
                    allowed = (
                        (events == self.note)
                        | ((events == self.bar) & (max_steps - len(rows) >= 3))
                        | ((events == self.eos) & (prev == self.note))
                    )
                if advance and last_position + 1 >= limit:
                    allowed = allowed & (events != self.note)
                event = draw(self.event_head(hidden), 0, allowed).item()
            if event != self.note:
                rows.append(standalone(event))
                if event == self.eos:
                    break
                if event in self.meter_steps:
                    limit = self.meter_steps[event]
                    last_position = 0
                    simultaneous = 0
                continue
            # Reject a duplicate onset rather than filling a chord with the
            # same instrument and pitch. Reuse this step's cached hidden state.
            for attempt in range(2):
                state = self.project(hidden)
                values = []
                for i, head in enumerate(self.heads):
                    allowed = None
                    if i == 0:
                        minimum = last_position + int(advance)
                        allowed = (self.positions >= minimum) & (self.positions < limit)
                    elif (
                        i == 1
                        and ordered
                        and prev == self.note
                        and values[0] == rows[-1][1]
                    ):
                        allowed = tokens[2] >= pg + int(last_pitch)
                    elif i == 2:
                        allowed = self.drum_pitches == (values[1] == self.drum)
                        if (
                            ordered
                            and prev == self.note
                            and values[0] == rows[-1][1]
                            and values[1] == pg
                        ):
                            allowed &= tokens[3] > pitch
                    token = draw(head(state), i + 1, allowed)
                    values.append(token)
                    if i < len(self.updates):
                        state = self.updates[i](state, self.attribute(token))
                fields = torch.stack(values).tolist()
                if (
                    not max_simultaneous
                    or not simultaneous
                    or not any(
                        earlier[1:4] == fields[:3] for earlier in rows[-simultaneous:]
                    )
                ):
                    break
                if last_position + 1 >= limit:
                    allowed = (events == self.eos) | (
                        (events == self.bar) & (max_steps - len(rows) >= 3)
                    )
                    event = draw(self.event_head(hidden), 0, allowed).item()
                    break
                advance = True
            if event != self.note:
                rows.append(standalone(event))
                if event == self.eos:
                    break
                continue
            simultaneous = simultaneous + 1 if rows[-1][1] == fields[0] else 1
            last_position = int(self.positions[self.labels[1, values[0]]].item())
            rows.append([event, *fields])
        return rows
