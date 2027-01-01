# How Score writes a song

The transformer reads one event at a time. An event can describe a note, the entrance of an instrument or the return of a whole part. That last option makes the context useful for song structure. With 8,192 events and a limit of 256 measures, 96.9% of the cleaned training songs fit in a single window.

## What goes into the model

| Event | What it predicts |
|---|---|
| PLAN | Number of measures in this window |
| DECLARE | A drum or pitched MIDI program in the palette |
| BAR | Meter of the next measure |
| TRACK | Active program and either NEW or a distance to an identical earlier performance |
| NOTE | Onset, pitch or drum sound, velocity and duration |
| EOS or MORE | End of the song or end of this window |

For example, the guitar in bar 17 can refer to its part in bar 9. That costs one TRACK event with a distance of eight. Every onset, pitch, velocity and duration plays again. If bar 25 needs the identical part, it points eight bars back to bar 17. The codec resolves both references to the original notes at bar 9. If one duration changes, the instrument writes the notes again.

The [codec](../src/score_codec.py) uses a deterministic order within each bar. A reference is available for the same instrument and meter, up to 128 bars back, with only the latest occurrence of a given part eligible. The percussion track has its own pitch vocabulary. The renderer uses 120 bpm because the training representation does not retain tempo.

## How one prediction works

1. **Embed the latest event.** Add embeddings for its kind and fields, the note's program, position in a 16-bar cycle and a countdown that distinguishes the final 16 bars. Exact row links and expanded note counts are bookkeeping. They are never token embeddings.
2. **Read the two memories.** A reference adds a gated 96-dimensional summary of the original part. A separate attention module reads 64-dimensional summaries of completed bars, with learned biases at lags 1, 2, 4, 8, 16 and 32. The code keeps the actual note list for playback.
3. **Run causal attention over events.** Both the default Llama decoder and the optional [Qwen3 decoder](classical-qwen3.md) use rotary positions, RMSNorm and gated feed-forward layers. They can look back at the original events as well as the summaries. During generation they cache earlier keys and values. With the 512-wide Score configuration Qwen3 shares four key/value heads among eight query heads.
4. **Choose the next event and its attributes.** A classifier predicts the event kind. A 256-dimensional state then incorporates one field at a time. For a note, pitch sees the chosen onset, velocity sees the pitch and duration sees all three. This takes one pass through the main transformer.
5. **Feed the result back.** The [sampler](../src/score_sampling.py) restricts each draw to legal choices. Once a player starts a new part it must play at least one note. Replaying a part updates the performance and the history immediately.

## What changes with capacity

| Trainable component | Score | Scale |
|---|---:|---:|
| Transformer including event embeddings | 27,692,032 | 64,439,040 |
| Completed-bar memory | 80,327 | 96,967 |
| Instrument-part memory | 99,425 | 124,257 |
| Event classifier | 5,130 | 6,410 |
| Projection and nested attribute decoder | 1,243,065 | 1,275,833 |
| **Total** | **29,119,979** | **65,942,507** |

Score has eight layers, eight heads and width 512. Scale has twelve layers, ten heads and width 640. Each head has 64 dimensions. The feed-forward width is three times the model width. Both models see the same training windows in the same order. Their receptive field is identical. [Test which old information each model actually uses](inside-the-transformer.html#distance).

## Which choices are experimental?

| Variant | Architectural change | Total parameters |
|---|---|---:|
| Outline | Generate each bar's proposed source, harmony, instrument count and density before playing | 29,363,533 |
| Binding | Give Outline an additional learned action to replay the named instrument part | 29,364,046 |
| Echo | Let Binding consult individual source notes even when the instrument writes a new part | 29,366,098 |
| Onsets | Predict the number of simultaneous pitches for an instrument at each new onset and count them down | 29,166,148 |
| Vertical | Make sounding pitch classes available at the pitch decision, including sounds from recalled parts | 29,130,251 |
| Profile | Predict a song's balance of nearby and distant reuse, then condition choices on progress | 29,178,829 |
| Passage | Propose an earlier four-bar passage as the source just before playing, then let each player choose whether to follow it | 29,120,492 |
| Reprise | Borrow the pitches and onsets of an earlier part but predict new note lengths and velocities | 29,153,388 |
| Forecast | Share the transformer with auxiliary predictions of reuse, pitch classes and density up to the eighth bar ahead during pretraining | 29,405,507 |
| Large | Keep the ordinary score representation, with 16 layers, width 768 and 12 heads | 124,918,251 |
| Arranger | Pretrain a separate six-layer transformer on the headers alone, then use a pretrained player to realize its decisions | 6,552,458 plus the player |

The main training objective sums the negative log probabilities of every predicted event and field, including instructions and replay distances. It divides by the number of sounding notes after expanding references. A standalone arranger omits the notes, so only its **joint** cost with a player is comparable.

The optional `--lag-pooling aliases` sampler adds no parameters. When multiple earlier bars point to the same part, it combines the votes for those bars and emits a reference to the most recent occurrence. It keeps the instrument, meter and actual notes unchanged. [Measure the effect on recorded choices](pretraining-research.md#what-happens-to-votes-for-older-copies)

[Model code](../src/score_model.py) · [Training and reproduction](pretraining-research.md) · [Findings and audio](learnings.md) · [Earlier chronological model](architecture.md)
