# Inside the compound Music Transformer

This page describes the earlier chronological model. [See the current Score architecture and the 29M to 66M comparison](score-architecture.md).

The model predicts one musical event at a time. A note consumes one step of the main Transformer, whether it belongs to a dense chord or a solo melody. Five smaller predictions specify its attributes. This design trades a little more work per event for a longer view of the song.

| Trainable component | Parameters | Role |
|---|---:|---|
| Llama backbone including input embeddings | 27,475,968 | Model the sequence of events |
| Bar memory | 80,327 | Retrieve information from completed measures |
| Event classifier | 6,156 | Predict a bar, meter, note or song ending |
| Nested decoder | 1,120,640 | Predict the five attributes of a note |
| **Total** | **28,683,091** | |

## From MIDI to model input

The [codec](../src/compound_codec.py) packs the quantized REMI stream into six-column rows. The example uses names for readability. The actual input contains integer IDs.

```text
event        position    program    pitch    velocity    duration
START           —           —         —         —           —
BAR             —           —         —         —           —
METER_4/4       —           —         —         —           —
NOTE            0          24        60        95         1 beat
NOTE            0          24        64        95         1 beat
NOTE            4          24        67        79         1 beat
```

The first two notes sound together. The third starts a beat later at four subdivisions per beat. Chronological note order is preserved within and across instruments. Position, program and pitch occupy disjoint parts of the shared vocabulary. The six embeddings of each row are summed into a 512-dimensional vector. Inactive fields contribute zero. A continuation ID distinguishes later chunks of a long song from true song starts.

## Two perspectives on history

**Event attention.** Each of eight Llama layers uses eight 64-dimensional attention heads, rotary position encoding, RMS normalization and a 1,536-wide gated feed-forward block. PyTorch scaled dot-product attention sees the full causal window. During generation the model caches earlier keys and values.

**Bar memory.** A separate module projects each event embedding into 64 dimensions and averages the projections over each completed measure. A query built from the most recently completed bar and a learned position in a 16-bar cycle retrieves earlier summaries. A gate controls how much of this information enters the Transformer. The current bar is excluded from retrieval until it is complete. A learned starting vector covers the beginning of a window.

The memory adds a trainable preference to attention scores at six distances. At step 15,000, the checkpoint contained the following values.

| Bars back | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Initial bias | 1 | 1 | 1 | 1 | 1 | 1 |
| Learned bias | 1.74 | 1.66 | 1.41 | 0.83 | 0.59 | 0.57 |

These are additive biases before softmax. Actual attention also depends on the musical content. The phase embedding supplies a recurring timing cue. It does not require the song to contain 16-bar sections. There is no explicit chord, verse or chorus planner.

## Prediction and training

The event classifier first chooses which kind of event follows the current row. When it chooses a note, a projection reduces the 512-dimensional hidden state to 256 dimensions. Four gated residual updates incorporate each preceding attribute in turn.

```text
position → instrument → pitch → velocity → duration
```

The instrument can influence pitch, and pitch can influence duration. During training each update receives the true previous field. During generation it receives the field just sampled. Pitch choices respect the drum or pitched program, and positions can stay equal for a chord or advance within the meter.

The [trainer](../src/compound_train.py) adds the negative log likelihood of the event and every active note field. It ignores padded targets. Dividing by the number of notes and by ln(2) gives bits per note. The denominator counts notes once, even though each note has multiple predictions. A bar or meter is included in the cost. The score therefore differs from the original flat model’s loss in nats per token.

## How to interpret samples

A model can emit valid MIDI while failing to advance musical time. At 11,000 updates one nucleus-sampled file put 7,900 notes at one onset. The revised sampler preserves the full choice of event types and positions, resamples at a later position when an instrument would repeat a pitch at the same onset, limits simultaneous note starts to 32, and applies the optional probability cutoff to the remaining attributes. The cap can exclude exceptionally dense chords. Use `--legacy-sampling` with the compound trainer to reproduce the earlier decoding policy.

The [evaluation](../evaluate_compound.py) checks onset density, repeated bars and phrases that return after contrasting material. It analyzes pitched instruments and drums separately. Repeating an accompaniment can be musically appropriate. The tests identify candidates for listening, and do not determine musical quality on their own.

## Results from the 22,000-step checkpoint

Training started from random weights on Lakh Clean with BF16, AdamW and four windows per optimizer update. We resumed from step 1,000 after losing an L4, then used an A100. Continuing the same pretraining objective at a lower learning rate reduced full validation loss from 5.57 at step 11,000 to 3.23 at step 22,000. Test loss reached 3.33 bits per note. The earlier REMI checkpoint still led at an estimated 2.72. The test split had been evaluated previously, so this is a benchmark rather than an independent confirmation.

We tested the checkpoint on Colab using the original decoding policy and compared both policies locally using the same CPU, weights, seeds, temperature of 0.95 and no probability truncation. These local runs isolate decoding changes from device differences.

| Seed | Original peak notes at one onset | Revised peak | Revised bars | Longest pitched loop |
|---|---:|---:|---:|---:|
| 7 | 32 | 10 | 94 | 0 |
| 19 | 3,000 | 4 | 62 | 19 |
| 42 | 885 | 10 | 54 | 0 |
| 123 | 71 | 14 | 120 | 0 |

All four revised samples reached EOS. None met the detector's criterion for a four-bar phrase returning after contrast. This is evidence of improved time progression on these seeds. It leaves open whether the model learned coherent song form.
