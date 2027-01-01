# Repetition and song form in Lakh pretraining

## What the evidence supports

**Preserve repetition at the right scale.** In [What is missing in deep music generation?](https://arxiv.org/pdf/2209.00182) (§3.2), phrase labels in POP909 show that for 79% of songs, new material occupies only 15–35% of the duration. Phrase labels can group variations. This statistic is neither a target for exact bar copying nor a Lakh estimate. Measure persistent local loops separately from recurring material after contrast.

**Check whether loss hides structural failures.** [Museformer](https://arxiv.org/pdf/2210.10349) (Tables 1–2) evaluated multitrack Lakh MIDI. It used fine attention for selected bars and summarized other bars. Removing structure-based bar selection changed 10,240-token perplexity from 1.35 to 1.39, while similarity error rose from 0.95% to 6.39%. Its tokenizer and split differ from ours. Compare ablations within each experiment. Its similarity error and our loop share are different metrics.

**Make the sequence shorter.** [Multitrack Music Transformer](https://arxiv.org/pdf/2207.06983) grouped note fields and enforced forward time during sampling. [Nested Music Transformer](https://arxiv.org/pdf/2408.01180) tested compound tokens on several datasets including Lakh Clean. A small decoder models dependencies within each event. The listening comparison against REMI was on orchestral music. This supports a compact baseline, with musical quality on our data still to be tested.

**Give the model a way to recall themes.** [Theme Transformer](https://arxiv.org/pdf/2111.04093) used automatically mined related phrases and dedicated attention to a supplied theme on POP909. The authors found that turning up temperature did little for purposeful variation (Table V). Their theme-conditioned task differs from our unprompted generation.

**Evaluate the transitions too.** [Whole-Song Hierarchical Generation](https://arxiv.org/html/2405.09901v1) modeled phrase form and key, melodic and harmonic reduction, lead sheet, then accompaniment. Its POP909 results support explicit form for pop music. [Segment-Factorized Full-Song Generation](https://arxiv.org/html/2510.05881v1) (§3) reports that related sections can still have weak transitions, and its flat baseline received higher overall ratings. The structural models received extra conditioning. Neither study establishes that a separate planner will improve unconditional multitrack Lakh generation.

## Local measurements

For 14,827 training songs, the current vocabulary yields a median of 20,695 events before boundaries. A hypothetical scheme with one compound event per note, plus existing bar and meter events and two boundaries, yields a median of 5,076 steps. Every note would retain position, instrument, pitch, velocity and duration. No section or chord tokens are included in this estimate.

| Encoding | Main sequence limit | Whole songs fitting |
|---|---:|---:|
| Current REMI | 8,192 | 7.57% |
| Current REMI | 16,384 | 33.08% |
| Current REMI | 32,768 | 83.66% |
| Compound estimate | 8,192 | 84.85% |
| Compound estimate | 16,384 | 99.46% |

Across 841 validation songs with at least 33 bars, mean bar similarity at lags 1–9 was 0.311, 0.367, 0.260, 0.398, 0.239, 0.285, 0.226, 0.334 and 0.223. Each song gets equal weight. The four-bar peak motivates testing bar-aware attention. It does not establish a universal phrase length.

Reproduce from the repository root with the pretraining dependencies installed.

```python
import json
import numpy as np
from song_structure import bars

with np.load("data/lakh.npz", allow_pickle=False) as data:
    vocab = json.loads(str(data["vocab"]))
    rev = {i: k for k, i in vocab.items()}
    lengths = data["train_lengths"]
    keep = np.array([rev[i].split("_")[0] in {"Bar", "TimeSig", "Program"}
                     for i in range(len(vocab))])
    # Our encoder emits one Program per note.
    sizes = np.array([keep[s].sum() + 2 for s in
                      np.split(data["train"], lengths.cumsum()[:-1])])
    for seq in (lengths + 2, sizes):
        print(np.median(seq), [np.mean(seq <= n) for n in (8192, 16384, 32768)])
    scores = []
    for song in np.split(data["validation"], data["validation_lengths"].cumsum()[:-1]):
        seq = bars(rev[i] for i in song.tolist())
        if len(seq) >= 33:
            scores.append([np.mean([len(a & b) / max(1, len(a | b))
                                    for a, b in zip(seq, seq[k:])])
                           for k in range(1, 10)])
    print(len(scores), np.mean(scores, axis=0))
```

## Next controlled experiments

1. Preserve the checkpoint as a baseline. Permit EOS at legal note boundaries and enforce increasing positions within each bar. Test these separately. Compare the two sampling settings on the same device across at least 64 paired seeds. Track premature endings and final cadence quality.
2. In new pretraining runs, distinguish true starts from continuation chunks. Compare corrected REMI with a compact event model at 8,192 steps. Match songs and report compute, notes seen, held-out bits per note including every field, and notes per second. Per-token perplexity cannot rank different vocabularies.
3. Test bar summaries and detailed attention at lags 1, 2, 4 and 8. Track similarity by lag for drums and pitched tracks separately. Include tonal transposition and arrangement changes in the listening review.
4. If songs still lack returns, try automatically mined segment IDs and lengths as a plan prefix. Train the model to predict the plan before the notes, and generate its own plan at inference. Keep oracle plans as a separate diagnostic. Use held-out validation songs for comparisons. Reserve fresh unseen music for final confirmation since the existing test loss has already been inspected.
