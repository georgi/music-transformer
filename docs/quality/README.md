# Screening MIDI by ear

[MIDI distribution and encoding audit](midi/README.md) · [Threshold explorer](midi/explore.html) · [Six examples](midi/cases.html)

[Browse the recordings and notes](review.html) · [Labels](labels.csv) · [Model](gbt.json) · [40-song evaluation](evaluation.json)

One AI listener rated 150 scores. I marked 23 bad, 52 borderline and 75 keep. The positive class is bad. The other two labels form the negative class.

I heard the first 50 songs in full. At the user's request I switched to two four-second excerpts at 20% and 75% of each remaining recording. These can miss an ending, a gap or a loop. The labels describe the quantized score at 120 BPM through one SoundFont. They reflect the encoding and instrument rendering as well as the arrangement. File names, scores and the split were hidden during listening. Source batches became available at different times.

**Playback caveat from the [corpus audit](midi/README.md#the-listening-setup-masks-a-velocity-problem)** · The study renderer showed almost no systematic change in level when velocity changed from 15 to 127 across controlled excerpts of all 150 scores. Treat judgments of balance and masking as specific to this playback setup. Check them with a velocity-responsive player before using the labels to remove training data. The original ratings and splits are preserved.

## What the classifier found

Of the ten highest-ranked held-out recordings, **1 were labeled bad**. The other picks were Q005, Q009, Q013, Q030, Q068, Q069, Q111, Q115, Q119. There were 5 bad labels in the 40 held-out songs. A random ten from this sample would average 1.25 bad songs. The sample deliberately includes unusual music. It cannot establish the fraction of bad MIDI in the full corpus.

| Assessment group | Songs | Bad | Positive fraction | Average precision | ROC AUC |
|---|---:|---:|---:|---:|---:|
| All | 40 | 5 | 12.5% | 16.8% | 52.6% |
| challenge | 20 | 1 | 5.0% | 8.3% | 42.1% |
| clean | 16 | 1 | 6.2% | 20.0% | 73.3% |
| lmd-full | 16 | 2 | 12.5% | 11.9% | 21.4% |
| pdmx | 8 | 2 | 25.0% | 75.0% | 83.3% |
| random | 20 | 4 | 20.0% | 29.6% | 59.4% |

Stratified 95% bootstrap intervals on the assessment songs are auc 28.6% to 77.1%. average_precision 11.6% to 49.1%. These condition on class counts and this one set of judgments.

No out-of-fold threshold reached the prespecified 85% precision at eight or more flags. Use ranking for review only.

| Decision rule | Correct flags | False flags | Missed | Correct passes | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Score ≥ 0.50 | 0 | 1 | 5 | 34 | 0.0% | 0.0% |
| First ten | 1 | 9 | 4 | 26 | 10.0% | 20.0% |

## Training and use

I used 110 fitting songs, including 18 positive labels. The remaining 40 were scored after the classifier and cutoff were frozen. The fit set entries in the player use out-of-fold predictions. The portable JSON stores the intercept, splits, leaves and learning rate for 60 depth-two gradient-boosted trees. The 38 measurements describe notes and arrangements. The strongest split-importance features were `end_load`, `bar_spread`, `collapse`, `cyclic_share`, `drum_share`. They are associations in a small set.

The [local ranking](../../data/research/quality/ranking.jsonl) covers 77,119 songs, including 14,827 from Lakh Clean, 9,969 from PDMX and 52,323 from Lakh Full. In-sample scores are marked. The score is a relative review priority. No tracks were removed and no model was retrained on filtered music.

Use Python 3.12 with NumPy 2.2.6 and scikit-learn 1.7.2 to reproduce the fit from the two included JSONL files. Inference on precomputed measurements only needs NumPy. Run from the repository root with a fresh output directory.

```sh
python -m experiments.quality_gbt fit --out logs/repeat-gbt
python -m experiments.quality_gbt assess --out logs/repeat-gbt
python -m experiments.quality_infer data/research/quality/clean.jsonl data/research/quality/pdmx.jsonl data/research/quality/lmd-full.jsonl --model logs/repeat-gbt/gbt.json --out logs/repeat-ranking.jsonl
```

[Original protocol](protocol.md) · [Excerpt change](snippets.md) · [Render correction](render-check.md) · [Cross-validation](cross-validation.json) · [Fit data](fit.jsonl) · [Assessment data](assessment.jsonl)
