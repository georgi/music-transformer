# Listening study for MIDI curation

## Question

Can a small gradient-boosted decision tree ensemble identify multitrack MIDI that sounds seriously broken or badly arranged after conversion to the model's training representation? The intended use is to prioritize review before pretraining. The original source archives and model evaluation partitions stay untouched.

## Selection

Use **150 distinct, complete recorded arrangements**. Draw from pretraining only. No generated counterexamples, augmented examples or inferred labels. Hold back the 256 extra development songs in each additional source before sampling. The base training set retains its existing split. The sources are Lakh Clean, the MIDI exports of PDMX and the screened additions from Lakh Full.

| Source | Fit, random | Fit, challenge | Assessment, random | Assessment, challenge |
|---|---:|---:|---:|---:|
| Lakh Clean | 22 | 22 | 8 | 8 |
| PDMX | 11 | 11 | 4 | 4 |
| Lakh Full additions | 22 | 22 | 8 | 8 |
| Total | 55 | 55 | 20 | 20 |

Restrict the listening pool to 8–256 bars and at least 64 notes. The separate screen for additional material is stricter. Random draws come first. Challenge draws sample the tails of six diagnostics for long gaps, short cycles, note collisions, heavy textures, part imbalance and fragments. No title, artist, popularity or star rating enters the draw or the classifier. Keep one item per known arrangement group and reject matches on the screened eight-bar and upper-line fingerprints among selected songs. Corpus screening also compares additions to every original and preceding accepted song. This reduces exposure to covers, although different arrangements can evade the screen.

The [selection code](../../experiments/quality_sample.py) fixes the randomization and split before auditioning. The two asset batches can be built independently as the larger archive finishes indexing. Only anonymous IDs and sound are needed for listening. The analysis set is deliberately enriched, so the fraction marked bad will not estimate the fraction in the corpus.

## Listening rule

I listen as one AI reviewer to the **entire** rendition of each sampled score. Use the same General MIDI SoundFont, nominal 120 BPM, decoded quantized score, and full-song peak normalization. Preserve original rests, form, notes, instruments and encoded expression. There are no crossfades, selections of highlights or edits to shorten a song. Check that the conversion retains the performed note count and that the MP3 reaches the final note. The evaluation concerns the music reaching the model, including conversion artifacts. The source's original tempo changes, mix, pedal, pitch bends and performance nuance can be lost upstream.

Log a whole-song judgment and a specific reason before revealing its measurements, source file, selection stratum or assessment role.

- **Keep** when a usable musical idea and accompaniment or expressive trajectory survive. A repetitive groove, a sparse solo, dense counterpoint, unusual harmony, flat dynamics, a strange timbre or a simple arrangement can all work.
- **Borderline** for a plausible arrangement with audible problems, an incomplete but usable fragment, or uncertainty about the rendering. Keep these out of the positive class.
- **Bad** only for a serious audible failure. Examples include persistent collisions that bury the music, an obviously broken part or mapping, long disruptive gaps, an exposed mechanical loop with almost no development across the whole piece, an unplayable wash, or a clear export failure. Describe the audible evidence and where it happens. A disliked style is insufficient.

The binary target is “bad” versus both other labels. Include confidence and a cause for review. These are one listener's judgments. Musical merit is subjective and a future listener may override them.

## Analysis fixed before listening

Use 110 songs for fitting. Keep the 40 assessment labels separate from training and operating-point selection. Check for duplicate IDs, song groups, note digests and audio digests. Use only symbolic measurements. Never include the listening notes, source, challenge category, filenames, original ratings, identity hashes or split as model inputs.

Fit a scikit-learn gradient-boosted classifier with logistic loss, 60 trees, depth at most two, shrinkage 0.06, at least eight songs in each leaf, 85% row subsampling and a fixed seed. Estimate out-of-fold scores with five repeats of stratified five-fold splits, reducing the fold count to the smaller class size if needed. Average predictions by song. Fit the released classifier to the 110 fitting labels after computing these scores. The raw output is an ordering for this enriched sample. Do not treat it as the population probability of a bad arrangement.

For an optional high-precision review cutoff, take the out-of-fold threshold with the greatest recall subject to at least eight flagged examples and at least 85% empirical precision. Break ties in favor of precision, then the higher threshold. If no threshold qualifies, report a ranking only. Also report 0.50 and the top ten as descriptive comparisons. Measure ROC area, average precision, the positive fraction as a reference, confusion counts, false positives and uncertainty on the separate assessment set, with random and challenge results split out. Single-class subsets have undefined ranking metrics. With only 40 assessment songs, even a perfect observed short list cannot establish that automatic removal is safe. Retain all original files.
