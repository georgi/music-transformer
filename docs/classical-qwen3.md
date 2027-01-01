# Does Qwen3 use earlier music better?

**I'd use Qwen3 for our next classical pretraining run.** With the same parameter budget and musical material, it cut held-out test loss by 9.8%. It made better use of notes from 17 or more bars back in both training runs. Neither player consistently won at bringing a melody back in free generation. I'd work on how the model chooses an earlier phrase next. The existing Llama default keeps old training recipes and checkpoints usable.

Start with the [pretrained Qwen3 checkpoint](../data/research/classical/qwen3-v1/best.pt), [generate a quartet](#generate-a-sample) or [download the offline study](../data/research/classical/qwen3-study.zip). The offline package contains both sets of comparisons, the interactive pages, training curves and paired MIDI. The weights and training corpus stay separate.

The [experiment plan](../data/research/classical/qwen3-plan.md) fixes the two training seeds, the selection rule and the generation panels. The [Score model](score-architecture.md) keeps its classical vocabulary, linked parts, bar memory, conditional field heads and next-event cross-entropy throughout. Each player starts with random weights. The only training corpus is the [cleaned classical split](classical.md) with 1,537 movements from 515 works. No language-model weights, text tokenizer, instruction data or reinforcement learning enter the experiment.

[Listen blind](../data/research/classical/qwen3-listen.html) · [Inspect both loss curves](../data/research/classical/qwen3-curves.html) · [Change the reference while listening](../data/research/classical/qwen3-cue.html)

## What improved

The [first paired run](../data/research/classical/qwen3-comparison.json) selected step 3,250 out of 3,500 for both players. Qwen3 improved prediction in all 29 test works. The local FP32 score was within 0.0004 bits per note of the independent Colab mixed-precision evaluation of the same Qwen3 checkpoint.

| Held-out prediction, bits per sounding note | Llama | Qwen3 | Qwen3 minus Llama, 95% interval |
|---|---:|---:|---:|
| Validation, seed 37, 81 movements | 3.61474 | 3.30365 | −0.3111 [−0.3394, −0.2740] |
| Validation, seed 71, same 81 movements | 3.63170 | 3.23790 | −0.3938 [−0.4173, −0.3645] |
| Test, seed 37, 80 movements | 3.08715 | 2.78506 | −0.3021 [−0.3446, −0.2693] |

Lower is better. The denominator counts every sounding note, including notes in referenced parts. Differences weight each note equally. The intervals resample complete works, keeping all movements of the same work together. The test improvement was 9.8%. It held across the orchestral excerpts (2.277 to 1.994), songs (3.113 to 2.789) and string quartets (3.437 to 3.140).

**Pitch drove the improvement.** The network shares one prediction field between the pitch of a newly written note and the distance of a part reference. Separating them on validation gives a pitch cost of 2.022 versus 1.803 bits per sounding note, about 70% of the gain. The reference distance cost moved just 0.002, from 0.198 to 0.196. Other field costs also dropped.

The [second training seed](../data/research/classical/seed71/qwen3-v1/evaluation/validation.json) selected step 3,500 for both players. Qwen3 improved all 29 validation works, with a 10.8% reduction overall. Pitch cost fell from 2.029 to 1.747 and accounted for 72% of the improvement. Reference distance changed by less than 0.001. Both estimates use the same validation works. We kept the test set closed for this replication.

### Does it write themes that come back?

For each generation the sampler receives only the requested length. It chooses the instruments and the opening itself. Each pair uses the same sampling seed and temperature 0.95. The players can choose different ensembles. The written examples are the first 48 or 160 bars of eligible validation movements.

| Generation measure, seed 37 | Llama | Qwen3 | Written scores |
|---|---:|---:|---:|
| 48 bars with at least one melodic return | 7 / 64 | 4 / 64 | 52 / 66 |
| 48 bars with a transposed return | 0 / 64 | 0 / 64 | 19 / 66 |
| 48 bars with four or more bars replayed exactly | 2 / 64 | 1 / 64 | 14 / 66 |
| Four-bar similarity gain over shuffled order | 0.0050 | 0.0047 | 0.0506 |
| Melodic steps wider than a perfect fifth | 8.46% | 6.54% | 6.77% |
| 160 bars with at least one melodic return | 2 / 8 | 4 / 8 | 28 / 29 |
| 160 bars with a transposed return | 0 / 8 | 0 / 8 | 25 / 29 |

The [detector](../src/score_motif.py) requires eight consecutive single-note onsets in one part, with at least four distinct pitches and no gap longer than three quarter notes. The same pitch intervals and onset spacings must recur at least eight bars later. It accepts transposition, merges overlapping matches in each part and can miss ornamentation or changes of rhythm. It measures one property of form. The [four-bar measure](../experiments/classical_similarity.py) compares similarity in the actual order against shuffled bars.

The primary difference in pieces with returns was −4.7 percentage points with a paired interval of −14.1 to +4.7. The eight long samples give an imprecise estimate in the opposite direction. At 48 bars, 58 Qwen3 and 60 Llama pieces emitted the end-of-piece marker. The remainder requested continuation after the requested length. There were no matches to the training set under the experiment's exact phrase check. This check can miss other forms of memorization.

The [second training run](../data/research/classical/seed71/qwen3-comparison.json) used fresh sampling seeds 301–364. The difference in the primary measure went the other way, +10.9 points with a paired interval from −4.7 to +26.6. Four-bar similarity also improved in this run, with an interval for the difference from −0.0003 to +0.0174. The uncertainty intervals are over sampling seeds for one pair of checkpoints at a time. Two training seeds leave considerable uncertainty about other checkpoints.

| Generation measure, seed 71 | Llama | Qwen3 | Written scores |
|---|---:|---:|---:|
| 48 bars with at least one melodic return | 11 / 64 | 18 / 64 | 52 / 66 |
| Return in a part other than piano | 11 / 64 | 15 / 64 | 52 / 66 |
| At least one transposed return | 0 / 64 | 0 / 64 | 19 / 66 |
| Four or more bars replayed exactly | 4 / 64 | 6 / 64 | 14 / 66 |
| Four-bar similarity gain over shuffled order | 0.0055 | 0.0137 | 0.0506 |
| Melodic steps wider than a perfect fifth | 5.79% | 8.42% | 6.77% |

I checked each part separately after hearing repeated piano figures. Across the two 48-bar panels, Qwen3 had **22 returns in 128 pieces** when counting each piece at most once, compared with 18 for Llama. Of those, 18 and 16 pieces respectively had an answer outside the piano. Twelve Qwen3 and ten Llama pieces had an answer outside the piano and no four-bar exact replay anywhere. Even with the larger sample, neither model had a transposed match in free generation. The original 66 validation scores are shared by both comparisons.

### Why did we hear so much piano and voice?

Length was a strong clue about instrumentation. Of 1,537 training movements, 756 were for solo voice and piano. Among the 23 movements exactly 48 bars long, **21** used that pairing. The seed 37 players chose those two instruments in 59 of 64 Llama generations and 61 of 64 Qwen3 generations. In contrast, the 66 written openings include 32 quartets, 30 songs and four orchestral excerpts. They can come from much longer pieces. The length-only and written groups have different mixes of instruments. The training counts suggest one explanation without isolating the cause.

I [matched the available instruments and starting meter](../data/research/classical/qwen3-ensemble-plan.md) to the same 66 validation openings. Each model generated all 48 bars with **zero notes supplied**. Both could rest any player or change meter. The table counts pieces with at least one match.

| [Same instrument list and first meter](../data/research/classical/qwen3-ensembles.json) | Llama | Qwen3 | Written scores |
|---|---:|---:|---:|
| Anywhere in 48 bars | 16 / 66 | 15 / 66 | 52 / 66 |
| Anywhere with transposition | 0 / 66 | 0 / 66 | 19 / 66 |
| From bars 1–16 into bars 17–48 | 10 / 66 | 7 / 66 | 40 / 66 |
| Anywhere in the quartet subset | 9 / 32 | 11 / 32 | 27 / 32 |

The gap between Qwen3 and Llama was −1.5 percentage points for a return anywhere, with a work-level interval of −17.6 to +15.7. Compared with the length-only panel we saw more returns for both players. That comparison also changes the sampling seeds and opening meters. The key result is the large gap to composers even when the allowed instruments match.

### Can it answer someone else's phrase?

I ran a [paired follow-up](../data/research/classical/qwen3-opening-plan.md) on all 66 suitable validation openings from 27 works, using the seed 37 models. Both players get exactly the same first 16 bars, a list of the parts heard there, the last known meter and a length request of 48 bars. Each generates 32 more bars. This time a match counts only when the entire earlier eight-note line is in the opening and the entire answer is in the continuation.

| [Answer to a supplied opening](../data/research/classical/qwen3-openings.json) | Llama | Qwen3 | Written continuation |
|---|---:|---:|---:|
| At least one return, out of 66 | 10 | 13 | 40 |
| At least one return outside the piano | 10 | 12 | 40 |
| A return at a different pitch | 0 | 3 | 14 |
| Four consecutive opening bars replayed exactly | 2 | 3 | 8 |

Both returned material from 9 of the 32 quartet openings. In the 30 song openings Llama managed one and Qwen3 four. The overall difference was +4.5 percentage points, with a work-level 95% interval of −3.1 to +13.0. All the sampled continuations reached the requested bar count. The comparison is exploratory and shares validation music with the earlier diagnostics.

### Can you hear the transpositions?

Here are **all three** transposed answers in that Qwen3 panel. Listen first to violin 1 alone. The opening comes first, then the model's answer starts five seconds into each clip. Each full MIDI contains 16 written bars and 32 generated bars. The MP3s use synthesized strings at a steady 100 BPM.

| Supplied opening | Bars and shift | First violin | Together | Complete MIDI |
|---|---|---|---|---|
| Haydn, Op. 64 No. 5, II | 4 → 44, down 7 semitones | [Solo](../data/research/classical/qwen3-audio/theme-5505-solo.mp3) | [Quartet](../data/research/classical/qwen3-audio/theme-5505.mp3) | [MIDI](../data/research/classical/qwen3-audio/theme-5505.mid) |
| Emilie Mayer, E minor, IV | 5 → 18, up an octave | [Solo](../data/research/classical/qwen3-audio/theme-5512-solo.mp3) | [Quartet](../data/research/classical/qwen3-audio/theme-5512.mp3) | [MIDI](../data/research/classical/qwen3-audio/theme-5512.mid) |
| Schumann, Op. 41 No. 3, I | 13 → 42, down 5 semitones | [Solo](../data/research/classical/qwen3-audio/theme-5562-solo.mp3) | [Quartet](../data/research/classical/qwen3-audio/theme-5562.mp3) | [MIDI](../data/research/classical/qwen3-audio/theme-5562.mid) |

The Mayer figure is the clearest to my ear. I hear the little downward turn twice, then the two lines go different ways. In the Schumann example the short repeated attacks on the opening side sound smoother in the answer. The detector ignores note duration. The Haydn match is a fast ascending scale lasting only 0.525 seconds between the first and eighth attacks. That could plausibly arise by chance.

## What changed

| At width 512 | Llama control | Qwen3 |
|---|---:|---:|
| Learnable parameters | 29,264,363 | 29,232,619 |
| Layers with full causal attention | 8 | 8 |
| Query heads × head width | 8 × 64 | 8 × 64 |
| Key/value heads | 8 | 4 |
| Per-head normalization of queries and keys | No | RMSNorm |
| Rotary base | 10,000 | 1,000,000 |
| SwiGLU intermediate width | 1,536 | 1,704 |
| FP32 key/value storage per 8,192-event stream | 256 MiB | 128 MiB |

We use Hugging Face's dense `Qwen3Model` as the event decoder. The [Qwen3 technical report](https://arxiv.org/abs/2505.09388) describes query/key normalization and grouped-query attention. The [small base configuration](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json) supplies the rotary base and the two-to-one head ratio. We keep the original query width and use the savings in the key and value projections to widen the feed-forward layers. The [implementation](../src/score_model.py) compares these changes together. An observed difference cannot isolate the effect of any individual feature.

The storage calculation counts only keys and values at the full context limit. Activations, feed-forward layers, score memories and optimizer state use additional space. The [Qwen3.5 hybrid](https://huggingface.co/docs/transformers/model_doc/qwen3_5) would replace three of every four full-attention layers with Gated DeltaNet layers. This experiment retains direct access to every earlier event in each layer.

### Does it cost more to train?

Qwen3 needed more GPU memory and processed fewer events per second on Colab L4s. It also **beat the best Llama validation loss earlier in training**. The first such evaluation was at update 2,250 for seed 37 (3.5003 bits per note) and update 2,000 for seed 71 (3.5875). Those points come from the [recorded training curves](../data/research/classical/qwen3-curves.html) measured every 250 updates. We ran all four jobs to 3,500 updates. A shorter schedule could produce a different result.

| L4 run | Best validation step | Median training events/s | Peak allocated MiB |
|---|---:|---:|---:|
| [Llama 37](../data/research/classical/score-v1/metrics.jsonl) | 3,250 | 29,294 | 13,361 |
| [Qwen3 37](../data/research/classical/qwen3-v1/metrics.jsonl) | 3,250 | 26,051 | 14,857 |
| [Llama 71](../data/research/classical/seed71/score-v1/metrics.jsonl) | 3,500 | 28,632 | 13,365 |
| [Qwen3 71](../data/research/classical/seed71/qwen3-v1/metrics.jsonl) | 3,500 | 26,161 | 14,865 |

Each speed is the rounded median of the 14 rates logged at the end of each 250-step training interval, excluding validation. GPU allocations varied across jobs. The Colab balance changed by 2.96 compute units over the two new Qwen3 runs. Both machines were released after local verification of their checkpoints.

## What the probes measure

The [batch replay](../experiments/classical_pairing.py) loads each run's local code archive after checking its file hashes. It rebuilds the transposed training windows, including the sorted, padded microbatches. The [recorded digests](../data/research/classical/qwen3-batches.json) matched across architectures for all 3,500 updates. Seed 37 replayed 56,215,917 sounding notes and seed 71 replayed 56,222,701. These are counts across repeated visits. The two architectures use different parameter shapes, so a matching seed does not imply matching initial weights.

The [attention probe](../experiments/classical_attention.py) reads queries at the four meters of bars 65–68 in 48 validation movements from 19 works. It uses each block's rotated keys, repeats the appropriate grouped keys and values, applies the causal mask and verifies the weighted values against the actual input to the output projection. Each movement contributes four queries per head per layer. Distant attention is the mean probability mass assigned to bars 1–48. The header is counted separately.

The [cache intervention](../experiments/score_history.py) predicts those same four bars after withholding access to the first 48 bars in self-attention. It retains the header, original rotary positions, part references and completed-bar summaries. Increases in loss measure how much this particular pathway helped predict the music. The reported intervals resample complete works.

At step 1,000, [distant attention](../data/research/classical/qwen3-v1/early/paired-attention.json) was 58.6% in Llama and 53.4% in Qwen3. Hiding those bars [cost the models](../data/research/classical/qwen3-v1/early/paired-history.json) 0.020 and 0.023 bits per note respectively. The paired difference was 0.003 with a 95% interval from −0.025 to +0.035. This is a useful check on interpreting the attention maps. More weight on older events can coexist with a similar dependence on them.

The [reference diagnostic](../experiments/classical_recall.py) separates pitch from reference distance in the shared prediction field. At the first instrument of eligible bars, the model gets the true musical history and instrument. We restrict choices to legal actions and use the generation temperature of 0.95. A cue means that the preceding two bars completed a matching eight-note phrase or copied a part from at least eight bars earlier. For actual distant copies with multiple legal distant sources, we also measure how often the model ranked the correct one first. These tests cover exact whole-part reuse. The separate [generation study](../experiments/classical_trial.py) counts melodic returns that preserve interval and onset sequences, including transpositions.

### Attention and prediction can tell different stories

[Explore the attention maps](../data/research/classical/qwen3-maps.html) by movement and head. At the selected seed 37 checkpoints, **Qwen3 paid less attention to distant bars on average, yet relied on them more for prediction**. Positive costs mean that removing earlier information made prediction worse. These are averages over the 48 matched excerpts. They can differ from note-weighted results on the full validation collection.

| Bars 65 to 68 | Llama | Qwen3 | Paired difference, 95% interval |
|---|---:|---:|---:|
| Share of meter attention on bars 1 to 48 | 53.8% | 48.8% | −5.0 points [−6.0, −4.2] |
| Full context, bits per note | 3.512 | 3.155 | −0.357 [−0.465, −0.259] |
| Extra cost of removing bars 1 to 48 from attention | 0.084 | 0.184 | +0.100 [+0.008, +0.207] |
| Extra cost of removing those bars from attention and both memories | 0.267 | 0.483 | +0.216 [+0.054, +0.395] |

The attention measurement uses the meter query. The prediction cost aggregates all event decisions in the passage. Even a strong dependence on remote notes can reflect instrumentation, key or texture. The generation study is the direct test of whether a theme returned.

The [replication](../data/research/classical/seed71/qwen3-v1/evaluation/history.json) showed the same pattern. Distant attention fell from 53.9% to 47.3%. Hiding bars 1–48 from attention increased Llama's loss by 0.072 and Qwen3's by 0.283 bits per note. The difference was +0.211, with a work-level 95% interval of +0.093 to +0.349. Using the full attention history helped Qwen3 in 38 of the 48 passages. The median gain was 0.143 bits per note. A few large gains pull the mean up.

### What did the earlier bars help it predict?

I separated the decisions in those four-bar excerpts using the [recorded losses](../experiments/score_history.py). A note counts as previously heard if it had the same pitch, beat position, instrument and meter. Duration and dynamics can differ. The history includes references that sounded earlier notes again. Among the 2,344 explicitly predicted pitches, 498 had their latest such match in bars 1–48. These are individual attacks. They need no surrounding melodic match.

| Extra bits per decision after hiding bars 1–48 | Decisions | Llama 37 | Qwen3 37 | Llama 71 | Qwen3 71 |
|---|---:|---:|---:|---:|---:|
| Pitch last matched in bars 1–48 | 498 | 0.091 | 0.400 | 0.087 | 0.560 |
| Pitch matched since bar 49 | 1,047 | 0.039 | 0.158 | 0.024 | 0.164 |
| Pitch with no such earlier match | 799 | −0.005 | 0.053 | 0.017 | 0.055 |
| Write a new part or choose its reference distance | 704 | 0.072 | 0.018 | 0.053 | 0.080 |

For the oldest matches the additional cost in Qwen3 relative to Llama was +0.309 bits per pitch in seed 37 (95% interval +0.098 to +0.594) and +0.473 in seed 71 (+0.177 to +0.894). The [calculation](../experiments/classical_compare.py) weights each decision equally, with paired resampling over the 18 works that had such a match. These are exploratory subgroups. The same works appear in both seeds.

On the original per-passage scale, pitch explained 0.116 of Qwen3's 0.184 bits per note of extra loss in one seed and 0.153 of 0.283 in the other. The effect on reference decisions varied between seeds. This supports a specific interpretation. Once the composer has led the music back to familiar ground, Qwen3 makes better use of the earlier notes. Generating the turn back is a separate problem.

The validation reference probe also exposes a weak point. When there was a recent cue and a distant part really did return, the two players ranked the right source first about 83% of the time among several legal distant sources. With no cue their accuracy was only 22.6% and 20.5% respectively. Here a cue means a detected return finished, or a distant part was copied, in either of the preceding two bars. The test supplies the instrument and conditions source ranking on a distant reuse actually occurring.

This distinction held in the [second run](../data/research/classical/seed71/qwen3-v1/evaluation/recall.json). With a cue, first-choice accuracy was 83.0% for Llama and 82.6% for Qwen3. Without a cue, they chose correctly in 30 and 31 of 146 cases respectively. Most of the new model's advantage lies elsewhere.

### What happens when the player supplies its own history?

I [asked both models to score each other's music](../data/research/classical/qwen3-contexts.json). The same decision is scored twice. Both decoders see the same earlier notes, the current meter and the identity of the next instrument. The numbers are mean probabilities of **exactly reusing a part from at least eight bars earlier** at eligible first-instrument decisions. This is different from the measure of melodic returns per piece.

| First 48 bars, seed 37 | Eligible decisions | Recent cue | Actual reuse | Llama expects | Qwen3 expects |
|---|---:|---:|---:|---:|---:|
| 66 written openings | 2,382 | 28.4% | 12.55% | 10.58% | 10.41% |
| 64 Llama generations | 2,187 | 9.6% | 4.66% | 4.81% | 3.75% |
| 64 Qwen3 generations | 2,182 | 7.7% | 3.30% | 3.41% | 2.91% |

In seed 37 both models expect much less reuse once they read generated music. On its own histories Qwen3 gives reuse 27.1% probability following a cue and only 0.89% otherwise. Simply weighting those two numbers by the written cue frequency would raise the average from 2.9% to about 8.3%. This is a descriptive calculation. Recent cues already contain evidence of repetition. The music can differ in many other ways too.

| [First 48 bars, seed 71](../data/research/classical/seed71/qwen3-contexts.json) | Eligible decisions | Recent cue | Actual reuse | Llama expects | Qwen3 expects |
|---|---:|---:|---:|---:|---:|
| 66 written openings | 2,382 | 28.4% | 12.55% | 10.02% | 10.57% |
| 64 Llama generations | 2,245 | 10.5% | 4.90% | 5.15% | 5.19% |
| 64 Qwen3 generations | 2,268 | 13.6% | 9.17% | 7.16% | 8.51% |

The second Qwen3 run repeated whole parts much more often. Once there was a cue it actually reused a distant part on **57.5%** of eligible decisions, above the 37.7% in written music. Without a cue, it did so on **1.58%**, below the written 2.58%. These histories come from different sampling seeds and can have different instrumentation. Both runs suggest testing a way to **initiate** a return. A blanket increase in copying could reinforce passages that are already repeating.

### Can the detector mistake accompaniment for a theme?

Yes. I listened to excerpts from the Qwen3 piece with the most detected returns at each length. [Compare two moments in piece 137](../data/research/classical/qwen3-audio/return-137.mp3). I hear the same quiet piano pattern under two quite different vocal gestures. All five matches in the [full song](../data/research/classical/qwen3-audio/qwen3-137.mp3) were in the piano. In [piece 202](../data/research/classical/qwen3-audio/return-202.mp3), 12 of 13 were piano matches. I heard a much busier piano part in those excerpts from the [160-bar piece](../data/research/classical/qwen3-audio/qwen3-202.mp3). A higher return score alone would be a poor training reward.

## An unexpected agreement in the quartet

[Play the two continuations](../data/research/classical/qwen3-listen.html) and jump to bar 17. Both models reproduce **exactly the same seven bars** before they diverge. All note attributes match after expanding references. I heard Qwen3 build to a louder pulse, while Llama broke into shorter accents followed by a softer descent. Neither ending felt conclusive.

The [decoded score audit](../data/research/classical/continuations/handoff.json) explains how they agreed. In the first 16 bars of Mendelssohn's quartet, bars 2, 6 and 16 sound identical under our encoding. We always name the latest occurrence of a part. All four instruments at bar 16 therefore request a ten-bar jump to bar 6. At bar 17 both models keep jumping ten bars and bring back bar 7. The written score brings back bar 3. The models' choice is a plausible continuation, even though it differs from the original.

### Can a label steer the first violin?

I replaced the reference to bar 6 with a reference to bar 2 in the model's input at bar 16. The decoder verified that the two inputs produce identical MIDI events. Both point to the same part in memory. Naming the earlier occurrence is a diagnostic intervention outside the usual training convention. The experiment supplies the first violin's identity and measures its chance of reusing bar 3 at temperature 0.95.

| What the first violin sees at bar 17 | Llama | Qwen3 |
|---|---:|---:|
| Ordinary opening | 0.12% | 0.42% |
| Change only the first violin's reference label | 93.43% | 75.39% |
| Change all four labels | 95.82% | 91.84% |
| Swap only the four track embeddings, keep the original bar summary | 95.88% | 91.86% |
| Swap only the bar summary, keep the original track embeddings | 0.12% | 0.41% |

The [activation swap](../experiments/classical_handoff.py) locates the effect in the past track embeddings. The summary at the next meter made little difference here. In another intervention I left bar 16 untouched, then gave violin 1 the composer's choice in bar 17. Given violin 2 as the next instrument, the probability of it following the same earlier passage rose from 0.13% to 22.29% in Qwen3 and from 0.08% to 85.34% in Llama. Swapping the first violin's retrieved note vector alone left both under 0.2%. A single passage cannot establish a general advantage for either model.

[Hear the two Qwen3 takes](../data/research/classical/continuations/relabel/quartet.mp3). The ordinary take starts at 0 seconds and the changed take starts at 13 seconds. The first 2.4 seconds of each come from the same opening. I could hear the second take restart the short bouncing figure before the high strings entered. The [counterfactual replay](../experiments/classical_relabel.py) regenerated the ordinary take exactly with the same seed. It then changed only the cached references from the opening. The second take chose bar 3 for both violins and differed in the lower parts. Only bars 21 and 25 matched the whole written bar. The composer's continuation was used for scoring alone.

### How common is the ambiguity?

The [corpus count](../data/research/classical/qwen3-aliases.json) considers nonempty bars followed by another bar within the same training window. It requires two or more identical earlier bars within the 128-bar reference range, all present parts pointing to the same most recent bar, and at least two different continuations in that history. Each comparison includes meter, instruments, note positions, pitch, velocity and duration.

| Complete-bar transitions | Training | Validation |
|---|---:|---:|
| Nonempty bar with a successor | 212,844 | 14,101 |
| Multiple earlier continuations under this definition | 2,254 | 80 |
| Movements containing at least one such case | 520 / 1,537 | 23 / 81 |
| Next bar matches only an older continuation | 1,559 | 50 |
| Next bar matches the most recent continuation | 266 | 16 |
| Next bar matches neither | 429 | 14 |

The conflict occurs in about 1% of the training transitions. An older continuation is frequently correct **within this subset**. Many other repeats have only one relevant source. A blanket rule to choose the oldest copy would need a separate test.

### Can we use this to improve the player?

I [tested one decision per movement](../data/research/classical/qwen3-alias-probe.json) using a less restrictive condition. The first instrument's part must have two identical earlier copies with different successors available for the instrument that plays next. Its identity and meter are provided. The selection uses the first eligible decision in each validation movement and never checks which successor is right. I replaced just the earlier label on the first part with the oldest available alternative that leads somewhere different.

Across 45 movements from 22 works, 27 written answers followed that alternative, six followed the latest copy and 12 did something else. With seed 37 Qwen3's mean probability assigned to the written answer rose from 29.0% to 41.5%. The paired gain was 12.5 percentage points, with a work-level 95% interval of 3.8 to 20.8 points. Llama rose from 29.6% to 45.5%. Both improved on 32 decisions. These were deliberately selected ambiguous decisions.

I then [specified a rule](../data/research/classical/qwen3-alignment-plan.md) that can operate as a score unfolds. Among identical earlier parts with different known successors, the [rule](../experiments/classical_alignment.py) chooses the longest matching lead-in for the same instrument. It favors the earliest occurrence if tied. Only the consumed reference distance changes. The model still predicts the original labels, and decoding both versions must produce identical notes.

**Keep the ordinary representation.** The rule changed 1,618 references in 57 of the 81 validation movements. On seed 37, [Qwen3](../data/research/classical/qwen3-v1/evaluation/alignment.json) worsened from 3.30365 to 3.31304 bits per note. The increase was 0.00939 with a 95% interval of 0.00539 to 0.01355. [Llama](../data/research/classical/score-v1/evaluation/alignment.json) worsened from 3.61474 to 3.62390. These tests use the same validation collection that motivated the rule. The broad rule changes more instruments and more decisions than the narrow diagnostic.

On [seed 71](../data/research/classical/seed71/qwen3-alias-probe.json), changing just that one ambiguous source increased the probability of the written answer from 33.5% to 43.2% for Qwen3. It improved 32 of 45 decisions. Yet the broader rule [again raised Qwen3 loss](../data/research/classical/seed71/qwen3-v1/evaluation/alignment.json) from 3.23790 to 3.24688 and [Llama loss](../data/research/classical/seed71/score-v1/evaluation/alignment.json) from 3.63170 to 3.63944. Changing labels is useful for understanding the model. The same intervention can harm other decisions later in the piece.

### What I heard in the other two continuations

I listened in a separately randomized order before revealing the model names. In the [Lehmann song](../data/research/classical/qwen3-audio/qwen3-Lieder.mp3) I preferred Qwen3's sustained vocal line and descending answer after the piano's louder turn. [Llama](../data/research/classical/qwen3-audio/baseline-Lieder.mp3) repeated short syllables, broke into a rolling piano solo and returned quite abruptly. The handoff is 19.2 seconds in.

In the Brahms finale, I preferred [Llama's](../data/research/classical/qwen3-audio/baseline-Hauptstimme.mp3) interplay of wind and string lines. [Qwen3](../data/research/classical/qwen3-audio/qwen3-Hauptstimme.mp3) thinned the texture near the end, leaving one exposed high note before a sudden swell. The handoff is at 38.4 seconds. These are impressions of specific renders, with one seed per opening and a common MIDI synthesizer.

The two unprompted examples begin with a length request alone. In [Qwen3's take 101](../data/research/classical/qwen3-audio/qwen3-101.mp3) the piano starts with a clear rising figure, then settles into widely spaced chords under a sustained voice. I liked the low reply in [take 116](../data/research/classical/qwen3-audio/qwen3-116.mp3) and the delicate piano fill around 30 seconds. The Llama take on that seed stays on the pulsing opening chord longer than I would like.

### When the model chose the orchestra

[Listen for 13 seconds](../data/research/classical/seed71/qwen3-panel-48-5/sample-339-excerpt.mp3) · [Full audio](../data/research/classical/seed71/qwen3-panel-48-5/sample-339.mp3) · [MIDI](../data/research/classical/seed71/qwen3-panel-48-5/sample-339.mid)

I picked generation 339 for its unusually large ensemble. The second Qwen3 player got just the length, chose 6/8 and wrote 4,238 sounding notes across 25 parts. At 59.4 seconds, 18 parts start notes in a single bar. At 63 seconds only five do. By 66.6 seconds 18 are playing new notes again. I hear the wind and string lines thin out around a sustained figure, followed by a rush of short notes. That contrast works well. The beginning and middle both get crowded and I find it hard to follow the top line through the changes. The model chose the continuation marker after bar 48.

## Generate a sample

The sampler reads the backbone from the saved checkpoint. This writes MIDI, raw model rows and a JSON summary for a [48-bar quartet](../data/research/classical/qwen3-quartet/sample-501.mp3) with [627 generated notes](../data/research/classical/qwen3-quartet/sample-501.mid). The seed 37 weights and the classical data must be present locally. The model predicted a continuation marker at the end of this example.

```bash
python -m experiments.classical_evaluate \
  --weights data/research/classical/qwen3-v1/best.pt \
  --out data/research/classical/my-qwen3-samples \
  --seeds 501 --length 48 --temperature 0.95 --threads 2 \
  --ensemble string-quartet --first-meter 3/4
```

The other presets are `voice-piano`, `solo-piano` and `choir`. They restrict which parts can play. Each part can rest and the meter can change. Omit both `--ensemble` and `--first-meter` for the length-only sampler used in the main study.

## Reproduce the comparison

Use the dependencies and dataset from [the classical training guide](classical.md#reproduce-the-experiment). Both CLIs support `--backbone qwen3`. Omit that option to reproduce the Llama control. A checkpoint stores the decoder choice. Reusing an optimizer state across these architectures is rejected. The score-specific clock and pitch rotary variants remain Llama-only.

For a local check, install `pytest` alongside the training dependencies. The first command exercises the Score and classical tests. The full music suite also uses optional `scikit-learn` for two MIDI quality tests. I used NumPy 2.2.6 and scikit-learn 1.7.2 for that run. The repository's nested legacy Lightning tests are separate.

```bash
python -m pytest -q -W error::RuntimeWarning tests/test_classical*.py tests/test_score*.py
python -m pytest -q -W error::RuntimeWarning tests/test_*.py
```

The [default eight-thread CPU run](../data/research/classical/qwen3-native-retest.log) passed 264 classical and Score tests. The [broader music run](../data/research/classical/qwen3-music-final.log) passed 633 tests with `OMP_NUM_THREADS=2` and the optional packages. Both runs included the [pointer regression](learnings.md#a-reproducibility-issue-in-the-optional-pointer). Neither training arm used that optional pointer. Unfiltered repository-wide collection also visits older tests that require the missing MNIST module, `sh` and `pkg_resources`.

The commands below assume the archived plain Score controls in `score-v1` under each root. Give new training runs a fresh output directory. The CLI retries transient VM allocation failures and releases each runtime after verifying the transfers. Each job writes its own metrics, [training curves](../data/research/classical/qwen3-v1/loss.html), code snapshot and selected weights.

Both Qwen3 jobs used `--temporary-optimizer` to conserve local disk space. They retained the [seed 37](../data/research/classical/qwen3-v1/best.pt) and [seed 71](../data/research/classical/seed71/qwen3-v1/best.pt) inference checkpoints. The temporary optimizer backups were removed after verification. Omit that flag if you need to restore the complete optimizer state after a successful run.

```bash
set -e
study=data/research/classical
for seed in 37 71
do
  root="$study"
  set -- --classical-test
  if [ "$seed" = 71 ]; then root="$study/seed71"; set --; fi
  python -m experiments.colab --view score --backbone qwen3 \
    --classical data/training/classical/classical.npz --out "$root/qwen3-v1" \
    --gpu L4 --steps 3500 --micro 4 --effective 8 --width 512 --layers 8 \
    --lr 0.0003 --transpose 4 --full-every 250 --seed "$seed" \
    --temporary-optimizer "$@"
done
python -m experiments.classical_curves
python -m experiments.classical_pairing
```

Select each player's lowest full validation loss. Score held-out music in FP32 locally. For seed 37 compare with the Colab mixed-precision evaluation. Keep the second seed's test split closed. The comparison checks the checkpoint hashes and recorded specifications, learning rates, note counts and generation seeds.

```bash
for root in "$study" "$study/seed71"
do
  set --
  splits=validation
  if [ "$root" = "$study/seed71" ]; then set -- --replication; else splits="validation test"; fi
  for run in score-v1 qwen3-v1
  do
    python -m experiments.classical_timing --folder "$root/$run" --split $splits --recall
    python -m experiments.classical_evaluate --weights "$root/$run/best.pt" \
      --out "$root/$run/evaluation" --history
    python -m experiments.classical_attention --weights "$root/$run/best.pt" \
      --out "$root/$run/evaluation/attention.json"
  done
  for arm in baseline qwen3
  do
    python -m experiments.classical_trial --root "$root" "$@" --generate "$arm"
  done
  python -m experiments.classical_trial --root "$root" "$@" --qwen3
  python -m experiments.classical_similarity --root "$root" --qwen3
  python -m experiments.classical_compare --root "$root" "$@" --qwen3
  python -m experiments.classical_contexts --root "$root"
  python -m experiments.classical_aliases --root "$root" --probe
  python -m experiments.classical_alignment --root "$root" --player baseline
  python -m experiments.classical_alignment --root "$root" --player qwen3
done
```

### Listening

Use `node`, FFmpeg, the soundfont and the local FluidSynth dependencies from [the earlier study](classical-motif-training.md). Generate one continuation per collection. Select the median opening by note count in the first 16 bars among validation movements at least 32 bars long. Form the instrument list from those 16 bars and carry the last observed meter forward. Both models receive identical rows through the meter of bar 17 and a 32-bar length request. Only the opening belongs to the original composer. The two length-only examples use the previously fixed seeds 101 and 116. Order is randomized separately for each pair and saved locally.

```bash
python -m experiments.classical_continue --player baseline
python -m experiments.classical_continue --player qwen3
python -m experiments.classical_ab
python -m experiments.classical_handoff
python -m experiments.classical_relabel
python -m experiments.classical_cue
python -m experiments.classical_examples
python -m experiments.classical_aliases
python -m experiments.classical_openings --generate baseline
python -m experiments.classical_openings --generate qwen3
python -m experiments.classical_openings
python -m experiments.classical_examples --openings
python -m experiments.classical_openings --ensemble-only --generate baseline
python -m experiments.classical_openings --ensemble-only --generate qwen3
python -m experiments.classical_openings --ensemble-only
python -m experiments.classical_maps
orchestra=data/research/classical/seed71/qwen3-panel-48-5/sample-339
python -m experiments.classical_audio "$orchestra.mid" --seconds 360
ffmpeg -v error -y -i "$orchestra.mp3" \
  -af 'atrim=start=58.2:duration=13,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.15,afade=t=out:st=12.4:d=0.6' \
  -b:a 160k "$orchestra-excerpt.mp3"
python -m experiments.classical_bundle
```
