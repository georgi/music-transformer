# Does predicting a return help the player write one?

[Listen blind](../data/research/classical/motif-study.html) · [Loss chart](../data/research/classical/motif-v1/loss.html) · [Per-step CSV](../data/research/classical/motif-v1/loss.csv) · [Paired results](../data/research/classical/motif-comparison.json)

**Keep next-event cross-entropy as the default.** The extra timing head gave us a way to inspect the model's next decision. Its small gain in spontaneous returns reversed on a fresh pair of training runs. The best-supported problem is initiating a return when the immediate past provides little evidence of one.

## What happened when the models composed

The first experiment used training seed 37. The small increase in spontaneous returns is uncertain. Only one matched seed had a return from both models, six had one from the baseline alone and nine had one from the motif model alone. The change was **+4.7 percentage points**, with a 95% paired interval from −6.3 to +17.2 points.

| 48-bar check | Baseline | Motif | Validation openings |
|---|---:|---:|---:|
| Pieces with a qualifying return | 7/64 | 10/64 | 52/66 |
| Pieces with a return without a recent cue | 3/64 | 7/64 | 47/66 |
| Return bars / eligible bars | 8/2,298 | 20/2,334 | 160/2,475 |
| Pieces with a transposed return | 0/64 | 0/64 | 19/66 |
| Pieces replaying four or more whole bars | 2/64 | 4/64 | 14/66 |
| Four-bar similarity gain | 0.0050 | 0.0067 | 0.0506 |
| Leaps over seven semitones | 8.5% | 6.0% | 6.8% |
| Notes per bar | 19.0 | 19.7 | 16.0 |

Two generations accounted for eight of the motif player's 20 return bars. Nine of those 20 return bars were in passages that replayed at least two consecutive sounding bars exactly, against 2/8 for the baseline and 27/160 for the reference scores. Neither player repeated any one- to four-bar unit three times consecutively in the short panel. There were no exact matches to training phrases under the 16-note check. These tests cover limited forms of repetition and memorization.

Instrumentation matters here. Among openings with comparable piano attacks, returns occurred in 7/60 baseline pieces, 8/61 motif pieces and 21/29 validation scores. None of those piano scores had a transposed return. The overall transposition gap partly reflects how frequently the short generations chose voice and piano. In a separate length check, 9 of 13 validation movements lasting 48 to 64 bars had a return in their first 48 bars.

At 160 bars the baseline had a return in 2/8 pieces and the motif model in 3/8, versus 28/29 validation openings. The baseline had 22 return bars concentrated in two pieces, compared with five for the motif player. The [four-bar order check](../data/research/classical/motif-trial-similarity.json) favored the baseline by 0.0063 at this length. At 48 bars it favored the motif model by 0.0017. Both intervals include zero.

### What the return looks and sounds like

[Hear two passages from seed 119](../data/research/classical/motif-audio/return-119.mp3). The motif model reproduced bars 4–11 at bars 16–23. The 184 notes match by part, position, pitch, velocity and duration. This is the clearest example of why four detected return bars can describe one musical gesture. In the baseline version a similar vocal line comes back over a different piano part. We added this comparison to the listening page after scoring because it was the only seed with a return in both takes.

I [listened before revealing the labels](../data/research/classical/motif-audio/listening.md) for seeds 101 and 116. I preferred the motif player's longer piano introduction on 101 and the baseline's clearer voice on 116. On 115 the repeated piano pattern was audible but sounded more like a running exercise than a distinct new section. These are brief subjective checks.

Some piano accents stood out on playback. For example, the baseline on 101 jumped from MIDI velocity 36 to 96 at 9.9 and 33.0 seconds. A rise of at least 36 between consecutive attacks within two quarter notes occurred in 1.01% of baseline piano pairs, 1.22% of motif pairs and 1.26% of real pairs. This exploratory check uses the maximum velocity of each chord. A blanket rule to flatten these changes would also affect many written accents.

### What happens on its own music?

On its [48-bar generations](../data/research/classical/motif-v1/evaluation/free-timing.json), the head estimated a return probability of **4.16%** on average. Only **0.86%** of eligible bars began a return. Without a recent cue it predicted 3.52% and produced 0.33%. The forecast was measured by replaying each unedited sample from the start. The model's prediction becomes a poor guide to its actual behavior in free composition.

The gap persists within the piano subset. Recent cues were present at 8.8% of eligible bars in generated piano pieces and 27.3% in validation piano openings. Even without a cue the model began a return in only 5/2,020 eligible bars versus 27/733 in the written music. A useful next test would ask the player to choose an earlier source when a return begins and measure how much it varies the source.

## What changed with a second training seed?

We repeated both runs with training seed 71 and the same L4 configuration. The first run's small validation advantage reversed. These figures come from the full mixed-precision validation logs used to choose each checkpoint. The float32 scores above are a separate measurement.

| Training seed | Selected step in both arms | Baseline bits per note | Motif bits per note | Difference |
|---|---:|---:|---:|---:|
| 37 | 3,250 | 3.61471 | 3.61160 | −0.00311 |
| 71 | 3,500 | 3.63181 | 3.68033 | +0.04851 |

Both training seeds showed the same divergence between the two objectives. The [second motif run](../data/research/classical/seed71/motif-v1/loss.csv) had its lowest validation bar loss at step 2,000, with 0.391 bits per eligible bar. It rose to 0.449 by step 3,500. Next-event loss over the same steps fell from 4.119 to 3.680. The [second baseline](../data/research/classical/seed71/score-v1/loss.csv) used the same logged note counts and learning rates throughout. We did not open the test split during replication.

The [replication results](../data/research/classical/seed71/motif-comparison.json) use a separate set of 64 paired generations. A generation seed fixes the random draws and a training seed determines the initial weights and training stream. We changed both between experiments, so we cannot isolate which source of randomness produced the reversal.

| 48-bar outcome | First baseline | First motif | Second baseline | Second motif |
|---|---:|---:|---:|---:|
| Pieces with a return | 7 | 10 | 11 | 10 |
| Pieces with a return without a recent cue | 3 | 7 | 6 | 4 |
| Pieces replaying at least four whole bars | 2 | 4 | 4 | 1 |
| Pieces with a short loop | 0 | 0 | 3 | 3 |
| Four-bar similarity gain | 0.0050 | 0.0067 | 0.0055 | 0.0036 |

The second difference in return frequency was −1.6 percentage points, with a paired 95% interval from −14.1 to +10.9 points. The two exact paired tests gave p = 0.61 and p = 1.00. The four-bar order comparison changed sign too. The data support keeping the original player while using the timing head for diagnosis. Two training seeds leave considerable uncertainty about small effects.

## What happened on written music

Both training runs chose step 3,250 out of 3,500. The motif model saved about 0.003 bits per note on validation. The difference disappeared on unseen test works. The local float32 comparison used the same 202,631 test notes and 97 windows in both models.

| Measure | Baseline | Motif |
|---|---:|---:|
| Parameters | 29,264,363 | 29,264,876 |
| Validation bits per note | 3.61474 | 3.61186 |
| Test bits per note | 3.08715 | 3.08740 |
| Test quartets, 28 movements | 3.43721 | 3.42736 |
| Test songs, 48 works | 3.11269 | 3.12591 |
| Test orchestral scores, 4 movements | 2.27712 | 2.28277 |

The paired test difference was **+0.00024 bits per note** with a 95% interval from −0.00816 to +0.00835. Thirteen of 29 groups improved. The collection breakdown is descriptive. All 141 logged training updates matched in learning rate and note count. Colab's [mixed-precision test](../data/research/classical/motif-v1/evaluation/colab-test.json) scored 3.08728 with the same weights, note counts and motif counts as the local run.

### Can it tell when a theme will return?

On the [test movements](../data/research/classical/motif-v1/evaluation/test-details.json), the head did better at ranking bars than estimating the probability of a return.

| Test subset | Returns / eligible bars | Within-movement AUC | 95% interval |
|---|---:|---:|---:|
| All returns | 978 / 10,353 | 0.650 | 0.617–0.686 |
| No recent cue | 289 / 6,230 | 0.632 | 0.579–0.672 |
| Transposed returns | 305 / 10,353 | 0.559 | 0.497–0.608 |

Among the highest-scoring fifth of bars, the head predicted 33.4% returns and 22.0% actually returned. Restricting to bars without a recent cue made this gap larger at 23.2% predicted and 9.4% observed. The head's overall loss was 0.439 bits per eligible test bar versus 0.452 for a constant prediction based on the training frequency.

Validation loss for the head reached its minimum of 0.391 bits per eligible bar at step 1,750. It climbed to 0.435 at step 3,250 and 0.465 by step 3,500 even as note prediction improved overall. This is consistent with the auxiliary task overfitting. The experiment kept its original note-based selection rule throughout.

### Does this internal signal affect a decision?

We changed the final bar-start state along the direction learned by the head. We held the first instrument fixed and measured its probability of choosing a legal part from at least eight bars back. The two interventions span one logit of predicted return. Both used about 5.7% of the original state's length at the selected checkpoint.

| Validation context | Decisions | Weaker signal | Unchanged | Stronger signal | Change in percentage points, 95% interval |
|---|---:|---:|---:|---:|---:|
| No recent cue | 7,921 | 0.95% | 1.18% | 1.48% | +0.53 [0.36, 0.77] |
| Recent cue | 4,935 | 28.48% | 30.87% | 33.18% | +4.70 [3.60, 6.02] |
| All | 12,856 | 11.52% | 12.58% | 13.65% | +2.13 [1.42, 2.98] |

Across all decisions, the largest absolute effect from 16 equal-length control directions was 0.58 percentage points. The state influences the next copy decision. The absolute effect is much larger after a cue, partly because copies are already common then. Without a cue, the relative change is large but the final probability is still under 1.5%. The held-out scores themselves chose older parts in 1.91% and 35.95% of the two respective cases.

The [early checkpoint](../data/research/classical/motif-early/evaluation/validation-details.json) also showed a larger absolute difference after a cue, 8.71 versus 0.86 points. Shifting that readout by the same amount required a larger change to the hidden state. Compare the pattern across contexts within a checkpoint. The two interventions differ in size across checkpoints.

## What changed in pretraining

The [frozen model study](classical-motif-probe.md) found that bar-start activations contained some information about when a theme would return. We tested whether teaching that prediction explicitly would change what the player writes.

The control is the [classical Score player](classical.md). Its eight-layer, 512-wide decoder predicts an event and its attributes. The second player adds a single linear readout with 513 parameters to the final state at the meter token. At that point the player knows the length, instrumentation, preceding music and current meter. It has seen none of the current bar's notes. The new head is training supervision only. Sampling uses the same event and attribute heads in both runs.

The objective for an optimizer update is

\[
L = \frac{\sum_i -\log p(x_i \mid x_{<i})}{N_{\mathrm{notes}}}
  + 0.25\,\frac{\sum_{b\in E} \mathrm{BCEWithLogits}(w^T h_b+c,y_b)}
                   {\max(1, |E|)}.
\]

Both denominators span all microbatches in that update. Sounding notes include those encoded by whole-part references. The auxiliary sum includes only bars with a possible prior source in this window. A batch with no eligible bars contributes zero auxiliary loss. The optimizer uses natural logs and the charts report bits. Only the first term on full validation chooses a checkpoint.

The [label builder](../src/score_motif.py) expands part references before finding matches. It looks for a run of eight successive single attacks in the same part with at least four distinct pitches. Chords or gaps above three quarter notes break the line. The pitch intervals and onset spacings must agree, allowing a constant transposition. The two starts must be at least eight bars apart and the earlier run must finish before the target bar. Overlapping matches in one part merge into one onset. Each positive bar counts once regardless of how many players return. This rule misses rhythmic and melodic variation, and can count an accompaniment figure.

The resulting labels accompany the batch separately. Training transposition preserves them. For the harder subset we exclude bars where either of the preceding two bars completed a matching run or used a whole-part reference at least eight bars back. This is a causal test for a recent cue. A longer ongoing repetition may still enter that subset.

## How to interpret the checks

* **Generation.** The [comparison plan](../data/research/classical/motif-study.md) fixes seeds 101–164 in batches of eight for the main 48-bar check. Seeds 201–208 in batches of four test longer 160-bar outputs. The only prompt is length. Temperature is 0.95. All samples count, including continuation endings. The primary outcome is the fraction of pieces with a qualifying return. Counts come from the original events before MIDI playback adjustments. Pairing holds the random seed fixed while the players make independent musical choices.
* **Similarity.** The [four-bar check](../experiments/classical_similarity.py) compares pitch-class attack histograms in the two halves of each bar. We normalize each bar and concatenate four bars with at least three active bars and four pitch classes. For each phrase we take the best cosine similarity over earlier phrases at least eight bars away, searching all 12 common transpositions. The control repeats the entire search for the 23 other orders of those target bars. We subtract the control mean and give each piece equal weight. This exploratory check measures how much the order helps beyond a shared pitch collection.
* **Timing.** We compare the head's estimate with actual returns both on written scores and on its own saved generations. Within each movement with positives and negatives, AUC measures the probability that a positive gets a higher score than a negative, with half credit for ties. Each eligible movement gets equal weight. Subset scores use the same head, which was trained on all returns.
* **Intervention.** At each eligible bar we hold the first instrument fixed and replay its legal lag choices. We add or subtract the smallest vector that shifts the readout by half a logit. We measure the probability assigned to whole-part copies at least eight bars back at temperature 0.95. We also try 16 equal-length directions orthogonal to the learned readout. This [local intervention](../experiments/classical_intervention.py) changes only the final state used to score that choice. It does not roll forward, change the listening samples, or establish that a whole theme would return.
* **Uncertainty.** For note loss we resample groups of related works and recompute the ratio of total bits to total notes. For generation we resample matched seeds. The reported intervals are percentile intervals over 20,000 draws for the paired outcomes. These intervals omit variability from retraining. A small or constant count can make the bootstrap uninformative. We also report the exact two-sided paired test on seeds where the models disagree.

## Reproduce the comparison

Use the [classical corpus and baseline](classical.md#reproduce-the-experiment) in the same workspace. Use a fresh run directory for a new training run. This Colab CLI command starts from random weights and tests the selected model when training finishes.

```sh
study=data/research/classical
python -m experiments.colab --view score \
  --classical data/training/classical/classical.npz --out "$study/motif-v1" \
  --gpu L4 --fallback-gpu H100 --fallback-gpu A100 --steps 3500 \
  --micro 4 --effective 8 --width 512 --layers 8 --lr 0.0003 \
  --seed 37 --transpose 4 --full-every 250 --motif-weight 0.25 \
  --classical-test --temporary-optimizer
```

Run the following checks on the two validation-selected checkpoints. Sampling resumes by complete batches. Keep each run with its own samples. The scripts check weight and dataset hashes before comparing them. The listening page uses the [same synthesizer](../experiments/classical_audio.py) for every take. It needs the local soundfont, Node modules and FFmpeg used for the classical study. The exported page embeds the recordings and MIDI for offline playback.

```sh
python -m experiments.classical_timing --folder "$study/score-v1" --split test validation
python -m experiments.classical_timing --folder "$study/motif-v1" --split test validation --intervene
python -m experiments.classical_trial --generate baseline
python -m experiments.classical_trial --generate motif
python -m experiments.classical_trial
python -m experiments.classical_similarity
python -m experiments.classical_timing --folder "$study/motif-v1" \
  --trial "$study/motif-trial.json" --intervene
python -m experiments.classical_compare
python -m experiments.classical_listen
python training_stats.py "$study/motif-v1"
```

### Independent replication

The [replication plan](../data/research/classical/seed71/plan.md) changes the training seed to 71 and uses 64 fresh generation seeds, 301–364. It keeps the corpus, L4 hardware, schedule, selection rule and sampler fixed. It leaves the test split closed. The commands below run the two jobs sequentially and use the same local sample batches as a parallel launch.

```sh
set -e
repeat="$study/seed71"
for arm in score motif
do
  set --
  if [ "$arm" = motif ]; then set -- --motif-weight 0.25; fi
  python -m experiments.colab --view score \
    --classical data/training/classical/classical.npz --out "$repeat/$arm-v1" \
    --gpu L4 --steps 3500 --micro 4 --effective 8 --width 512 --layers 8 \
    --lr 0.0003 --seed 71 --transpose 4 --full-every 250 --temporary-optimizer "$@"
done
for arm in baseline motif
do
  python -m experiments.classical_trial --root "$repeat" --replication --generate "$arm"
done
python -m experiments.classical_trial --root "$repeat" --replication
python -m experiments.classical_similarity --root "$repeat"
python -m experiments.classical_compare --root "$repeat" --replication
python -m experiments.classical_listen --replication "$repeat/motif-comparison.json"
```
