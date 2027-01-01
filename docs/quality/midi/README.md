# What survives MIDI encoding?

[Try a threshold](explore.html) · [See six files](cases.html) · [Hear the A/B](delay-linear.mp3) · [Inspect flagged songs](review.csv) · [All distributions](distributions.csv) · [Note and target exposure](exposure.csv) · [Reproduce the analysis](methods.md)

**Keep the current four-step grid for the next baseline. Count instrument changes between played notes. Investigate files that lose a large fraction of their music during import or quantization.** The most extreme program-message counts mostly reflect repeated setup instructions. In 41 of 42 matched pairs with rapidly changing, fragmented parts, the [model found instrument choices harder to predict](#which-predictions-got-harder).

One finding changes the interpretation of the earlier listening study. Its renderer showed almost no level response to velocity in a controlled check across all 150 files. [Compare the two playback paths](cases.html#delay).

The scan covered 449,852 archive entries. The training replay covered every one of the 77,119 songs in Lakh Clean train plus the wide supplement. None of the files, splits, encoders or checkpoints were changed.

## Where a global cutoff would go wrong

The raw event reader measured 446,618 archive files, including 77,100 training files. It could not read 3,234 entries, including 19 in training. The table counts files, so multiple versions of one piece can contribute. The two columns overlap. Values are the median, 99th percentile rounded to a whole event, and maximum.

| Per file | All readable files | Readable training files |
|---|---:|---:|
| Positive note-ons | 388 / 12,112 / 289,536 | 3,779 / 12,916 / 41,399 |
| Program messages | 2 / 44 / 114,281 | 10 / 81 / 3,116 |
| Played instrument switches | 0 / 12 / 2,963 | 0 / 22 / 1,602 |
| Distinct positive velocities | 1 / 115 / 127 | 54 / 120 / 127 |
| Tempo events | 1 / 161 / 77,245 | 1 / 149 / 11,835 |
| Pitch wheel messages | 0 / 2,858 / 99,528 | 0 / 4,770 / 55,649 |

The typical training file has nearly ten times as many attacks as the typical archive file. PDMX accounts for 57% of readable archive files and 13% of training files. The [distribution table](distributions.csv) separates both populations by source.

Rejecting files above the archive's 99th percentile of 44 program messages would drop **1,766 training songs**. That is 2.91% of readable Lakh Full training files, 1.24% of Clean and 0.59% of PDMX. Rejected songs would have a median 4,418 performed notes versus 3,640 for the rest. A global threshold skews the training mix before we know which arrangements have a problem.

## What the transformer sees

| Stage | Notes remaining | What happened |
|---|---:|---|
| Symusic import | 324,412,449 | Parsed notes in the training pool |
| MIDI pitch limits and REMI | 323,959,280 | 453,169 fell outside the two pitch ranges |
| Unique keys at original ticks | 317,525,526 | 6,433,754 already shared a tick, program and pitch |
| Unique keys on the training grid | 313,015,936 | Another 4,509,590 distinct attacks merged after timing quantization |

The original-tick row is a diagnostic count. The actual encoder merges notes after quantization. Of the 10,943,344 events removed at that step, **3,718,613 differed from the retained note in velocity or duration**. That is a subset of the losses above.

The model predicts 155,214,260 explicit notes. References carry the remaining 157,801,676 performed notes. Headers, bars, track rows and endings bring the total to **198,103,843 prediction targets**. A file with many raw messages can consume little context. The training objective divides summed prediction loss by performed notes in a batch, so note counts and target counts both matter.

| Training property | Median | 95th percentile | 99th percentile | Maximum |
|---|---:|---:|---:|---:|
| Raw program messages | 10 | 30 | 81 | 3,116 |
| Played instrument switches | 0 | 6 | 22 | 1,602 |
| Distinct ordinary pitched programs | 6 | 13 | 16 | 61 |
| Bars before omitting silent windows | 92 | 175 | 228 | 16,559 |
| Performed notes | 3,660 | 9,012 | 12,276 | 38,348 |
| Targets per song | 2,201 | 6,040 | 7,734 | 36,564 |
| Targets per performed note | 0.686 | 1.187 | 1.331 | 2.380 |
| Extra mergers from the grid | 0.046% | 5.84% | 17.41% | 74.09% |
| Velocity or duration conflicts | 0.12% | 4.76% | 12.16% | 61.41% |

The loss is concentrated. The 772 songs with the most out-of-range notes account for **79.85%** of pitch exclusions and 1.15% of targets. The 772 with the most timing mergers account for **30.50%** of those mergers and 1.77% of targets. The two sets differ.

## Why a program-message ceiling fails

MIDI program changes set channel state. REMI supplies a program with each note. Score declares the programs once per window and groups notes by program in each bar. It has no row for a standalone program change. Bank selects, controller automation, sustain, bends and tempo curves also have no dedicated fields in this configuration.

A played switch means two successive non-drum attacks in one source track and channel used different programs. The counter ignores setup before the first note, unplayed changes, repeated settings, drum kits and simultaneous parts on different tracks. This follows the importer's track-local behavior. It is an estimate of actual changes in the source. It does not imply the synthesizer used a different audible sound.

| Raw messages | Songs | Zero played switches | Median switches | Median pitched programs | 17+ pitched programs |
|---|---:|---:|---:|---:|---:|
| 0 | 205 | 205 | 0 | 1 | 0 |
| 1–15 | 62,792 | 57,604 | 0 | 6 | 0 |
| 16–31 | 10,580 | 6,494 | 0 | 9 | 288 |
| 32–63 | 2,444 | 1,315 | 0 | 9 | 223 |
| 64–99 | 486 | 173 | 7.5 | 9 | 65 |
| 100–255 | 348 | 107 | 7 | 8 | 49 |
| 256–999 | 230 | 127 | 0 | 7 | 13 |
| 1,000+ | 15 | 12 | 0 | 6 | 1 |

[Counts by source and program-message band](programs.csv) use the files the raw reader could measure. It covered 77,100 training files. The other 19 remain in the Score statistics and the import review queue. Of 593 files sending 100+ messages, 246 make no played switch and only 63 retain 17+ pitched programs. Across all readable training files, 106 have 100+ played switches. They account for 0.163% of prediction targets.

For a narrower check I required at least 64 played switches, at least 20 per 1,000 melodic attacks, at least 32 switches across instrument families and either five small parts or 17 pitched programs. **43 songs** meet this rule, accounting for 0.062% of prediction targets. A 100-message cutoff catches 36 of those 43, misses seven and flags 557 others. These are counts of a diagnostic pattern. Its presence does not establish that the music is bad.

Three examples show what the counts miss. The identifiers are prefixes of the training digests.

- **Repeated setup** · `a43547b3` sends 3,116 messages, 3,109 of which repeat the previous setting. There are zero played switches, six pitched programs and 2,806 targets. Keep it on program-count grounds.
- **Rapid alternation** · `409079b8` makes 1,602 played switches, but only eight cross a group of eight General MIDI programs. It retains 16 pitched programs and uses 4,649 targets for 10,910 notes. Investigate the sound if needed. The count alone gives little evidence of a broken score.
- **Fragmented orchestration** · `9ecd864a` makes 1,559 played switches. Of those, 1,246 cross program families. The encoded song has 45 pitched programs, 37 with fewer than 16 notes. It needs 2,476 targets for 2,013 notes. This is a more useful arrangement to review.

The raw archive maximum was 114,281 program messages in Lakh Full member `7ac1d0d9503f39388a42331669bcb56d`. It repeated one setting 114,280 times, made no played switches and was already excluded by the note-count screen.

## The first-note rule favors shorter, quieter notes

When several notes land on the same onset, program and pitch, the encoder keeps the first one in the prepared stream. The order matters. In a controlled two-track MIDI, reversing track order still put the shorter note first. At equal duration, the quieter note came first. The same pattern appears in the [full collision counts](conflicts.csv).

| When the two events differed on this field | Discarded event higher or longer | Discarded event lower or shorter |
|---|---:|---:|
| Velocity | 2,273,433 | 678,818 |
| Duration | 1,612,330 | 2,358 |

The discarded note was longer in **99.85%** of duration disagreements. Among all performed notes, 2,125,160 keys had a louder alternative and 1,531,268 had a longer alternative. These sets overlap. There were 403,140 keys with an observed alternative at least four times as long. A longer note could be a deliberately sustained voice, a duplicated backing part or a stale release.

The [delay example](cases.html) makes this audible risk concrete. Four attacks at the same tick shared program 62 and pitch 64. After velocity quantization the current rule kept velocity 15. A different choice among the same attacks kept 95. Both values are legitimate inputs. Choosing between them changes which part comes through.

I [tested five selection rules](choices.csv) on the same 2,048-song sample, changing only ordinary pitched notes. A new overlap means that a note which previously ended by the next onset on the same pitch and program would now extend past it. All variants choose an existing velocity and duration together.

| Rule | Notes changed | New overlaps | Prediction targets |
|---|---:|---:|---:|
| Keep first | 0 | 0 | 5,260,442 |
| Loudest with the same duration | 36,182 | 0 | 5,258,377 |
| Loudest, then longest | 64,816 | 12,164 | 5,258,356 |
| Longest, then loudest | 74,853 | 17,174 | 5,258,621 |
| Loudest within the overlap limit, then longest | 52,037 | 0 | 5,256,648 |

For the bounded rule, the maximum permitted length is the larger of the original retained duration and the time until the next attack. A note that already overlaps can retain its original length. Drums and effects are untouched. Among all 178 songs with at least 20% conflicting deletions, the rule changes 160,860 pitched notes, adds no new overlaps, and changes target count from 446,857 to 446,297.

I replayed that bounded choice across **all 77,119 songs**. It changed 1,913,238 of 216,361,364 ordinary pitched notes (0.88%) across 39,090 songs. Of the changed notes, 1,514,057 became louder, 617,312 became longer and 308 became shorter. Some changed both attributes. The rule kept all 313,015,936 performed attacks and introduced zero new adjacent same-pitch overlaps. Prediction targets fell by 39,177 to 198,064,666 (−0.020%). Two songs gained a window and one song lost one. Effects on individual songs can be larger than the net change.

The no-new-overlap property is enforced by construction. The empirical questions are how many notes change, what happens to the target budget and which result sounds better. A paired listening test is still needed before adopting this policy.

## The listening setup masks a velocity problem

[Hear both renderings with the note plot](cases.html#delay) · [Study renderer](delay-comparison.mp3) · [Linear velocity check](delay-linear.mp3)

Both clips play the same four-second passage twice, with the current rule first and the bounded choice at **0:05**. Each version has 45 attacks. Only 34 velocity or duration pairs change. The two versions within each clip share a gain setting. Start quietly.

I heard nearly the same bright, brassy chord over the piano in both halves of the study render. In the linear-gain check the second half sustains much more loudly and masks more of the piano. That is a reason to compare the musical results by ear before preferring louder notes.

I checked the playback path because I expected to hear the velocity-15 versus velocity-95 difference in the original render. The project still encodes velocity. The renderer used for the earlier listening panel showed almost no systematic **level** response in these tests.

- On [six isolated sounds](velocity_sweep.csv), the measured attack level was unchanged across all eight velocity bins.
- I ran [two four-second windows per study file](playback.csv) across all 150 files. Of 298 measurable windows, 295 changed by less than 0.1 dB when all attacks changed from velocity 15 to 127. Two windows fell below the measurement threshold. The three larger differences reversed sign when playback order reversed. Averaging the two orders, the largest absolute difference was 0.0068 dB.
- [Four fresh renders](playback_check.csv) had first-ten-second waveform correlations of 0.9965 to 1.0000 against the saved MP3s. One full MP3 matched byte for byte. The other three differed. This evidence concerns the tested playback setup, and it does not rule out timbral differences at different velocities.

The second player reuses isolated samples at fixed velocity and explicitly scales their amplitude by velocity divided by 127. Its second passage measures about **6.27 dB louder** than its first. This controlled comparison illustrates sensitivity to the gain law. It cannot establish the expressive intent of the original arranger.

**Keep the 150 judgments as a record of what was heard through that renderer.** Recheck balance and texture judgments using a verified velocity-responsive player before using them to exclude MIDI. No prior label or GBT score was changed.

## When a finer grid helps

The [onset-only experiment](grid.csv) matched actual merger counts on all 74,022 songs with supported quarter-note meters. It excluded 3,097 songs with other meter requirements. The table counts only additional mergers between distinct original ticks.

| Steps per quarter | Merged attacks | Net recovered vs 4 | New pairs merged vs 4 | Songs with more mergers |
|---|---:|---:|---:|---:|
| 4 | 4,368,620 | — | — | — |
| 8 | 2,403,365 | 1,965,255 | 241,563 | 492 |
| 12 | 1,758,719 | 2,609,901 | 0 | 0 |
| 16 | 1,376,448 | 2,992,172 | 27,260 | 71 |

With nearest rounding, the decision boundaries at four steps line up with boundaries at twelve. Doubling to eight moves those boundaries. A pair formerly on opposite sides can now fall together. Even a high-resolution grid cannot separate the 6.43 million events that already had identical onset keys in the full pool.

Of those 4,368,620 extra mergers, 1,476,762 involve distinct ticks separated by at most 1/32 of a quarter note. Another 1,184,054 are at least 1/8 of a quarter apart. Percussion accounts for 1,147,739. A single rule for all these collisions would mix near-unison layers with genuinely separate attacks.

I also [retokenized and encoded](replay.csv) a deterministic sample of 2,048 songs and every song losing at least 20% of its in-range attacks to timing. The 548-song group overlaps the sample by 14 songs. This second experiment changes onset and duration resolution together, recomputes part references and uses the actual 8,192-row window limit.

| Group | Steps | Performed notes vs 4 | Prediction targets vs 4 | Notes copied | Songs needing multiple windows |
|---|---:|---:|---:|---:|---:|
| Sample | 4 | baseline | baseline | 50.61% | 11 |
| Sample | 8 | +0.70% | +2.87% | 49.16% | 15 |
| Sample | 12 | +0.96% | +4.71% | 48.14% | 16 |
| Severe timing loss | 4 | baseline | baseline | 45.18% | 8 |
| Severe timing loss | 8 | +13.87% | +12.46% | 44.56% | 18 |
| Severe timing loss | 12 | +21.31% | +20.94% | 43.31% | 25 |

The sample's paired 95% bootstrap intervals at 12 steps are +0.79% to +1.15% for notes and +4.25% to +5.18% for targets. Finer timing breaks some exact references. The extra rows also change what fits in a window. A 12-step vocabulary would need wider position and duration heads. This was an offline representation experiment. No model was trained at the new resolution.

There are distinct musical causes behind similar merger counts.

- In `185a633c`, two program-25 guitar tracks each have 1,829 notes. They begin with the same pitches and similar velocities, offset by a few dozen ticks. Of 3,867 timing mergers across the song, only two adjacent boundaries occur within a single imported track. Keeping every offset could teach doubled attacks.
- In `a631b5c6`, program 118 and the drum track both repeat pitch 72 every 16 ticks at 384 ticks per quarter near the opening. The grid merges 6,217 attacks. A roll or rendered effect needs a different treatment from doubled guitar parts.
- In `71c4b667`, three tracks named Lead Delay 1–3 use program 62 and begin 360 ticks apart at velocities 50, 30 and 10. The file has 1,432 attribute conflicts and **zero** extra timing mergers. Increasing resolution cannot fix its overlapping delay voices.

## Other distribution shifts

| Source | Training songs | Outside pitch limits | Already duplicated | Added by timing | Attribute conflicts | Notes copied |
|---|---:|---:|---:|---:|---:|---:|
| Lakh Clean | 14,827 | 0.088% | 1.722% | 1.514% | 1.280% | 50.14% |
| PDMX | 9,969 | 0.356% | 5.042% | 1.046% | 1.164% | 46.31% |
| Lakh Full supplement | 52,323 | 0.140% | 1.829% | 1.378% | 1.101% | 50.83% |

These are note-weighted rates. Pitch exclusions use parsed notes, the three collision columns use in-range notes, and copies use performed notes. PDMX has roughly three times the same-tick duplicate share of Lakh Clean, with a similar conflict rate. A global duplication cutoff would disproportionately remove notation exports.

- **Duration** · The shortest bin holds 54.57% of performed notes, including 85.91% of drums and 40.59% of ordinary pitched notes. Its share among explicit note targets is 50.84%. Screen percussion and melodic parts separately.
- **Percussion** · Drums are 30.82% of performed notes but only 24.19% of explicit notes. A repeating beat often fits in a reference. There are 6,340 songs with at least half drums.
- **Velocity** · The median raw file in training has 54 positive velocities. The median encoded song uses seven of eight bins. A single bin appears in 7,830 songs and 4.23% of targets. Written scores can have uniform dynamics.
- **Timing and expression** · There are 379 training files with unsupported meter events, all in Clean. The supplemental screen already checks meter. At least half the non-drum attacks occur under a non-centered pitch wheel in 304 songs and under active sustain in 1,848. Dropping these controls can change the interpretation.
- **Length** · 462 songs need more than one nonempty window. In `c3a7dab4`, the last note ends at tick 126,656. A time-signature event at tick 25,433,088 stretches the encoding to 16,559 bars. Training skips 64 entirely silent windows and retains 2,983 targets. Across the pool the trainer skips 22,795 bars in 91 silent windows from eight files. The remaining 86,907 bar markers without attacks consume 0.044% of targets. Inspect trailing metadata before rejecting a long score.

[Full token histograms](token_counts.csv) include pitch, drum key, program, position, duration, velocity and meter. The meter histogram counts bars, including pre-skip silent bars.

## What the frozen model found hard

I scored 741 distinct Lakh Full supplement songs with the existing **29.1 million parameter Score model** at step 11,000. The model was trained on Clean. I matched each case to a song from the same supplement with similar note count, bar count and drum share. There are 378 pairs across eight comparisons. Some songs occur in more than one group.

Case and control columns show mean bits per performed note. A positive difference means the model needed more bits to predict the case. Each pair gets one vote. The last column changes the denominator to the number of prediction targets, which helps separate a long representation from a difficult prediction.

| Property | Pairs | Case | Control | Difference per note [95% interval] | Difference per target |
|---|---:|---:|---:|---:|---:|
| ≥100 messages, no played switches | 64 | 1.88 | 2.22 | -0.35 [-0.77, +0.06] | -0.01 |
| Rapid switches across families with many or small parts | 42 | 3.21 | 2.67 | +0.54 [-0.06, +1.12] | +0.48 |
| ≥20% timing mergers | 64 | 2.28 | 2.22 | +0.06 [-0.36, +0.47] | -0.04 |
| ≥20% attribute conflicts | 64 | 2.42 | 2.39 | +0.03 [-0.53, +0.57] | +0.03 |
| ≥10% pitch exclusions | 64 | 2.38 | 2.89 | -0.51 [-1.01, -0.01] | -0.27 |
| ≥25% attacks under zero volume or expression | 25 | 2.52 | 3.14 | -0.62 [-1.60, +0.38] | -0.13 |
| ≥10% attacks missing a release | 38 | 2.42 | 2.69 | -0.27 [-1.22, +0.67] | +0.09 |
| ≥32 bars without an attack | 17 | 2.46 | 2.43 | +0.04 [-0.71, +0.77] | -0.06 |

- **Repeated messages** showed no clear increase. With zero played switches on both sides, the difference was −0.01 bits per target, with an exploratory 95% interval of −0.33 to +0.30.
- **Rapid switching and fragmented parts** cost more per target in 30 of 42 pairs. The mean gap was +0.48 bits per target (95% interval +0.03 to +0.89). The gap of +0.54 bits per performed note splits almost equally between more targets per note (+0.27) and higher cost per target (+0.27). The per-note interval includes zero.
- **Lost material can look easy.** The files with major pitch exclusions averaged 0.51 fewer bits per performed note. Lower target density accounts for 0.37 of that gap. The model scores what survived import. It cannot penalize an absent drum line. Timing mergers and attribute conflicts also had near-zero mean gaps and wide intervals.

[Matched model losses](matched_loss.csv) · [Study design and uncertainty](methods.md#frozen-model-experiment)

These paired bootstrap intervals are exploratory and unadjusted for the eight comparisons. Musical style, instrumentation and source practices can differ even within a pair. This measures how surprising the retained music is to one checkpoint. A controlled pretraining comparison would be needed to measure the effect of removing or repairing files.

### Which predictions got harder?

The same model output field predicts the program on a part row and the timing on a note row. I separated them in [a second pass over all 84 songs in the rapid-switch comparison](program_loss.csv). **Choosing the instrument for a part within a bar** was the largest contributor. That choice was harder in 41 of 42 pairs, averaging 2.19 versus 0.49 bits each time it occurred. The paired difference was +1.70 bits per choice, with an exploratory 95% interval of +1.43 to +1.95.

| What the model predicts | Case bits per occurrence | Control bits per occurrence | Contribution to the gap in bits per target |
|---|---:|---:|---:|
| Instrument for a part within a bar | 2.19 | 0.49 | +0.311 |
| Position of a note in the bar | 0.86 | 0.54 | +0.227 |
| Type of the next row | 0.22 | 0.11 | +0.116 |
| Instrument in the opening list | 3.83 | 4.80 | +0.029 |
| Pitch | 1.66 | 1.55 | +0.025 |
| Velocity | 0.47 | 0.60 | −0.111 |
| Duration | 0.62 | 0.76 | −0.147 |

The table highlights seven of ten predictions. The remaining three cover length, meter and references. All ten contributions sum to +0.476 bits per target before rounding. Instrument declarations were individually easier but occurred more often, accounting for 1.19% of case rows versus 0.37% of control rows. The larger cost came from instrument decisions inside the song. That makes the per-bar sequence of active programs a useful place to inspect an arrangement. It gives little reason to cap the total number of program messages in a file.

## What I would review first

The [queue](review.csv) prioritizes failure modes and sorts by target count within each tier. Its thresholds are diagnostic choices. They are unvalidated as labels of bad music.

1. **377 import checks** cover 0.37% of targets. Verify 19 files with unreadable raw events, 40 with at least 10% unmatched attacks, 281 losing at least 10% of parsed notes to pitch limits and 38 with at least 25% of attacks under zero channel volume or expression. The groups overlap. Of the 281 high pitch-loss files, 189 have only drum keys outside the pitch range. A zero-volume attack can swell later. In `f3f1989d`, 1,226 notes from program 118 are all at pitch zero. Check the original mapping before widening the entire pitch vocabulary.
2. **1,136 additional encoding checks** cover 1.83% of targets. They include extreme timing loss, conflicting duplicates, unsupported meters, long gaps, missing pitched content and rapid cross-family switches with many small parts. Inspect the offending track or passage first.
3. **Keep the remaining material in the baseline.** The combined queue has 1,513 songs, 6,381,440 performed notes and 4,355,709 prediction targets. Seven overlap the earlier [listening study](../README.md). Three were labeled bad, two borderline and two keep. None of the 593 high-message songs was in that panel. These figures cannot validate an automatic quality filter.

First compare the original and bounded choices by ear on a fresh mix of layered instruments, rolls and echo parts. For a training comparison, hold the validation split, model, number of updates and sampling schedule fixed. Change only the duplicate policy. Test independently verified import repairs in a separate run. Measure held-out loss and blind listening separately. A high loss or an uncommon instrumentation pattern alone is insufficient grounds for removal.
