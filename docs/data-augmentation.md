# Teaching the same song more than one way

The model can recognize a returning phrase without being able to write a good return of its own. We can change the arrangement of real performances, keep the musical material intact, and test whether the examples transfer to *unedited* music.

[Switch between all seven takes](../data/research/listen/augmentation.html) · [Download MP3, MIDI and player](../data/research/listen/augmentation.zip) · [Compare four bars](../data/research/listen/example-pair.mp3) · [Original 12 bars](../data/research/listen/example-original.mp3) · [All four arrangement and performance edits](../data/research/listen/example-mix.mp3)

I wrote this little example for the data pipeline. No model or corpus song contributed to the demo. In the first four bars the steel-string guitar plays a hook. The tenor sax answers in the middle four. On the last four, the guitar would normally return. In the synthetic version the sax takes over the guitar line. Its first twelve attacks are recognizable and its ending differs from the opening. The keyboard's four-bar rest makes the middle section much easier to distinguish.

## Which edits helped?

[Compare the 16 models, loss curves and changes by field](augmentation-results.html) · [Download the recorded loss data](../data/research/augmentation/curves.csv)

**Varying dynamics won both starts.** The 4.90M pilots each saw 9,600 training windows. We evaluated each final checkpoint on 1,231,897 sounding notes from 256 real songs. Negative changes mean lower cost. The intervals are paired across songs and imperfectly capture the uncertainty of a recipe tested with two starts.

| Edit | Bits per note | Change, seed 37 | Change, seed 83 | Average change [95% interval] |
|---|---:|---:|---:|---:|
| Original | 3.83837 | — | — | — |
| Dynamics | 3.82537 | −0.01563 | −0.01037 | **−0.01300 [−0.01539, −0.01078]** |
| Backing rests | 3.83219 | −0.00919 | −0.00317 | −0.00618 [−0.00712, −0.00527] |
| Note lengths | 3.83632 | −0.00202 | −0.00207 | −0.00205 [−0.00381, −0.00016] |
| Instrument handoffs | 3.83822 | −0.00264 | +0.00234 | −0.00015 [−0.00073, +0.00043] |
| All four edits | 3.84722 | +0.00970 | +0.00801 | +0.00886 [+0.00625, +0.01135] |
| All four and key changes | 3.85413 | +0.00337 | +0.02815 | +0.01576 [+0.00997, +0.02162] |
| Key changes | 3.85777 | +0.00773 | +0.03107 | +0.01940 [+0.01423, +0.02487] |

Dynamics reduced prediction cost on 205 songs. Of the 0.01300 bits saved per note, 0.00404 came from velocity. Even pitch predictions saved 0.00299 [0.00228, 0.00375]. The choice of distant pitched references saved 0.00050. Changing the key on every visit can increase the variety a small model must cover quickly. This comparison does not establish whether key changes would work with more training.

### Did the pilot win survive a full run?

**No.** At 29M, the dynamics model reached **1.69949** bits per note on all validation music against 1.69702 for the unedited control. Both checkpoints came from step 11,000. Across all 88,000 training visits it saw 43,675 edited windows. These changed 74,762,612 note velocities and reduced the number of prediction targets by 262,824. Clipping a loud or soft part at the limits of the vocabulary can make its performance identical to one already played.

On the [stricter 816-song screen](#could-the-edits-leak-a-validation-song) dynamics helped 389 songs. A bootstrap interval measures variation across songs from this pair of training runs. Each run has one starting seed.

| Cost per sounding note | Original | Dynamics | Paired change, 95% interval |
|---|---:|---:|---:|
| Overall | 1.69712 | 1.69944 | +0.00232 [0.00032, 0.00442] |
| Pitched notes, pitch field | 0.41095 | 0.41454 | +0.00358 [0.00267, 0.00457] |
| Distant pitched references | 0.05117 | 0.05079 | −0.00038 [−0.00060, −0.00016] |

Most of the difference lies in playing the pitches. We obtained a small improvement in naming a distant source but paid more on the notes themselves. Keep the unedited corpus as the baseline. [Loss curve](../data/research/augmented/loss.html) · [Per-song comparison summary](../data/research/augmented/wider-screen.json)

### Is the player less sensitive to volume?

Yes. The same edit moved the model's pitch forecast **16% less** after dynamics pretraining. This did not make its predictions more accurate.

Reserve 128 validation pieces outside both the short experiment and the stricter overlap screen. Take up to 2,048 score rows from each opening. Choose half the declared pitched instruments at random, rounding up. Shift them by a single velocity step in either direction and keep the original spelling, including every reference. Verify both histories against the sampling grammar. Exclude openings without an actual change. Of 138,664 written pitched notes, 75,829 belong to chosen instruments and 70,304 actually change velocity.

Measure the total variation distance between the original and altered pitch distributions before each note's own velocity can be seen. Average within songs, then across songs. Zero means the two forecasts agree completely.

| Forecast change | Score | Dynamics | Paired difference |
|---|---:|---:|---:|
| All written pitched notes | 2.79% | 2.35% | −0.44 points [−0.49, −0.39] |
| Chosen players | 4.20% | 3.51% | −0.70 points [−0.77, −0.62] |
| Other players, 125 songs | 1.31% | 1.14% | −0.17 points [−0.20, −0.14] |

Even when scoring the edited openings, the dynamics model used 1.23032 bits per written pitch against 1.22305 for Score [difference +0.00210 to +0.01264]. Both models paid little extra to handle the edit. The change in that penalty between models was −0.00034 bits [−0.00198, +0.00130]. These are fixed-history forecasts. The result is consistent with the training change reducing reliance on loudness, but the original player was already relatively insensitive.

[Recorded forecasts by song](../data/research/volume-study.json) · Reproduce with `python -m experiments.velocity_probe --out data/research/volume-study.json`.

### Did the dynamics run sound different?

All four unprompted listening seeds reached their ends. This small panel includes the following two very different results.

* [Lanterns](../data/research/listen/lanterns.html) · [Full MP3](../data/research/listen/lanterns.mp3) · [Ending](../data/research/listen/lanterns-outro.mp3). In seed 123 the beat gives way to a low clarinet and strings. Their swell makes the final plucked notes feel like a resolution. The overdriven guitar about 1:24 in the full piece barges into a much gentler texture.
* [A guitar gets stuck](../data/research/listen/guitar-saturation.mp3). In seed 7, bars 61–70 contain 79 electric guitar attacks with 409 individual notes. The guitar repeats the same five pitches 56 times. Only bar 69 retrieves an earlier part. The other nine are written out. [Earlier and later passages from seeds 7 and 19](../data/research/listen/dynamics-early-late.mp3) also show how dense the ending gets in seed 19.

For comparison, [two model endings to the same guitar and sax opening](../data/research/listen/augmented-19-endings.mp3) use the identical seed 19. Here I supplied the music up to bar 16. One input uses repeat instructions and the other spells them out. Each excerpt starts two bars before the model takes over. The first breaks off with percussion and a low figure. The second keeps the higher answer and holds its final chord. The two continuations share only three of 111 distinct pitched attacks when matching instrument, time and pitch.

The larger [development comparison](../data/research/augmented/checks/panels/comparison.json) uses the same 32 random seeds for every row, separate from the four listening seeds. A return must sustain a pitched idea across several bars after intervening material. The chord column counts pieces where one pitched program plays 13 or more pitches simultaneously. All columns count pieces out of 32, including unfinished ones.

| Sampling | Training | Finished | Return by bar 32 | Return by bar 64 | 13+ pitches | Repeated 12-attack motif by bar 64 |
|---|---|---:|---:|---:|---:|---:|
| Plain | Original | 26 | 0 | 1 | 2 | 10 |
| Plain | Dynamics | 28 | 2 | 3 | 2 | 11 |
| Encourage distant returns | Original | 29 | 9 | 16 | 2 | 28 |
| Encourage distant returns | Dynamics | 32 | 10 | 14 | 4 | 26 |

With the return adjustment, the change in sustained returns by bar 64 was −6.25 percentage points, with a paired 95% interval from −25 to +12.5. The change in completion was +9.38 points [0, +21.88]. One dynamics sample reached **26 simultaneous pitches**. All chords of 13 or more together accounted for 1.20% of pitched notes, up from 0.083% in the control.

How often does a played line come back with the same timing and pitches but different loudness or note lengths? Counting the pitched attacks in those parts, the share rose from 3.00% to 4.80% with plain sampling and from 1.99% to 2.20% with the adjustment. The validation share is about 10.8%. No dynamics piece brought back a 12-attack motif in a different instrument or key under this measure. Keep the unedited control. Changing volume alone did little to encourage the musical transformations we wanted.

## What changes during pretraining

| Switch | What happens | What stays fixed |
|---|---|---|
| [`--transpose 5`](../data/research/listen/example-key.mp3) | Move the whole pitched performance up or down by up to five semitones, drawn again on every visit. The demo uses +3. | Drums, relative intervals, timing and instrument assignments. The allowable shift keeps every pitch in the score vocabulary. |
| [`--augment answers`](../data/research/listen/example-answer.mp3) | Find a returning line and hand its later phrase to another instrument from a different General MIDI family. Prefer a player already in the arrangement and resting for the whole phrase. | Every pitch, onset, duration and velocity. Any variation in the phrase ending comes from the musician. |
| [`--augment thin`](../data/research/listen/example-thin.mp3) | Give a chordal backing instrument a four-bar rest between two passages where it plays. | At least two other pitched instruments remain in each affected bar. No drum, bass-family part or note held across a boundary is cut. |
| [`--augment dynamics`](../data/research/listen/example-dynamics.mp3) | Change the velocity of selected instruments by one bin up or down, consistently within a performance. Levels saturate at the ends. | Attacks, pitches, durations, drums and the relative order of accents within each part, allowing ties. |
| [`--augment articulation`](../data/research/listen/example-articulation.mp3) | Shorten or lengthen selected instruments' notes by about a quarter on the existing grid. | Every onset. An extension never crosses a bar line or the player's next attack. Existing overlaps can remain. |

The score format stores quantized durations and eight velocity levels. It discards tempo. Changing a MIDI file's playback speed would not create a new training example in this representation.

The last four controls can be used together. Each gets an independent random stream. The order is handoff, rest, dynamics, articulation. A rest cannot remove either instrument involved in a handoff. On eligible training windows we alternate between the original and the edited variant, offsetting the first choice by window index and seed. The key shift, if enabled, applies independently on both visits. The loader keeps the original song windows, shuffle, batch order and learning-rate schedule. Realized note counts can differ when a player rests. The edited window is skipped if its re-encoding would exceed the original context.

The loader recomputes the roster, nearest exact references, their source pointers and expanded note counts from the edited music. For example, a newly played sax phrase cannot use a link to a guitar performance. This matters because the model can reproduce an entire earlier bar for one instrument with one event. An edit that leaves those pointers stale would silently teach incorrect music.

### An input edit that keeps every answer fixed

The `--expand-history` experiment uses two notations for the **same performance**. During alternate training visits it replaces pitched repeat signs with the notes in selected spans of eight bars. The model still learns to predict the original sign at the header. Each inserted row supplies context for subsequent decisions and has zero target weight. The validation and generation formats stay the same. [What prompted this experiment](pretraining-research.md#does-the-sound-of-the-past-or-the-way-it-was-encoded-prompt-a-return) · [Hear the two versions lead to different endings](../data/research/listen/score-7-endings.mp3)

The full training audit found usable expansions for **13,904 of 15,359 windows**. In the remaining windows, 1,080 had no suitable change and 375 would have exceeded 8,192 rows. Keep the originals in those cases. Across the accepted windows, writing out 955,899 signs added 7,633,962 context notes. Replaying all 69,675,915 sounding notes reconstructed the same performances. Removing unscored positions left the same 41,790,515 prediction targets. The ordered digest of the training variants is `29ba4c07aae7a530ce472cc67a66879c45ad9efa9a6417f68b7fcbc83f1ac46e`.

### Where the examples come from

The handoff detector looks for twelve contiguous attacks with the same timing and pitches on a single instrument in 4/4. The line must cross a bar, contain at least four pitch classes, have no simultaneous notes in the match and have no gap greater than two beats. The last occurrence must have started 8–128 bars earlier. We require a gap after that statement, a monophonic destination passage, usable pitch register and clean boundaries. We prefer a new ending. These rules select some accompaniments as well as melodies. A soloist's register is a heuristic, not a proof of playability.

From **14,827 training songs** we obtained **15,359 nonempty windows**. At seed 37, 6,515 windows had an eligible handoff, 5,288 had a different recorded ending and 2,057 could use a player already present. The 6,515 alternatives reassign 183,729 notes. This is a small fraction of 75,632,715 attacks. We should expect the strongest effect on who plays the answer. There is no guarantee this teaches *when* to start one.

The round-trip audit expanded all 6,515 variants from their five predicted columns and checked every event against the intended edit. Re-encoding reproduced every column. The original source archive stays unchanged. No validation or test variant enters training.

The combined audit found a usable alternative in **15,320 of 15,359 windows**. We expanded and re-encoded all 15,320. Across one copy of each variant the changes overlap.

| Edit | Windows changed | Affected attacks |
|---|---:|---:|
| Handoff | 6,532 | 184,132 |
| Four-bar rest | 10,128 | 579,278 |
| Dynamics | 15,245 | 25,707,474 |
| Articulation | 15,215 | 9,660,271 |

Seventeen additional handoffs fit under the context limit in the combined transformation. The combined alternatives require 375,292 fewer events in total, a reduction of 0.80% relative to the original target count. These totals describe the available variants. Actual training exposures are logged separately for the selected schedule.

[Theme Transformer](https://arxiv.org/abs/2111.04093) learns to retrieve themes and condition on them. [MeloForm](https://arxiv.org/abs/2208.14345) uses rules to establish form and a model to refine melody. [Yin-Yang](https://arxiv.org/abs/2501.17759) learns phrase refinement through corruption. Here we retain a single unconditional model and use the rules to construct additional pretraining examples. All results below are specific to this experiment.

### Matched screen

Freeze all eight conditions at two initialization seeds, 37 and 83, before allocating a GPU. The draw seed 126735 selects 1,536 training songs without replacement and 256 validation songs outside the eight-bar training overlap set. The uploaded subset contains only those two splits. Conditions include the control, each of the five changes by itself, the four non-key edits together, and all five together. No model is initialized from another run.

Use a 4-layer, width-256 Score transformer with 8,192 events, 1,200 updates, eight windows per update and a peak learning rate of 0.0003. Rank by **full-precision final validation bits per sounding note** averaged over the two starts. Estimate paired intervals by resampling songs after averaging each song's bit counts across seeds. Show seed differences separately. These intervals describe song variation. Two starts cannot capture all training variation. Secondary measures include playing cost, arranging cost and distant pitched retrieval. Treat the screen as exploratory.

For full pretraining, favor settings improving both starts. Check the best candidate at the original training scale. Even if the handoff does not win on total cost, we can still test its specific prediction on generated music. Look for an increase in twelve-attack lines that return on a different instrument or at a different pitch in the first 64 bars. Compare against same-instrument returns, completion, training overlap, sustained returns, excessive loops and destructive note clusters. Listen on matching seeds. A gain in theme counts alone cannot settle musical quality.

The full comparison uses 29M parameters, 11,000 updates and seed 37. Select the lowest average validation cost among edits that improve both pilot starts. If none do, take the best average among all edited recipes as an exploratory check for a change with scale. Do not select on the separate pitch probe. Compare with plain Score, both at temperature 0.95 and with the established +1.5 distant reference adjustment and 1.5 prior-use cost. The four generation settings were saved before the pilot screen finished in `augmented/check-study.json` (SHA-256 `809c1d7d3dd40c44567fb90e2f750cc7b6d9a65616e3986aaf1cd8f61fb18a1e`).

### Could the edits leak a validation song?

Before starting the pilot runs, we searched all 25,297 eligible eight-bar validation windows against the 1,536 selected training songs. We allowed **any constant key shift** and ignored the instrument names, note lengths and velocities. This still requires the meter and every pitched attack, including all doubled notes, to agree. Each eligible excerpt has at least 32 pitched notes over at least six active bars. A handoff preserves this fingerprint. A rest can change it, so we scanned the possible backing rests for both seeds, alone and with the handoff.

There were **zero matches**. This check can miss shorter quotations, variations, rhythmic offsets or arrangements with other notes playing. The initial screening and the separate motif test both remain validation analyses.

The same scan over all 14,827 training songs, including the possible rests at training seed 37, flagged 1,451 of 85,546 eligible eight-bar windows in 28 validation songs. We found a match to a recording for every flagged window. No window required a synthetic edit. Of the closest matches, 1,441 used the original pitch and ten needed a shift of five semitones. The 28 songs include all 16 found by the earlier instrument-specific scan. I now check full pretraining comparisons a second time on the remaining **816 songs**. The 66M model still saves 0.04143 bits per note over 29M, with a paired interval of 0.03850 to 0.04476. For the separate next-pitch probe below, the broader scan flags one handoff example and ten same-player examples against the *full* training set.

### Can a new player finish a line?

A second test reserves 572 validation songs outside the 256-song pilot panel and the 16 known training overlaps. In 4/4 scores, track each instrument's actual sounding attacks, expanding any earlier references. Match four consecutive single-pitch attacks with at least three pitch classes and exactly the same pitches and timing. Require the next onset at the same time within its bar. The most recent match must be at least eight bars back. Give the player the current onset. Supply no current pitch, no velocity and no following events.

For one cohort, all qualifying sources in the previous 128 bars belonged to other instruments. For the other, all belonged to the current player. Exclude ambiguous cases and use the first eligible written prediction in each song for each cohort. We found 64 songs with a handoff and 405 with a same-player example. Some songs contribute to both groups. The target may be a variation, since we chose trials without checking its pitch.

The primary measure is the cost in bits of the recorded next pitch on the 64 handoffs, averaged by song. Also report the probability assigned to the source pitch, how often the musician repeated it, and the squared probability error. An increase in copying can hurt when the line changes. For a player that predicts the number of simultaneous notes, average its pitch distribution over its own possible counts. Never give it the recorded group size. The test measures continuation once four attacks already match. Free generation must still start that line.

On the 64 cross-instrument examples, the handoff edit gave the lowest average next-pitch cost of the eight pilot conditions. The saving was 0.0153 bits at seed 37 and 0.0201 at seed 83. The average change from 3.2324 to 3.2146 was **−0.0177 [−0.0388, +0.0027]**. The interval includes zero. A key change at every visit raised this cost by 0.1245 [0.0323, 0.2186]. These small models put only about 17% on the previous answer, which the musicians chose on 54 of 64 trials. [All paired results](../data/research/augmentation/answer-study.json)

On the same 64 handoffs, the full 29M dynamics model put 68.95% on the earlier instrument's answer, down 4.74 points [−8.71, −0.97] from 29M Score. The recorded pitch cost increased from 0.7615 to 0.9099 bits [change −0.0044, +0.3078]. On 405 same-player examples the change was −0.0139 bits [−0.0970, +0.0691]. We cannot establish a difference in prediction cost in either group.

### Will a full player learn to hand off a melody?

I froze a [training comparison](../data/research/handoff/check-study.json) before the full handoff run. Use the same seed 37, 29M Score, 11,000 updates with eight windows per update, vanilla sampling and the usual +1.5 distant adjustment with 1.5 revisit cost. Only the training examples change. Use `--augment answers` by itself on alternate visits. This invites the model to continue a familiar melody on another instrument, while retaining unedited performances.

The primary comparison is the cost of the next pitch on the same 64 handoffs described above, followed by the stricter 63. We used the first 64 to choose this intervention, so we should expect an optimistic result. As a check, search the complementary 256 pilot validation songs with the same rule. They contribute 23 handoffs and 165 same-player cues, with 23 and 164 after screening. This is the first handoff measurement on those songs. Ordinary validation on them already informed the pilot. Compare both sets and their screened union (86 handoffs, 559 same-player examples). Track source-note probability, performance on variations and ordinary loss over the 816 screened songs.

**Can the model start a handoff by itself?** The automatic measure follows the uppermost note of each pitched instrument at each attack in the first 64 complete bars. Look for an exact match in pitch and relative timing over eight attacks crossing a bar line, covering at least three quarter notes, with at least four pitch classes and no gap longer than two quarter notes. The closest earlier appearance must begin at least eight bars back and finish at least four beats before the new one. All instruments playing it now must be new to the line. This excludes simultaneous doubling and returns to a previous player. Count songs and keep the first example. Also check twelve attacks. Accompaniment can qualify. This rule misses ornamentation and transposition.

Of [844 validation songs](../data/research/validation-ensemble.json), 773 brought back at least one eight-attack line and 44 gave one to a new instrument. At twelve attacks, 28 songs handed one over. None of the ten initial development panels did this at eight attacks, even though distant sampling brought back an exact line in 29 of 32 Score pieces and 24 of 32 Scale pieces. The panels share seeds and training data. A group of 32 is small for a rare event.

I [checked the training intervention](../data/research/handoff-exposure.json) against this same musical definition. Rebuilding the 6,515 alternatives reproduced the original hash. Of those, 3,556 change a phrase starting within the first 64 bars. In these windows, the eight-attack detector found a handoff in 216 originals and 2,994 alternatives. The twelve-attack count rose from 155 to 3,218. The eight- and twelve-attack checks each require their own span, range and closest previous match, so the sets do not nest. Of the 2,778 newly qualifying eight-attack windows, 839 reuse an instrument already in the song. The other 1,939 add a new instrument. A change in the number of instruments is therefore another possible explanation for a generation difference.

The [first apparent generated handoff](../data/research/listen/overlap-handoff.mp3) I heard in Expanded, development seed 71008 with a distant bonus, was mostly chordal accompaniment. Eight upper pitches match when electric piano takes over a guitar pattern. The electric piano achieves this by stitching together two of its own old bars. I kept the original measure and added a second one before the Handoff run. Require the player to strike only one pitch at each attack of the line, in both appearances. A chordal occurrence remains in the history and can still disqualify a future match. At eight attacks this leaves **28 of 844 validation songs**, at twelve it leaves 22. This excludes the generated example. Every original validation count and witness stayed the same.

The development sheet SHA-256 is `c53cc913ed9868f1f42cb4be04fd96ff9e6c6d8d1d3ab9034cd40416b6ce17a6`.

```bash
python -m experiments.answer_probe --select --pilot-only --panel data/research/answer-pilot.npz
python -m experiments.answer_probe --weights data/research/score/best.pt \
  --panel data/research/answer-pilot.npz --out data/research/score/answer-pilot.json
for p in answer-probe answer-pilot
do
  python -m experiments.answer_probe --weights data/research/handoff/best.pt \
    --panel "data/research/$p.npz" --against "data/research/score/$p.json" \
    --out "data/research/handoff/$p.json"
done
python -m experiments.answer_screen data/research/{score,handoff}
python -m experiments.ensemble_lines --reference data/research/validation-ensemble.json \
  data/research/{score,scale,augmented,onsets,handoff}/{development,fresh-11000} \
  data/research/{binding,echo}/phrase-11000
```

### Is there a shared route for melody across instruments?

The original 29M model's top prediction was right on 55 of 64 handoffs. The recorded pitch repeated the earlier note 54 times. That leaves an ambiguity. The model might be predicting from the four recent attacks without consulting the instrument that first played the line.

Use the heads already selected on a separate task involving the *same* instrument, layer 7 head 5 at 29M and layer 9 head 6 at 66M. Do not select any new heads here. Of the 64 handoffs, 38 had a directly written source that had never been replayed through a part reference. Remove the six songs used in the head search. Compare the remaining 32 with 32 different songs in which the same player continued the line, matched as closely as possible in bars of separation. Use the same signed pitch shift in each pair, balancing the two directions.

Change just the old note by one semitone. At the final prediction restore its original value vector in that one head. The primary measurement is how much probability returns to the **old pitch** relative to the edited trajectory. Compare with restoring the key, the other heads' values at the same note, or the same head's values everywhere else. Check the reverse exchange as well. This isolates an information path at a specified onset. It cannot tell us whether the song would start this phrase unprompted.

[Hear three replies](../data/research/listen/guitar-to-sax.mp3) · [Unextended note lengths](../data/research/listen/sax-answer-29.mp3) · [All 18 edits and their probabilities](../data/research/score/answer-audio/trace.json)

For the demonstration I reused the original guitar piece above. Each pass plays five guitar attacks, then the sax excerpt from eight bars later. I supplied everything except the sax's last pitch and played its most probable answer. In the first pass the guitar ends on B4 and the 29M model answers B4 with 95.6% probability. In the second I moved the guitar's last pitch to B♭4. The model gave B4 only 26.0% and picked B♭4. In the third the guitar **still plays B♭4**, but the original value at the guitar note in layer 7, head 5 is restored at the sax query. The probability of B4 comes back to 91.7%. In the first link both instruments hold their last note slightly longer for listening. The edit first worked on the earliest eligible answer. It worked on all 18 one-semitone trials in this example. The trials share a phrase.

On the 32 recorded handoffs, the same head devoted 28.7% of its attention to the old note. The model's mean probability for the original pitch fell from 71.0% to 44.7% after the edit. Restoring one value brought it back to **71.3%**. The increase was 26.6 percentage points [16.5, 37.4]. Restoring just the key gave 50.2%, restoring this head's other values gave 44.5% and restoring other heads' values at this note gave 47.0%. The reverse edit, putting the altered value into the clean trajectory, reduced the probability to 51.3%.

For the 32 same-player controls, value restoration recovered 52.0 points [40.4, 63.7]. The gain was 25.4 points smaller with a different instrument [8.2, 42.7] at almost the same mean lag, 23.47 versus 23.53 bars. We matched the gap. The instruments, scoring and difficulty can still differ. The broader overlap scan flagged one handoff and two controls in this subset.

At 66M the previously selected head assigned 14.0% attention to the source during a handoff and 43.9% in its same-player control. The original, edited and restored probabilities were 75.1%, 61.0%, 67.6% for handoffs and 87.0%, 27.7%, 55.3% for the same player. Restoration gained **6.6 points [3.2, 10.8]** across instruments and **27.6 [19.4, 35.9]** within one instrument. The larger model depends less on this particular route in the handoff examples. Other routes could carry similar information.

On the broader panel of 64 handoffs, the 29M model cost 0.762 bits per query versus 0.823 at 66M, a difference of +0.061 [−0.085, 0.220]. The change on 405 same-player queries was −0.060 [−0.145, 0.021]. These data do not establish which size is better for handing off phrases.

### When does the new instrument start following the old one?

The earlier intervention only tested attack five. Now replay each of the five attacks as a separate experiment, always ending the input just before its pitch. The model knows which instrument is playing and its onset. In each replay, move only the corresponding old pitch by a semitone. Then, at the current decision, restore one value vector or one key vector from the earlier note. Keep the same previous head search. Exclude all songs in that search and all matches under the broader overlap audit. Require five explicitly written notes from each player and no reference to the source notes up to this point.

Compare first versus fourth attack for the drop in probability of the original source pitch, and for how much that one value recovers. Both notes match by selection. The fifth attack can vary. A bigger effect after several notes would show how the model uses a cue already in progress. This cannot tell us whether the model would have started the line without being told which instrument and onset to use. The free generation check is separate.

On [37 handoffs](../data/research/score/answer-entry.json), the original 29M model uses the old player more as the new player gets further into the line. The selected head is still layer 7, head 5. Each column gives a separate replay ending just before the note being predicted. I changed the old note corresponding to that column alone.

| What the head does | First | Second | Third | Fourth | Fifth |
|---|---:|---:|---:|---:|---:|
| Share of attention on the source note | 9.16% | 13.87% | 19.05% | 22.12% | 27.64% |
| Probability of the original pitch before the edit | 43.55% | 62.97% | 74.42% | 71.44% | 71.49% |
| After the edit | 37.04% | 54.92% | 60.03% | 52.17% | 45.70% |
| Probability lost, points | 6.50 | 8.05 | 14.40 | 19.27 | 25.79 |
| Recovered by restoring the value, points | 6.82 | 8.33 | 14.35 | 19.85 | 26.65 |
| Recovered by restoring the key, points | 1.17 | 0.23 | 0.30 | 1.25 | 4.40 |

The effect of the earlier pitch grows by 12.77 points [5.36, 20.95] between the first and fourth notes. Recovery after restoring the old value increases by 13.03 points [5.35, 21.42]. A restoration can exceed the average edit effect because it changes just one signal while leaving other activations in their edited state. The performer kept the source pitch in 31 of 37 fifth notes. [Inspect each note and song](inside-the-transformer.html#handoff)

I repeated the experiment on [exactly those 37 songs at 66M](../data/research/scale/answer-entry.json). The selected head here is layer 9, head 6.

| What the head does | First | Second | Third | Fourth | Fifth |
|---|---:|---:|---:|---:|---:|
| Share of attention on the source note | 4.00% | 9.34% | 7.77% | 9.90% | 14.43% |
| Probability of the original pitch before the edit | 42.14% | 61.85% | 72.44% | 75.07% | 76.72% |
| After the edit | 36.04% | 52.03% | 59.60% | 59.01% | 60.54% |
| Probability lost, points | 6.11 | 9.82 | 12.84 | 16.06 | 16.18 |
| Recovered by restoring the value, points | 1.79 | 5.06 | 6.15 | 5.21 | 6.79 |
| Recovered by restoring the key, points | 0.03 | 0.40 | 1.04 | 0.10 | 0.14 |

The old note's effect again grew from attack one to attack four, by 9.96 points [2.38, 18.01]. The extra recovery through this one head was 3.42 points [0.77, 6.50]. The larger model still assigns 60.54% probability to the old fifth pitch when its counterpart has changed. Other parts of the context can support the answer. Restoring one head cannot tell us how much is carried by other heads or how much the player could predict from the new line alone.

```bash
python -m experiments.handoff_audit
python -m experiments.answer_entry --root data/research/score
python -m experiments.answer_entry --root data/research/scale
```

### Is hearing the last pitch enough?

Freeze the qualifying five-attack lines and heads from the entry test. Change just the **second and third notes of the new instrument**, first up one semitone then down one, and average the two responses within each song. Preserve the first and fourth notes, timing, instrument, the whole old phrase and the distance between phrases. Predict the fifth pitch. Run the same semitone edit to the source instrument's answer under both conditions. This tests whether the influence of a particular earlier note depends on a multi-note cue. It also changes the local harmony, a potential explanation for changes in pitch probabilities.

The primary measurement is how much source influence changes. In each condition subtract the probability of the old pitch after changing its source from the probability before changing it. Compare the intact cue to the average of both altered cues. Also inspect the attention weight to the old answer and the amount recovered by restoring its original value vector in the selected head. This task keeps the immediately preceding note fixed. Match participants, head selection and source edit direction to the five-attack replay.

```bash
python -m experiments.answer_middle --root data/research/score
python -m experiments.answer_middle --root data/research/scale
```

In the [29M replay](../data/research/score/answer-middle.json) the influence of the source on the fifth note fell from 25.79 to 18.89 percentage points after I changed only notes two and three of the reply. The paired change was 6.90 points [2.36, 12.11]. Attention to the old answer fell from 27.64% to 18.97%, and restoring its value recovered 26.65 points with the matching cue and 19.10 with the altered cue. The model uses information from several recent notes to find the old answer. The response is gradual. Even after this disruption, it still uses the original source.

The [66M replay](../data/research/scale/answer-middle.json) repeated that result. The source's effect fell from 16.18 to 11.70 points [difference 4.48, interval 0.71 to 9.07]. Attention in the selected head fell from 14.43% to 10.28%. Restoring its value recovered 6.79 points before and 5.35 after changing the middle notes. The interval for that difference includes zero [−0.06, 3.06]. There is clearer evidence for an effect on the model's answer than for how much of that effect goes through this particular value.

### Where does the remaining influence enter?

A single head recovers much less of the 66M response than it does at 29M. Two explanations make different predictions. Other heads might read the old pitch directly. The information might also reach the query through later events that have already listened to the source.

On the same fifth notes, compute the original prefix and the prefix with the old pitch shifted. At the final prediction combine four signals from the two runs in all 16 ways.

1. The selected head's value at the original note.
2. The other values at that position, across every layer.
3. All keys at that position.
4. The keys and values at other positions plus the last input embedding.

Recompute the current token's query, key, value and feed-forward output in every layer. Check both endpoints against ordinary forward passes and the single-value change against the earlier experiment. A test independently constructs and decodes each of the 16 caches. Report the probability gain from restoring all values at the old position, and from restoring the rest of the history separately. To summarize interactions, also average each signal's marginal contribution over all 24 restoration orders. These are interventions on the last prediction. A pitch cached in a later position could itself have travelled through many earlier layers.

```bash
python -m experiments.answer_paths --root data/research/score
python -m experiments.answer_paths --root data/research/scale
```

**The larger model has another way to read the old note.** On [29M](../data/research/score/answer-paths.json), the selected head by itself recovered 26.65 points. Restoring every other value at that note while leaving that one out recovered only 2.60 [1.60, 3.93]. On [66M](../data/research/scale/answer-paths.json) the selected head recovered 6.79 points and the other values recovered **13.21** [8.70, 18.34]. Both sets of values together recovered 17.30. Restoring only the remaining history gave −1.01 [−1.94, −0.34]. The main effect at this query runs through the actual source position. The experiment leaves open whether a single additional head or a group carries the other 66M signal.

| Contribution averaged over restoration order, percentage points | 29M | 66M |
|---|---:|---:|
| Selected value | 23.29 [15.15, 31.82] | 5.47 [2.64, 9.02] |
| All other values at the old note | 1.81 [1.04, 2.74] | 10.62 [6.43, 15.60] |
| All keys at the old note | 1.36 [0.08, 2.89] | 0.59 [−0.42, 1.66] |
| Remaining context | −0.67 [−1.16, −0.30] | −0.50 [−0.95, −0.17] |
| **Total effect** | **25.79** | **16.18** |

[Try the four switches](inside-the-transformer.html#handoffPaths). Each setting replays the same 37 recorded handoffs using the selected checkpoint. The largest hidden-state replay error was below 0.000005 in both models.

For the [playable example](inside-the-transformer.html#routeListen), use the same authored guitar and sax line as before. The first 29M head alone restores B. In 66M, that model's selected head raises the probability of B from 15.8% to 25.8%. B flat still wins. Restoring only the remaining values at that position gives B 98.6% and changes the answer. The audio plays the highest-probability sax note for each setting. All other pitches, including the edited guitar B flat, remain fixed. I extended each instrument's last note to three sixteenths for listening. The two examples share exactly the same three possible rendered clips.

**Follow-up selection rule.** Rank single-value restorations on this one authored problem only. Take the head giving the largest increase in B probability after excluding the original selection. Freeze it before looking at individual alternatives in the validation set. Test how much that one extra value brings back by itself and alongside the first one on the 37 songs. These songs have already supplied the aggregate observations above. A head chosen for this particular musical problem might have very little effect on other music.

| Last-pitch recovery | [29M](../data/research/score/answer-heads.json) | [66M](../data/research/scale/answer-heads.json) |
|---|---:|---:|
| First head, selected on distant same-player lines | Layer 7, head 5 | Layer 9, head 6 |
| Second head, selected on the guitar and sax demo | Layer 8, head 3 | Layer 10, head 2 |
| B probability on demo, edited → restore second head | 26.0% → 81.3% | 15.8% → 93.2% |
| First alone on 37 songs, points | 26.65 | 6.79 |
| Second alone on 37 songs, points | 0.51 [0.28, 0.75] | 10.23 [6.40, 14.61] |
| Both together on 37 songs, points | 26.87 [17.69, 36.49] | 14.85 [9.84, 20.35] |
| Added by the second, given the first | 0.22 [0.12, 0.34] | 8.06 [4.73, 12.07] |

At 66M, another individual head accounts for much of the remaining effect. Layer 10, head 2 had also emerged from the [independent repeating guitar chord](../data/research/scale/chord-memory.json) in a different piece. Restoring those two values at one source note raises the probability of its original pitch by 14.85 points after an edit that cost 16.18. At 29M, a dramatic demonstration transferred poorly to the 37 recorded handoffs. Selecting a head on one vivid example is risky.

```bash
for arm in score scale
do
  run=data/research/$arm
  python -m experiments.answer_sounds --root "$run" --renderer "$AUDIO_PYTHON"
  python -m experiments.answer_heads --root "$run" --select
  python -m experiments.answer_heads --root "$run"
done
```

The 29M check also reads the original `score/answer-audio/trace.json` from `experiments.answer_audio`. The selection files are write-once. Omit `--select` when repeating the evaluation with an existing selection.

### Does a recovered note help the following note?

The next diagnostic uses all 25 of those 37 handoffs where the earlier instrument has one unambiguous sixth note later in the same part and bar. The clips end at the new player's fifth attack. We can ask whether that player would go on to the old sixth attack without showing it a sixth answer note.

Keep the reply's fifth onset and program fixed. Supply the earlier instrument's fifth velocity and duration identically in all conditions. Compute the probability of **each of the 89 legal fifth pitches** with the original history, the earlier fifth pitch edited, and both selected value vectors restored for the fifth pitch prediction on the edited history. In the last condition only that probability distribution changes. The model still sees the edit and gets no further restoration when reading back the pitch.

The primary measurement is the probability that the very next event is a note by this player at the original sixth onset and pitch, averaged exactly over those 89 choices. A chord addition, instrument change or end of bar is a miss. Compare restored versus edited, averaging equally across songs with a paired bootstrap. Report the unedited probability and the joint chance of getting both notes separately. Hold temperature at one. This isolates what gets through the fifth pitch. It is a conditional, local test of continuing a line, with no free choice of instrument or dynamics at note five.

| P(matching the source) on these 25 songs | Original | Edited | Restored | Restored minus edited, points |
|---|---:|---:|---:|---:|
| 29M fifth pitch | 64.23% | 42.80% | 66.03% | +23.23 [12.55, 34.90] |
| 29M sixth attack | 53.47% | 48.10% | 50.47% | +2.36 [−0.35, 5.50] |
| 29M both | 48.51% | 27.17% | 45.67% | +18.50 [8.83, 29.26] |
| 66M fifth pitch | 69.12% | 57.83% | 69.89% | +12.05 [7.13, 17.34] |
| 66M sixth attack | 55.29% | 47.70% | 48.31% | +0.61 [−1.03, 2.20] |
| 66M both | 52.23% | 37.76% | 44.85% | +7.09 [3.74, 10.92] |

Both interventions strongly recover the fifth pitch. The chances of matching the sixth attack alone rise only slightly, with both intervals including zero. The initial edit itself lowered that probability by 5.37 points [1.91, 9.19] at 29M and 7.59 [3.18, 12.79] at 66M. A local repair through the fifth pitch leaves other effects of the earlier change in place. The stronger two-note score mainly reflects matching pitch five more often. This is a reason to test cues that stay available over multiple attacks.

[Switch between pitch five, attack six and the pair](inside-the-transformer.html#handoffFollow) · [29M estimates](../data/research/score/answer-follow.json) · [66M estimates](../data/research/scale/answer-follow.json)

```bash
for run in data/research/{score,scale}
do
  python -m experiments.answer_follow --root "$run"
done
python -m experiments.activation_report
```

### Reproduce

Run from the repository root. The first commands audit just the training split and prepare a frozen pilot. The next command starts a paid Colab CLI session and releases it after every result is verified. Use a new output directory for a fresh selection.

```bash
python -m experiments.answers --out data/research/answers-audit.json
python -m experiments.answers --augment answers thin dynamics articulation \
  --out data/research/mixed-audit.json
python -m experiments.colab_augment --prepare
python -m experiments.augmentation_overlap --cache data/research/augmentation/subset.npz \
  --seeds 37 83 --out data/research/pilot-overlap.json
python -m experiments.answer_probe --select
python -m experiments.colab_augment --session score-augment-01 --gpu A100
python -m experiments.colab_augment --verify
python -m experiments.augmentation_report
python -m experiments.answer_probe --study
python -m experiments.augmentation_overlap --out data/research/augmentation-overlap.json
python -m experiments.paired_loss --results data/research/scale/checks/validation.json \
  --control score --candidate scale --audit data/research/augmentation-overlap.json \
  --out data/research/scale/wider-screen.json
python -m experiments.answer_trace --root data/research/scale
python -m experiments.answer_audio --root data/research/score
```

The optional switches also work with the existing full-data CLI. The example below requests a full pretraining run with all five changes.

```bash
python -m experiments.colab --view score --out data/research/augmented-full \
  --gpu A100 --steps 11000 --micro 4 --effective 8 --transpose 5 \
  --augment answers thin dynamics articulation \
  --weights-only --checks validation --check-baseline data/research/score/best.pt
```
