# What the music transformer learned

The [classical-only experiment](classical.md) uses a separate vocabulary and corpus. Switching its decoder from Llama to [Qwen3](classical-qwen3.md) improved test loss from **3.087 to 2.785 bits per note** on 80 held-out pieces. [Compare the players blind](../data/research/classical/qwen3-listen.html) or [change a reference and hear how the quartet responds](../data/research/classical/qwen3-cue.html).

## What did Qwen3 learn?

**Use Qwen3 for the next classical pretraining run.** With 29M parameters in each model, it improved prediction in all 29 validation works for both seeds. Pitch explained 70–72% of the gain. The [training curves](../data/research/classical/qwen3-curves.html) crossed Llama's best validation loss by step 2,250 out of 3,500 in both runs. The training speed and GPU memory costs are [recorded here](classical-qwen3.md#does-it-cost-more-to-train).

**It uses earlier notes.** When we [hid bars 1–48 from attention](../data/research/classical/qwen3-maps.html), the biggest change in pitch prediction came on notes that had last occurred there at the same beat, in the same part and meter. The cost was 0.40 and 0.56 bits per such pitch for Qwen3, compared with about 0.09 for Llama in either run. The old bars helped even though Qwen3 put less average attention on them at bar boundaries.

**Starting a return is still hard.** With the same instruments and meter supplied, Qwen3 repeated an eight-note line in 15 of 66 pieces, Llama in 16 and composers in 52. With 16 written bars supplied, Qwen3 answered the opening in 13 of 66 continuations. The composers did so in 40. [Hear one return an octave higher](../data/research/classical/qwen3-audio/theme-5512-solo.mp3). The generated line starts after five seconds.

With only the length supplied, Qwen3 brought back a line in 4 of 64 pieces in one run and 18 of 64 in the other. The second player reused whole parts very often once a recent return had given it a cue. Without a cue it did so just 1.58% of the time, versus 2.58% in written music. [Hear it change the texture of an orchestra](../data/research/classical/seed71/qwen3-panel-48-5/sample-339-excerpt.mp3). That 48-bar piece had no detected melodic return.

**Avoid a blanket rule for choosing old phrases.** In a quartet, changing only which earlier bar a reference pointed to raised the probability of one written answer from 0.42% to 91.84%. Swapping track embeddings reproduced the change. Swapping the bar summary alone barely moved it. Across full validation pieces, automatically changing ambiguous references worsened loss for both architectures and both seeds. I would test a learned choice among several earlier phrases and keep the original note targets.

### Would rewarding recurrence teach musical form?

**A loop can win.** I took the first 48 bars of 66 written validation movements from 27 works. Repeating bars 1–16 three times raised our four-bar similarity gain in **all 66**. The mean rose from 0.051 to 0.202. The metric compares pitch-class patterns in order with the same bars shuffled, allowing a single transposition per phrase. The one-to-four-bar loop detector flagged only two of these 16-bar loops. All 66 had an exact replay of four or more bars, but so did 14 originals. These are [controlled edits](../data/research/classical/structure-reward-audit.json), with no listener labels.

**Qwen3 already detects some changes in order.** Swapping bars 9–16 with 25–32 kept all the notes. Each checkpoint assigned lower loss to the written order in 61 excerpts and to the swap in three. In two, the swapped passages were identical. A bad transition could give away the edit. After four unchanged bars, the evidence was much weaker.

| Edit and targets scored | Seed 37 | Seed 71 |
|---|---:|---:|
| Swap, entire excerpt | +0.120 [+0.094, +0.144] | +0.128 [+0.099, +0.157] |
| Swap, only newly played notes in bars 37–48 | +0.010 [−0.003, +0.022] | +0.011 [−0.003, +0.026] |
| Loop of bars 1–16, entire excerpt | −1.901 [−2.123, −1.697] | −1.887 [−2.110, −1.680] |

These are [changes in bits per note](../data/research/classical/structure-reward-likelihood.json) relative to the written order, averaged by movement with 95% bootstrap intervals resampling complete works. The ending test compared identical note targets, excluding reference instructions. Four excerpts had no new notes there, leaving 62 from 25 works. Both checkpoints found the loop easier to predict in all 66 comparisons. Its notes and density can differ, and repeated parts are cheap to encode. Learning from written examples by cross-entropy and choosing the easiest piece to predict give different incentives.

Run `python -m experiments.classical_reward_audit` then `python -m experiments.classical_reward_likelihood` with the classical corpus and both Qwen3 checkpoints.

**Next experiment for pretraining.** Keep the note loss and predict a phrase plan before playing the notes. On written scores, use rhythm and pitch intervals to estimate whether a passage develops the current idea, varies an earlier phrase or introduces contrasting material. Allow several plausible sources and give uncertain labels less weight. Train the plan from past music alone and let the note decoder read it. At generation time, sample the plan. This gives it a direct role in composing, unlike the [timing readout](classical-motif-training.md). [Theme Transformer](https://arxiv.org/abs/2111.04093) is a precedent for extracting and conditioning on themes. Choosing when to use one is the experiment here.

For each phrase, let $h$ be the prefix, $x$ the notes, $z$ the plan and $q(z)$ the distribution of readings inferred from the written example. A first loss to try is

$$
\mathcal{L}=\mathbb{E}_{z\sim q}\left[\mathcal{L}_{\text{score}}(x\mid h,z)\right]
+\lambda\,w\,\mathrm{CE}\left(q, p_\theta(z\mid h)\right).
$$

Average the score loss per sounding note and plan loss per phrase so dense accompaniment cannot drown out the planning signal. The confidence $w$ reflects the reliability of the analysis. Multiple interpretations of one passage and multiple valid continuations are different uncertainties. The first is captured by $q$. The model learns the second from different examples in the corpus. Evaluate with sampled plans so that a label extracted from future notes cannot give the player an unfair advantage.

Keep the opening fixed, change only the plan and test whether listeners can hear the change. Compare complete continuations blind, including literal loops and pieces with little repetition. Use listener choices to check any proposed reward before optimizing it.

### Would an AI judge give us a better reward?

[Try five blind pairs](../data/research/classical/judge-pilot/listen.html) before reading the outcomes. Each shares a 16-bar opening and has 32 more bars. The [panel builder](../experiments/classical_judge.py) selects short examples in a fixed meter from five different validation works. Each pair uses the same synthesizer, tempo and gain. The reveal shows the source and my listening notes. The page shuffles A and B on load and can export choices locally.

I knew what kinds of examples were in the set. I heard the audio in sections with the opening shared, recorded preferences, then checked the hidden labels and MIDI. This was one AI listener, one presentation order and no human ratings.

| Pair | Choice | What I heard |
|---|---|---|
| 1 | Tie | The same vocal turns and piano response. Both files were identical. |
| 2 | Written score | The other version restarted at bars 17 and 33. Only the original introduced a singer, so instrumentation also gave this one away. |
| 3 | Edited quartet, slight preference | Moving the opening call from bar 17 to bar 33 gave the quieter reply more space. The written version led more smoothly into the final phrase. |
| 4 | Qwen3 | The held vocal note handed the phrase to the piano around 0:30. I liked Llama's ending more. |
| 5 | Llama | The opening run returned after a pause around 0:30 and continued differently. Qwen3 brought back a later idea, then ended with three detached chords. |

The strongest lesson came from the [written quartet](../data/research/classical/judge-pilot/3B.mp3) and its [edit](../data/research/classical/judge-pilot/3A.mp3). The two have the same notes, with bars 17–24 and 33–40 exchanged. A judge can prefer the edit. The score verifies the timing of the return. Only listeners can tell us whether they share that preference.

For [reinforcement learning from AI feedback](https://proceedings.mlr.press/v235/lee24t.html), first compare independent judgments in both orders. Ask for audible evidence of development, contrast and resolution with timestamps, allow ties and discard inconsistent preferences. A [study of music judges](https://arxiv.org/abs/2610.13247) found substantial order effects. Calibrate on human votes from distinct works, particularly generated pairs where the musicians and rendering match. Evaluate whether selecting the judge's favorite from several candidates improves blind listening over random selection. Keep the validation examples out of training. Only if that helps would I try optimizing a frozen judge's rankings with a penalty for drifting too far from the pretrained player.

### A reproducibility issue in the optional pointer

The [part pointer](../src/score_pointer.py) can use one earlier key for many later queries. In a CPU run with eight threads, advanced indexing accumulated the contributions to that key in varying order. A [small regression test](../tests/test_score_pointer.py) found 388 differing gradient entries out of 1,024 on repeated backward passes through the same graph. The maximum difference was about 1.2 × 10⁻⁷. That was enough for interrupted pretraining to diverge from an uninterrupted run. Using an embedding lookup with a padding index for missing keys fixed the repeated-gradient test. The four classical comparison jobs had this optional feature disabled.

## Mixed-genre experiments

**I'd keep the 66M transformer as our strongest player. It reads earlier music more effectively. Deciding when to bring a theme back is still a weakness.** The most useful distinction so far is between finishing a recognizable phrase and starting one.

[Listen to the 66M model with the score](../data/research/listen/scale-19.html) · [Short excerpt](../data/research/listen/scale-19-passage.mp3) · [MIDI](../data/research/scale/listening/sample-19.mid)

I hear the guitar establish a pulse. The middle gets crowded. The clearest moment comes near the end, when the strings give way to the piano and then return. At 7,000 updates this seed ran out of context at bar 89. At 11,000 it reached all 138 planned bars. The draws diverge early, so these are two pieces that share a seed.

## How much did scaling buy?

Each version reads 8,192 score events. We removed 2.53 million duplicate attacks and gave each instrument a way to replay an identical earlier part with one reference. Now 96.9% of training songs fit in a window. The model predicts a length, an instrument list, bars, parts, and the notes of new parts. It pays for every instruction in its loss.

We pretrained both models from scratch for 11,000 updates on the same 88,000 windows. The larger one used more compute. We removed 16 validation songs with an exact eight-bar match to training music for the paired comparison below.

| Validation measure | 8 layers, width 512 | 12 layers, width 640 |
|---|---:|---:|
| Parameters | 29M | 66M |
| Bits per sounding note, 828 songs ↓ | 1.6959 | **1.6541** |
| Cost of playing the notes | 1.5141 | 1.4794 |
| Cost of arranging the parts | 0.1817 | 0.1747 |
| Cost of distant pitched references alone | 0.0511 | 0.0496 |

The larger model improved **777 of 828 songs**. The saving was 0.0417 bits per note with a 95% interval of 0.0388 to 0.0449 across songs. We trained one seed per architecture. This comparison measures prediction of recorded music. It can't tell us which model writes more satisfying songs on its own.

### Can I hear the difference?

[Try the six blind comparisons](../data/research/listen/blind.html). I listened to 18 clips before reading the labels. I preferred the larger model to the smaller one four times. I picked the recorded MIDI first four times and the 66M continuation twice. This is one listener's impression on six openings.

In the [guitar example](../data/research/listen/set-one/05-c.mp3) I mistook the larger model for the recording. It takes over eight seconds in. It wrote a guitar fill and an answer, then replayed those two guitar parts four bars later with a different accompaniment. [Listen past the excerpt](../data/research/listen/overdrive.mp3) and there's a catch. The guitar gets busier until the riff is hard to hear. The underlying tempo stays the same.

The other model produced [a nasty buzz](../data/research/listen/trombone.mp3). That was one trombone program playing 76 notes in two seconds. Its widest chord was only six pitches. I repeated the same draw with an adjustment for the number of notes per beat. It stopped after 12 pitches. You can still hear the first short buzz. This also cuts back some energetic guitar parts, so I would keep the adjustment optional.

## What the activations actually showed

**1. The larger model uses its long memory.** In 128 songs we predicted bars 65–68. With everything available, 66M led by 0.058 bits per note. When we blocked the current predictions from attending directly to bars 1–48, the lead shrank to 0.007. Blocking only the route through intervening attention states left most of the lead intact. Bar and part summaries stayed available. [Compare the two routes](inside-the-transformer.html#distance)

**2. One old note can change the next pitch.** We found matching phrases about 50 bars apart. The player had already matched at least three attacks. We supplied the next onset and hid the pitch. We chose a head on 64 songs and measured it on 64 other songs. We edited one earlier pitch by a semitone, kept that edit, and put back selected internal activations at the next prediction.

| Probability of the original source pitch | 29M, layer 7 head 5 | 66M, layer 9 head 6 |
|---|---:|---:|
| Original music | 79.9% | 83.0% |
| Edit a different old note at a similar distance | 79.8% | 83.3% |
| Edit the matching note | 55.6% | 54.7% |
| Restore just its 64-number value vector | **80.7%** | **77.6%** |
| Restore the whole head output | 79.0% | 76.2% |

The value is the content a head reads. Its key helps decide how much attention it gets. Restoring only the key in 66M recovered 2.6 percentage points. Restoring the content recovered 22.9 points with attention weights unchanged. Both sizes learned a similar way to finish a phrase. We couldn't establish a difference in this effect between sizes. The musicians repeated that next pitch in 54 of 64 cases.

[Inspect the individual interventions](inside-the-transformer.html#recall) · [Hear bars 28 and 100 side by side](../data/research/listen/c11-long-octave.mp3). In this 29M bass example the later answer ends on E. Changing the earlier E to F makes it end on G♯. Restoring the head brings the answer back to E while the F stays. The isolated bass is raised an octave for small speakers.

**3. The models still underestimate the start of a return.** We stopped before the first pitched instrument in each bar, keeping the drums. After four bars without a distant retrieval, how likely was that instrument to reuse an exact part last played at least eight bars earlier? There were 114 returns in 3,475 entrances. Giving each song equal weight, the recorded rate was **4.8%**. The models predicted **2.2% and 2.3%**. This test misses variations and transpositions. [Inspect entrances](inside-the-transformer.html#entry)

They do recognize some promising moments. Compare different pieces at the same bar, each with drums and similar opportunities to reuse older parts. Over 105 real returns in 71 songs, 66M ranked the return above the non-return **85.5%** of the time. The 29M model scored 85.7%. Counting available choices scored 50.7%. Our earlier comparison within a song had a flaw. The rules almost always put the control earlier than the return.

**4. Once one player returns, the next gets a clear cue.** We redirected the first instrument to a different playable bar and supplied the next instrument's identity. In 64 held-back pairs, the chance of the second player choosing the original bar fell from 36.6% to 4.7% at 66M. Keeping the redirect but restoring the first layer's feed-forward output brought it back to **36.4%**. Changing just the distance had almost the full effect. Changing just the notes hardly moved the prediction. Even a small arranger trained without notes learned this signal. This helps explain why starting a return is such an important decision. [Try the swaps](inside-the-transformer.html#relay)

[Hear a single activation change the guitar](../data/research/listen/scale-19-cue.mp3). In bar 67 of a generated piece, piano and guitar both reuse bar 51. We point the piano at bar 55. The guitar now writes a low, sustained E major chord. In take three, the piano keeps that change. Putting back the first feed-forward output for one decision brings back the guitar's three short B notes. This is a selected example with both instruments fixed.

**5. A drum choice can change what comes next.** We left the identity of the next instrument open. When we redirected the drums from an old part to a recent one, 66M's chance of bringing back any distant pitched part fell from **15.3% to 3.7%**. Restoring one feed-forward output at the drum choice brought it to **15.2%**. This held over 64 cases. The file format puts drums first, so this tells us about the transformer. We can't infer who led the band.

**6. The same instruction works across pieces.** We measured the difference between “eight bars back” and “sixteen bars back” in the first layer of 66M. We averaged it over 64 pieces and applied it to 64 others. The first player's music stayed fixed. The second player's chance of choosing the other bar rose from **1.25% to 24.10%**. An equally large random change reached 1.55%. Overall reuse barely moved. This signal tells a player *which bar* to revisit. The input states the distance explicitly, so the result says little about recognizing the musical role of a chorus.

[Hear that signal on guitar](../data/research/listen/scale-19-transfer.mp3) · [Explore all three models](inside-the-transformer.html#transfer). Listen to the last bar of each take. The piano stays the same. In the second take the guitar writes a long chord. The intervention made the requested source more likely, but the original random draw still favored writing something new.

**7. There is a faint signal before anyone plays.** We paired 106 recorded drum returns by bar and meter. Both old bars were available in both songs and the correct answer reversed. Before any player named a source, 66M chose correctly between the two about 59% of the time. Taking away access to just the correct old drum header hurt more than taking away its competitor. Given all its options the model put only 3.8% on the correct one. Even the separate arranger, which sees no notes, learned something about where to look.

**8. A single saved value can change an audible chord.** [Listen for eight seconds](../data/research/listen/guitar-third.mp3) or [compare all 64 draws](../data/research/listen/guitar-memory.html). For the second pass I lowered one B in the first guitar chord to B♭. For the third I kept that minor chord and put one saved value from the major chord back into layer 8, head 2 of the dynamics model. All 30 notes that followed came out exactly like the first, major pass. I chose this unusually clear example. Across 64 draws the patch added an average of **1.23 B3 attacks** [0.73, 1.80]. In 22 draws it changed no notes. This identifies a way to carry a chord tone forward within a bar. It doesn't explain why the guitar kept strumming for ten bars. [How I tested it](pretraining-research.md#the-same-chord-can-keep-coming-back-without-a-repeat-sign)

**9. Several notes help the new instrument find its cue.** In [37 recorded handoffs](inside-the-transformer.html#handoff), I shifted a single pitch on the old instrument. At the first matching attack, that cost the original pitch about six percentage points of probability on both models. At the fifth it cost 25.8 points on 29M and 16.2 on 66M. Changing only the second and third notes of the new line weakened the effects to 18.9 and 11.7 points, respectively. The immediately preceding pitch stayed the same. We supplied the instrument and timing for these tests.

**10. Two heads carry much of the answer at 66M.** One was selected on single-player phrases. A second emerged from the guitar and sax demo, layer 10, head 2. On the 37 recorded handoffs, restoring the two old values together brought back 14.85 points after the edit cost 16.18. The demo also suggested a second head at 29M, but adding it there recovered only 0.22 extra points. [Play the four switches](inside-the-transformer.html#handoffPaths) · [See the matched comparisons](data-augmentation.md#where-does-the-remaining-influence-enter)

**11. A recovered pitch has little carryover.** In 25 recorded handoffs, restoring the two selected values for just the fifth pitch raised its match probability by 12.05 points at 66M. Averaging over all 89 fifth pitches, the next attack gained only 0.61 points [−1.03, 2.20]. The original edit had cost that next attack 7.59 points. This test keeps the older pitch edited while passing the corrected reply back to the model. We have evidence for a local pitch signal. Whether a longer phrase can be sustained needs a separate test. [Compare the two notes](inside-the-transformer.html#handoffFollow) · [Method](data-augmentation.md#does-a-recovered-note-help-the-following-note)

## Where structure breaks down

* **Returning to the opening is still rare.** On 96 new validation openings, the recording brought a 12-attack line back after time away in 56 songs, 29M in 12, 66M in 18. The advantage for 66M is uncertain [−4.17, +15.63 percentage points]. Most of its matched attacks used explicit references. Fully written returns occurred in four 66M and six 29M continuations. [Replication and part-by-part audit](pretraining-research.md#how-much-of-a-returning-line-was-written-out)
* **A song-wide target has little influence.** We let a 29M model predict how much it would repeat and keep count as it played. On 64 fixed recordings, moving the target for distant reuse up by 20 percentage points raised the chance of choosing a distant part by just 2.24 points where one was available. Most of the effect came from the counter's output adjustment. [Read the intervention](pretraining-research.md#how-strongly-does-the-predicted-rate-affect-a-decision) · [Hear Switchback](../data/research/listen/switchback.html)
* **Small decisions accumulate.** On 48 recorded openings, 29M predicted 39.9% pitched reuse on real continuations and 38.6% when we rewrote only the new notes. Letting it choose which parts to reuse brought that to 16.9%, even with the instrument entrances fixed. [Controlled continuations](inside-the-transformer.html#rollout)
* **Scaling alone left much of that gap open.** With the same instrument entrances, the 66M forecast also fell from 40.0% to 18.2%. With complete freedom after the opening it actually retrieved a distant part on 5.3% of choices, against 18.3% in recordings.
* **A plan needs a way to influence the player.** The first Outline model planned distant returns in 22 of 32 pieces and realized none at the intended locations. In a separate model, Binding, we let the instrument vote directly for the part named in its plan. On 128 songs with plans extracted from the recordings, prediction error for following the plan fell from 0.148 to 0.107 on the Brier scale. On the screened validation set Binding saved 0.0127 bits per note on distant references versus Outline. Its total cost still exceeded plain Score's because the outline costs bits too. [Hear the phrase come back and change](../data/research/listen/binding-11-lag20.mp3)
* **Musicians vary the details.** When a recorded plan named a matching instrument at least eight bars back, 84% of newly written pitched notes matched a source onset and pitch, but only 53% matched the dynamics and length too. The recorded plan already favors similar bars. We're testing a player that can consult and edit individual source notes.
* **Strong cues can take over.** Binding played the first planned return in 1 of 18 eligible pieces. A +4 bonus raised that to 14 of 18, but then it copied 99.4% of eligible parts. Even when we removed the bonus for one decision, its prior choices often led it to keep following the plan. [Compare the two guitar takes](../data/research/listen/binding-guitars.mp3)
* **A recurring line can be accompaniment.** In the first 64 bars, 90% of validation pieces had a matching 12-attack line after a gap, compared with 10 of 32 Score pieces. Encouraging distant reuse brought that to 28 of 32. Only one of those 32 changed instrument or transposed a matching line, compared with 22% of validation pieces. Two untreated Score pieces also had a 24-attack match to training music. This deserves review. Shared accompaniments and arrangements of the same tune can match.

On the 32 development seeds, plain 66M finished 20 songs to 29M's 26. Nine of the larger model's pieces had at least one instrument play 13 or more pitches simultaneously, against two for the smaller model. **My choice for predicting recorded music and my choice for generating a whole song can differ.**

When we gave 29M the first pitched player's real reuse decision in each bar, later players' predicted chance of reaching eight or more bars back rose from 2.2% to 6.0%. Supplying just the drummer's decision reached 3.2%. With the complete recorded arrangement the prediction was 13.6%. A good first cue helps, but other players still have to carry the phrase.

## What we can teach with synthetic examples

[Compare the 16 short pretraining runs](augmentation-results.html). Changing selected instruments' velocity by one level won both training seeds, saving 0.0130 bits per note. Backing rests saved 0.0062. Combining all five edits cost an extra 0.0158. These are exploratory 4.90M models.

**The dynamics gain disappeared at 29M.** After 11,000 steps it took slightly fewer bits to name a distant part but more to predict a pitch. On 816 songs total cost rose by 0.00232 bits per note [0.00032, 0.00442]. I kept unedited Score as the control. Passing a phrase to another instrument helped the small models predict the next pitch in both starts, but the 64-song interval included zero. [Full-scale comparison](data-augmentation.md#did-the-pilot-win-survive-a-full-run)

[Hear one internal edit change the sax reply](../data/research/listen/guitar-to-sax.mp3). I supplied the short piece except for the sax's final pitch in each pass. Lowering the last guitar note by a semitone pulled the sax down too. Restoring one value in layer 7, head 5 brought **only the sax** back up. On 32 recorded handoffs the same internal edit restored 26.6 percentage points of probability to the old pitch. The model can carry an idea across instruments once the reply has begun. In this example I chose when the sax would enter.

[Try each edit while listening](../data/research/listen/augmentation.html) · [Listen to a guitar hook handed to the sax](../data/research/listen/example-pair.mp3) · [See the five controls](data-augmentation.md)

For this demonstration I wrote a twelve-bar piece and put it through the training code. In 6,515 real training windows we found a line that comes back after a break and can be handed to another instrument. In 5,288 cases the player already varied the ending. We can keep those human variations, change who plays them and compare against training on exactly the same songs. A separate edit can let a chordal instrument rest for four bars. I hear the keyboard's return more clearly after that space.

## Writing out the same notes can change what comes next

I kept the music identical in 64 validation songs. For bars 9–16 I replaced repeat instructions in the pitched instruments with the exact notes, including velocities and lengths. In bar 17 the smaller player's chance of repeating a part fell from **29.6% to 7.4%**. The larger one's fell from **30.0% to 8.7%**. Writing out just the drums barely moved either. [Results and controls](pretraining-research.md#does-the-sound-of-the-past-or-the-way-it-was-encoded-prompt-a-return)

[Switch three signals inside the model](inside-the-transformer.html#notation). In 66M, restoring the distance signal alone brought the chance of a repeat sign from 8.7% to 24.2%. Restoring the model's summary of the old part as well brought it to 27.2%. All of the extra written notes were still there.

[Hear two 66M endings](../data/research/listen/scale-42-endings.mp3). I heard almost the same guitar line even though the number of signs dropped from twelve to two. The model played 83 of 84 pitched attacks on the same instruments at the same pitches and times. Only the last bass pitch changed. [The 29M endings sound further apart](../data/research/listen/score-7-endings.mp3). I prefer the second one with its sustained final chord.

So I checked actual music across the 64 songs, including parts the model wrote note by note. The chance of matching a previous part's complete pattern of pitches and onsets dropped by **13.6 percentage points** in both models.

**That drop shrank to 4.8 points** after pretraining 29M from scratch with two ways of writing the same musical past. Every training answer stayed fixed. On the 24 songs where a repeat was appropriate, the estimate with written notes rose from 36% to 56%. The explicit distance signal still mattered most. This cost 0.0094 extra bits per sounding note on ordinary scores. [Controlled results](pretraining-research.md#can-pretraining-make-a-return-less-dependent-on-recent-reference-tokens) · [Hear two endings](../data/research/listen/expanded-42-endings.mp3). The first ends in a quick guitar flourish. In the second the bass holds a low G.

The effect repeated on 407 more songs. Writing out the past reduced matching by 14.6 points on Score and 4.3 points on Expanded. When each model continued freely, both retrieved earlier pitched parts about 20% of the time. I preferred Score on four of six songs in the [second blind set](../data/research/listen/blind-two.html). In [5B](../data/research/listen/return-strings.mp3), listen to the guitar die away, the drums playing over held bass and strings at 0:14 and the gradual string build. The model takes over at 0:08 and uses no repeat signs in the excerpt.

## What listening caught

**A sound effect took over a song.** One opening consisted entirely of effects and rests for 19 bars. Closing the list of instruments before the effects and sampling again from the same meter draw gave [a different 133-bar piece](../data/research/listen/without-effects.mp3). The strings and piano move well together. I'd shorten the ending. I kept effects in the training data. They account for just 0.21% of its non-drum notes. [Audit and comparison](pretraining-research.md#why-was-there-so-much-hiss-on-one-recording)

I found two different problems by listening to [the guitar and brass trio](../data/research/listen/written-brass.mp3). The pulse is rigid, with 558 of 568 pitched attacks falling on a beat. This was unusual in [other generated pieces](pretraining-research.md#can-a-steady-part-drown-out-the-rhythm-of-the-ensemble). The trumpet adds a welcome change at 0:28, but a change of voice rarely brings back a recognizable line. In the first 64 bars, 44 of 844 validation songs moved an eight-attack line entirely to new instruments. I found zero such examples in ten development panels, each with the same 32 seeds. [Handoff test](data-augmentation.md#will-a-full-player-learn-to-hand-off-a-melody)

[Mineral](../data/research/listen/mineral.html) · [Three short string passages](../data/research/listen/return-echo-14.mp3) · [Piano figure with a different beat](../data/research/listen/return-echo-19.mp3)

**Mineral** is a selected Echo development take with a +4 bonus for following the plan. At 0:44 and 1:32 the strings share 20 upper notes at matching times. One C♯ becomes a D. I hear the arrangement changing much more readily than I hear the pitch substitution. The ensemble thins around 2:10, leaving space for the sax. In [Mosaic](../data/research/listen/mosaic.html), another qualifying return, the guitar sounds like it barely stops. The [line check](pretraining-research.md#does-a-recognizable-line-change-on-the-way-back) found changed pitches in 10 of 32 of these Echo pieces by bar 64 and 435 of 844 validation songs. The count alone cannot identify a good hook.

[Open Water](../data/research/listen/open-water.html) · [Full MP3](../data/research/listen/open-water.mp3) · [Three 28-second transitions](../data/research/listen/written-transitions.mp3)

**Open Water** is seed 7 of the 29M model pretrained with written-out histories. I especially liked the flute entering at 0:22 and the change when the drums drop away at 2:36. The guitar keeps picking and the other voices trade space. The acoustic part from bars 61–65 comes back exactly in bars 108–112. To me the second half would benefit from a shorter build and a clearer pause. In the transitions file, the second excerpt (seed 19) sounds crowded by percussion until the constant tambourine disappears. The third (42) goes from a wall of guitar to sustained strings. That piece reached all 89 planned bars and requested a continuation after 8,180 steps.

[Lanterns](../data/research/listen/lanterns.html) · [Last 45 seconds](../data/research/listen/lanterns-outro.mp3) · [Full MP3](../data/research/listen/lanterns.mp3)

**Lanterns** is my pick from the four dynamics samples. The guitar at 1:24 sounds out of place to me. The transition at 1:46 works much better. The drums drop out and the low clarinet leads into strings that keep climbing until the final plucked figure. [Another take from the same model](../data/research/listen/guitar-saturation.mp3) repeats the same five guitar pitches 56 times in 20 seconds. Nine of those ten bars play individual notes instead of calling up an earlier guitar part. Counting repeat signs alone misses this problem.

[Overcast](../data/research/listen/overcast.html) · [34-second transition](../data/research/listen/overcast-change.mp3) · [Full MP3](../data/research/listen/overcast.mp3)

**Overcast** is a complete, unprompted song from the 29M model that decides the number of pitches in each chord before playing it. The intro trades distorted guitar for a bright high lead. I wanted the strings to move on sooner. At 2:05 the returning guitar makes the long wait almost worth it. The last bass figure feels disconnected. Charging the model for its chord-size choices raised validation cost by 0.063 bits per note.

[Download five model samples with MIDI](../data/research/listen/five-songs.zip) · [Night Bus](../data/research/listen/night-bus.html) · [MP3](../data/research/listen/night-bus.mp3)

**Night Bus** is Echo, seed 42. Around 1:40 the texture thins to a sparse bass figure and short pulses. At 2:10 the trumpet and guitars have room to come back. In a separate validation check Echo's suggestions helped the specific notes they covered, but the cost of the other decisions rose by more. I like this take more than I like the evidence for adopting that architecture.

[Four new 66M excerpts in 58 seconds](../data/research/listen/winter-select.mp3) · [Counterstep](../data/research/listen/counterstep.html) · [Glasshouse](../data/research/listen/glasshouse.html)

* **Counterstep**, the second excerpt, opens with four seconds of silence. The sax leaves room for a piano figure around 0:21. I like how the last few seconds pull back to a small choir. This is the plain 66M model, seed 71005.
* **Glasshouse** is 85 bars from Echo, seed 7. The keyboard figure stays around long enough that I wanted a change earlier. At 1:23 the guitar and viola finally get more space. Compare bars 13 and 29 in the player to hear how much of the earlier texture comes back.

[Hear the separate arranger with the 66M player](../data/research/listen/arranger-42.html). At 1:06 the horns drop out, exposing the guitar's offbeat pulse. That contrast works. In the last section I hear the same eight bars too many times. The arranger can schedule instruments and reuse without hearing any notes. It slightly improved 29M's prediction cost and slightly worsened 66M's.

[Hear the trio](../data/research/listen/twentythree.html) · [Isolate the bassoon](../data/research/listen/bassoon-feedback.mp3) · [Quarter speed](../data/research/listen/bassoon-slow.mp3)

At 0:48 the trio produces a harsh burst. The bassoon plays **27 pitches at once, then 29**. At the end of the bar the decoding rules remove several ways to stop, and the next attack appears to imitate the first. I kept one pitch at the first attack and regenerated the second with the same random draws. It shrank to three pitches. Across 64 paired draws, the second attack had eight or more pitches 58 times before the edit and zero times after. This is a local finding from one generated passage. It motivated an experiment where the player chooses how many simultaneous pitches to play before choosing them.

[Hear the guitar and strings](../data/research/listen/e11-electric.mp3). The kick repeats the same rhythm for 34 bars. The median longest repeating drum rhythm in validation pieces with drums is 31 bars. A blanket penalty on long drum patterns would suppress a common musical device. I listen for changes in the other parts over that pulse.

[Hear a piano get stuck](../data/research/listen/solo.html). In the final 25 bars it retrieves 24 earlier parts verbatim. Compare [a bass edit that changes the sax](../data/research/listen/ex-sax.mp3), [a return cue restored over a passage](../data/research/listen/d-seven-rewrite.mp3) and [a held note changing the flute](../data/research/listen/e7-note-1980.mp3). These examples illustrate specific interventions. They were selected by ear and by inspecting the scores.

[Full research log and commands](pretraining-research.md) · [Loss curves](experiments.html) · [Activation experiments](inside-the-transformer.html) · [Listening room](../data/research/listen/index.html)

Audio and players use local experiment files. The renderer uses 120 bpm because this tokenizer discards tempo.


## Can a small classifier filter weak arrangements?

**Keep the files.** I reviewed 150 MIDI scores, including 50 full performances and 100 pairs of four-second excerpts. I marked 23 bad, 52 borderline and 75 keep. Borderline counted as negative. The 60 shallow trees fitted to 110 labeled songs had 0.652 out-of-fold ROC AUC. On the 40 reserved songs it fell to 0.526. The top ten contained just one of the five bad examples. A score threshold of 0.50 missed every positive and flagged one song I kept.

The false flag was [Q119](../data/research/quality/auditions/Q119.mp3), in which the fast keyboard figure and low strings ease into a lighter passage. Two of the five misses were missing parts. The other three involved balance and texture. The 38 symbolic features describe a whole file. They can miss a localized gap, and they cannot hear the way a SoundFont makes one instrument overpower another. These hypotheses need a separate test. One listener, five held-out positives and the switch to short excerpts make the estimate uncertain.

If we revisit this, label *which passage* is defective. Let a listener distinguish missing tracks from balance problems. Pair local note and loudness measurements with those same passages, and check future changes on new songs. Keep the existing 40 frozen as the first result.

[Review the recordings](quality/review.html) · [Scores, intervals and false flags](quality/README.md) · [Labels](quality/labels.csv)

## Which MIDI outliers matter for pretraining?

I scanned 449,852 archive entries, measured raw events in 446,618 and replayed all 77,119 selected training songs through the actual Score encoder. Nineteen training files had a raw read failure but still produced verifiable Score sequences.

- **Measure what the model sees.** Of 593 songs with at least 100 program messages, 246 never switch instruments between played notes. The song with 3,116 messages only uses six ordinary pitched programs. The narrower check for frequent changes across families and fragmented parts found 43 songs, or 0.062% of prediction targets.
- **Check what disappears.** The current first-note rule discarded the longer note in 99.85% of duration disagreements. Choosing an observed, louder alternative only when it introduces no new overlap changed 1.91 million notes and reduced target count by 0.020% in a full offline replay. The [delay example](quality/midi/cases.html#delay) shows why the louder choice still needs a listening test. The renderer used for the 150-song panel barely responded to velocity in the level checks. Revisit balance judgments with a velocity-sensitive playback path.
- **Keep the four-step grid as a baseline.** Twelve steps recovered 0.96% more notes for 4.71% more targets in a 2,048-song sample. It cannot separate simultaneous layers already at identical ticks.
- **Use loss as a diagnostic.** In 378 matched comparisons with the frozen Clean model, repeated setup messages showed no clear extra cost. Rapid switches with fragmented parts averaged +0.48 bits per target. The gap per performed note was uncertain. In 41 of 42 such pairs the model found [instrument choice within a bar](quality/midi/program_loss.csv) harder, averaging 2.19 versus 0.49 bits per choice. Songs with major pitch exclusions were easier to predict on average. Missing music never reaches the loss.

The [review queue](quality/midi/review.csv) covers 1,513 songs and 2.20% of targets. I left the training set and encoder unchanged. Compare duplicate policies at a fixed training budget before dropping songs.

[Full audit](quality/midi/README.md) · [Threshold explorer](quality/midi/explore.html) · [Reproduction steps](quality/midi/methods.md)

## What changed with classical scores?

I pretrained a fresh 29M model on 1,537 written scores. The [data and training report](classical.md) explains the finer grid, individual players and test set. The model learned to use earlier music more effectively. Deciding where to end a phrase remains difficult.

I replayed bars 65–68 from 48 validation pieces under several memory conditions at each checkpoint. I withheld earlier attention keys and values in one pass, leaving the last 16 bars, original note positions, instrument list and explicit memory inputs intact. Then I removed the older information available through the bar summaries and part references in stages. The experiment covered 3,106 target notes.

| What the model could no longer read | Step 1,000 | Step 3,250 |
|---|---:|---:|
| Attention to music before the last 32 bars | +0.007 | +0.030 |
| Attention to music before the last 16 bars | +0.020 | +0.084 |
| Same 16-bar limit plus older bar summaries | +0.054 | +0.154 |
| Same limit plus older summaries and exact part lookups | +0.184 | +0.268 |

Values are the change in bits per sounding note, averaged across pieces. Each row is a separate comparison against the intact model. The rows overlap, so adding them would double count the effect. The [early measurements](../data/research/classical/early/evaluation/history.json) and [selected checkpoint measurements](../data/research/classical/final/evaluation/history.json) include per-piece results.

Giving each of the 19 related-work groups equal weight, the cost of withholding older attention rose by 0.073 bits per note. The paired 95% bootstrap interval was 0.030 to 0.122 across groups. The clearest use of that memory was a reference to a specific older part. Only 14 pieces had such targets, covering 92 reference decisions. The intervention shows that distant context helps predict the actual continuation. A model can still fail to bring back a theme when composing on its own.

I also heard a burst around 2:03 in [one unprompted vocal piece](../data/research/classical/free/sample-42.mp3). The predicted voice produced 20 pitches at one onset. In the 131,135 untransposed voice notes in training, the largest simultaneous attack in any single vocal part had just two pitches. Removing source scores would miss this failure. The [optional sampler](../experiments/classical_limits.py) learns pitch and simultaneous-attack limits from training pieces alone. The raw generations and all loss measurements use the unrestricted model.

The [before-and-after audio](../data/research/classical/meter/sample-42-comparison.mp3) demonstrates the more useful correction. In a shortened 5/8 bar the model strongly favored the next eighth note beyond the bar line. Conditioning the next position on legal ticks made it likely to stack notes instead. Accounting for the discarded probability when deciding whether to write another note prevented the burst. The other three unprompted seeds were unchanged. [Details and replay commands](classical.md#why-one-vocal-part-turned-into-a-cluster).

The next structural problem is spontaneous recurrence. In the 48-bar generations, smaller leaps and improved scale fit came with fewer returns of a recognizable eight-note pattern. Only 14 of 2,671 eligible sequences matched one from at least eight bars earlier, compared with 2,003 of 19,384 in validation openings. I would test an explicit decision about when to return to a section before increasing model size. This comparison detects exact rhythmic and interval repeats and misses many musical variations.

### Does more classical pretraining help?

The [full validation curve](../data/research/classical/score-v1/loss.csv) fell from 5.303 bits per note at step 1,000 to 3.615 at step 3,250. All three source collections improved. Across the 16 paired 48-bar seeds, 13 produced a smaller share of leaps over a fifth and 14 improved local scale fit. Gains slowed toward the end. Step 3,000 scored 3.644 and step 3,500 scored 3.620. The small final increase after step 3,250 is one observation. We have no measurements past step 3,500.

I [recounted patterns of several lengths](../data/research/classical/return-lengths.json) in the same part at least eight bars apart. These percentages pool eligible runs across the 48-bar examples and require the same relative pitches and timing.

| Pattern length | Step 1,000 | Step 3,250 | Validation openings |
|---|---:|---:|---:|
| 4 notes | 4.65% | 2.61% | 16.20% |
| 6 notes | 2.92% | 0.60% | 12.36% |
| 8 notes | 2.06% | 0.52% | 10.33% |

Seed 111 accounted for 25 of the 33 early eight-note matches. As a sensitivity check, leaving it out of both checkpoints gives 8/1,525 (0.52%) early and 14/2,592 (0.54%) later. Ignoring rhythm also leaves eight-note returns scarce. With few independent pieces and overlapping patterns, the comparison shows a persistent gap to the scores. It cannot establish that more updates hurt structure.

### Does the classical model need a different loss?

**Keep next-event cross-entropy and test an extra prediction at the start of each bar.** Before seeing that bar’s notes, can the model predict whether a familiar phrase will return at the same pitch or at a different pitch? The two outcomes can coexist in different parts. The score supplies the labels during pretraining. The player would receive no future notes or labels as input.

I rescored the same 227,273 sounding notes in 81 validation movements at [step 1,000](../data/research/classical/loss-audit-1000.json) and [step 3,250](../data/research/classical/loss-audit-3250.json). Pitch, onset, duration and velocity accounted for 88.3% of the improvement and 87.1% of the remaining loss. The binary decision to reuse a whole part from at least eight bars back improved from 0.200 to 0.189 bits per part. It accounted for 1.30% of total loss at step 3,250. This is one component of the reference prediction, which also has to select a particular bar. Earlier music can help predict every field.

Given the actual score so far and the current instrument, the selected model assigned an average probability of 11.72% to such a distant copy. The score used one in 6,382 of 56,668 decisions (11.26%). Restricting the model to legal references and sampling at temperature 0.95 brought its mean probability to 9.77%. These averages describe predictions with the real history supplied. They do not measure whether the model can set up its own return.

The [48-bar comparison](../data/research/classical/returns-vs-references.json) found a qualifying return in 2 of 16 generations at step 3,250 and 52 of 66 validation openings. All 14 generated matches belonged to just two stretches. Thirteen used distant whole-part copies for every note. In the scores, 972 of 2,003 matches did so. For 190 matches the earlier pattern occurred only at a different pitch. A blanket bonus for exact copying misses those examples. This test recognizes eight successive single notes with matching intervals and onset spacings in the same part at least eight bars apart. It misses looser variations.

The [training set count](../data/research/classical/target-support.json) merged overlapping matches in each part and required the source to finish before the predicted bar in the same context window. Of 197,310 bars with eligible history, 21,079 began at least one such return. A shifted return began in 6,811 bars across 246 work groups. These counts establish that there are examples to learn from. A matched pretraining run would still need to demonstrate more varied returns in generated music without introducing short loops or degrading held-out note prediction.

### Can the player anticipate a theme?

The [frozen-state study](classical-motif-probe.md) found a modest signal before the first note. Adding the final bar-start state to simple musical cues raised within-movement AUC from 0.618 to 0.654. Predicting which earlier bar supplied the return was harder. A contrastive readout plus a distance prior averaged 12.1% top-choice accuracy over five seeds, close to the 11.6% distance baseline.

Matching the previous two bars by pitch class recovered the source 67% of the time after a recent return and 20% without one. Only 5,904 of the 21,079 training examples fell in the second group. I'd test a small bar-start timing loss first and report those cases separately. A player that follows a repeat well may still struggle to initiate one.

### Does teaching return timing change the music?

The [paired pretraining study](classical-motif-training.md) kept next-event cross-entropy and added a 513-parameter bar-start readout. Both runs chose step 3,250. Test loss was essentially tied at 3.08715 bits per note for the baseline and 3.08740 for the motif model. The first 64 paired generations contained qualifying returns in seven baseline pieces and ten motif pieces. The difference was uncertain.

I nudged the final state along the learned return direction while holding the first instrument fixed. On validation bars with a recent cue, the chance of reusing an older part rose from 28.5% to 33.2%. Without one it rose from 0.95% to 1.48%. The model ranked likely returns above unlikely ones in written music, yet on its own 48-bar generations it forecast a return at 4.16% of eligible bars and produced one at only 0.86%.

[Hear the 25-second comparison](../data/research/classical/motif-audio/return-119.mp3) or [compare the two models blind](../data/research/classical/motif-study.html). The same eight-bar passage came back with all 184 notes intact. Four detected return bars were one literal replay. I would track exact replays separately from a melody returning over new accompaniment.

**Keep next-event cross-entropy as the default.** The [replication](classical-motif-training.md#what-changed-with-a-second-training-seed) used new training and sampling seeds. The baseline produced returns in 11/64 pieces and the motif model in 10/64. The four-bar similarity result also reversed. In both runs, forecasting returns began to get worse well before note prediction stopped improving. I would next test a direct decision about which earlier phrase to revisit, with a separate score for bringing back the melody over new accompaniment.

### Would a reward for theme returns help?

I [simulated selection](../data/research/classical/reranking.py) on 256 saved 48-bar generations. Within each of four checkpoints, I averaged over every way to draw eight distinct pieces and pick the one with the most bars starting a detected return, breaking ties uniformly. The [results](../data/research/classical/reranking.json) weight each checkpoint equally. The pieces had different openings and instrumentation. This measures how easily we can select for a statistic. It cannot establish listener preference or control over a given opening.

| 48-bar measure | Random | Best of eight | 66 validation openings |
|---|---:|---:|---:|
| At least one detected return | 14.8% | 73.9% | 78.8% |
| At least four consecutive bars replayed exactly | 4.3% | 23.2% | 21.2% |
| Share of return starts inside exact replays of two or more bars | 39.3% | 41.2% | 16.9% |
| Four-bar similarity gain over shuffled order | 0.0052 | 0.0207 | 0.0506 |

Literal reprises occur in the scores too. Selecting for return count nearly matches their frequency of pieces with a return, yet the selected pieces still rely much more on exact replay. The third row pools return starts across pieces.

The [DOC story generator](https://aclanthology.org/2023.acl-long.190/) conditions writing on a detailed outline. Our next pretraining test should let the player attend to a chosen earlier phrase. With the same opening, compare the actual source from the score, a random earlier source, no source and the model's choice. Only the diagnostic gets to know the correct source in advance. Compare continuations blind. If a reliable reward emerges, [next-chapter planning research](https://arxiv.org/abs/2503.22828) suggests a later experiment with a frozen player and reinforcement learning for the planner alone.
