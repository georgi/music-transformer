# Whole-song pretraining experiments

[What we learned](learnings.md) · [Compare training and generation](experiments.html) · [Explore the recorded activations](inside-the-transformer.html) · [Earlier architecture](architecture.md) · [Music and repetition research](song-structure.md)

The objective is a complete, unprompted MIDI arrangement that can change sections, revisit material and end. All model weights start from random initialization. The decoder studies use frozen weights. No instruction tuning or fine-tuning is involved.

## Experimental design

Lakh Clean contains 14,827 training, 844 validation and 273 test songs in this split. The original REMI cache stays unchanged. All new runs predict discrete scores at four positions per beat. Tempo is absent, so renders use the tokenizer's default 120 bpm.

| Run | Training representation | Training schedule |
| --- | --- | --- |
| Compound v2 | Original order, possible duplicate notes | Reference, 22,000 updates |
| Unique | First note per bar, onset, program and pitch | Same two stages as v2 |
| Ordered | Same notes as Unique, sorted by program and pitch at each onset | Same two stages as v2 |
| Score | Generated length and palette, then instrument parts inside each bar, with backward references | Separate cosine schedule, eight windows per update |
| Outline | Same score model with a predicted bar-by-bar plan before the first note | Matched to Score |
| Vertical | Score plus exact sounding pitch classes for the next pitch decision | Matched to Score |
| Binding | Outline plus a learned choice to use the planned part for this instrument | Matched to Outline |
| Passage | Choose a source for the next four bars immediately before playing them | Same music and number of rows as Score, compare to Binding |
| Echo | Binding plus the ability to consult individual old notes while writing a variation | Matched to Binding |
| Onsets | Score with a predicted number of pitches at each written onset | Matched to Score |
| Dynamics | Change selected instruments' velocity by a bin on alternate visits | Matched to Score |
| Expanded | Spell out selected references as extra context on alternate visits | Same labels as Score, more input rows |
| Reprise | Choose a previous attack pattern while writing the expression again | Same music and number of rows as Score |
| Forecast | Predict the current, second, fourth and eighth bars as an extra training task | Same scored targets, additional training loss |
| Profile | Score with two joint predictions for the amount of reuse, tracked as the music plays | Matched to Score |
| Scale | Score with 12 layers of width 640 | Same 11,000 updates with more compute |
| Long | Same 66M player as Scale | Cosine schedule stretched to 22,000 updates |
| Large | Score with 16 layers of width 768 | 11,000 updates, same sample order as Scale |
| Handoff | Score, transfer a recurring melody to another instrument from the ensemble or a new soloist | Alternate visits to eligible training windows |
| Arranger | A second, smaller transformer pretrained only on the song's sequence of instrument and reuse choices | Same examples and exposure as Score. Its loss covers part of the score |

The first three runs have 28,683,091 parameters, seed 37, 8,192 events per window, four windows per update and two per microbatch. The first 11,000 updates have a 300-update warmup, a peak learning rate of 0.0003 and cosine decay to 0.00003. The second stage ramps to 0.0001 over 200 updates and decays to 0.00001. A100 and L4 arithmetic may differ. The two cleaned views have identical song boundaries and 16,922 training windows each. The 11,000-step score experiments use the first schedule with twice the effective batch size.

We report validation loss as **total negative log likelihood in bits divided by sounding notes**. This includes non-note events. The score model also pays for its plan and every reference. Normalization discards note multiplicity, and the ordering and factorization change the prediction task. Compare the rate on the common cleaned view, the behavior of generated pieces and actual listening impressions together.

### Selection before testing

We choose the checkpoint with the lowest full validation loss within each run. We compare development seeds across runs and listen to the same four separate listening seeds. The primary musical question is whether material comes back after contrast within the first 32 bars. The 64-bar check tests longer structure. We also check short loops, endings, activity, late entrances, density, instrumentation, harmonic repetition and overlap with training. The validation songs provide context for interpreting each measure. A heavy-handed decoder could make every song repeat on schedule, so maximizing the return rate alone would reward the wrong behavior.

We freeze the shortlisted weights and sampling settings before opening the confirmation panel. Each confirmation seed generates one unprompted piece per treatment. We count failures and keep the raw output, even for an empty or unfinished song. Only after selection do we evaluate test-set likelihood and exact overlap. The listening examples can illustrate mechanisms or failure cases, and are separate from estimating their frequency.

### What the data audit found

* Of 78,161,683 training notes, 2,528,968 repeat an instrument and pitch at the same onset. Of those, 1,562,675 match all fields. The longest run had 48 identical consecutive notes.
* The cleaned training views retain 75,632,715 notes. Keeping the first occurrence can discard different velocities and durations in layered unisons. The original cache remains available for comparison.
* Artist and title grouping misses aliases and covers. An independent scan found 16 of 844 validation songs with an exact eight-bar pitched passage also in training. In 8 of those 16, every eligible eight-bar window matched. The stricter comparison reports the remaining 828 separately. The scan requires matching meter, onset, program and pitch, at least four pitched notes per bar on average, and pitched material in at least six of the eight bars. It ignores velocity, duration and percussion. A negative result cannot rule out rearrangements or transposition.

### What goes into a score

A score starts with a length, followed by a sorted list of available programs. Each bar starts with a meter. Each active instrument chooses to play a new part or refer to its own earlier part, up to 128 bars back. A reference is legal only within the same meter. A new part is a sequence of notes ordered by onset and pitch, with velocity and duration. Rests remain explicit.

For example, the model can bring back the drums from four bars ago, the bass from sixteen bars ago and write a different lead line. It predicts the reference choices itself. At inference, the dictionary contains only material already generated for that song.

The training encoder chooses a reference only for an exact match of the entire part, including dynamics and duration. Repeated references point to the most recent occurrence. An internal link resolves the original part. A small nonlinear encoder pools its note embeddings and makes that summary available on a subsequent reference. An open part cannot read its own future notes. The incremental decoder and full causal replay are tested against each other.

| Measured quantity | Training | Validation |
| --- | ---: | ---: |
| Cleaned notes | 75,632,715 | 4,309,553 |
| Notes represented by references | 37,922,231 | 2,270,314 |
| Chronological rows before boundaries | 78,959,241 | 4,494,565 |
| Score rows including boundaries and plans | 47,203,437 | 2,587,594 |
| Median score rows per song | 2,755 | 2,786 |
| Songs fitting one window | 96.86% | 98.22% |

These counts come from reconstructing **every cleaned training and validation song** from its first five predicted columns. Scores longer than 256 bars or the event budget split at bar boundaries and redeclare their palettes. Ninety-one training windows consist entirely of rests. The loss loop skips these windows, retaining silence within musical windows. Every sounding note still counts, including expanded references.

### Can the model decide where a theme returns before it writes the notes?

[Whole-Song Hierarchical Generation](https://arxiv.org/pdf/2405.09901) develops music in stages, starting with form and working toward an arrangement. Our experiment tests a smaller change in a single causal model. After the declarations, the transformer writes a line for every planned bar, then writes the music. Each line contains four predictions.

1. A lag to the most similar earlier bar, or a fresh start. Matching uses the Jaccard similarity of melodic onset, instrument and pitch triples. A match needs at least 0.60, the same meter and a distance of at most 128 bars. Equal matches use the most recent occurrence.
2. A coarse pitch-class summary weighted by duration, beat strength and bass. The third may suggest major, minor or an open sound. There is also a label for bars with no melodic attacks.
3. The number of instruments, capped at seven.
4. A note-count range, from silence through 97 or more attacks.

The outline is paid for in the likelihood. A learned projection supplies the matching line to every detail event in that bar. Each line can attend to its predecessors. The projection is disabled during outline prediction. The sampler generates the outline from scratch and can depart from its own plan. Measuring those departures helps separate planning from execution.

In the training set, 580,178 of 1,663,263 bars have a closest match at least eight bars earlier. **34.9% of bars** have this signal even after removing drums from the comparison. That does not imply a section change. A sustained four-bar return has a stricter definition. Adding the outline increases the median to 2,862 events and preserves single-window coverage of 14,339 of 14,827 training songs. All cleaned notes survived another full round trip.

### Which instructions actually change a performance?

[MELONS](https://arxiv.org/pdf/2110.05020) models structural relationships between bars. [Yin-Yang](https://arxiv.org/pdf/2501.17759) tackles variation across phrases and discusses the risk of rewarding repetitive music. We measure both a musical outcome and whether it happens where the model asked for it.

* **Plan.** Read the generated outline alone. A four-bar passage needs three links with the same lag of eight bars or more. An intervening four-bar group must have at least three pitched labels and at most one label descended from either outer group. Keep the first qualifying return per song.
* **Execution.** At those exact locations, require at least three pitched bars per outer group and a mean Jaccard similarity of 0.65 across the aligned pairs. In validation, 603 of 844 songs have such a plan in the first 64 bars and 497 realize it. The separate sustained-return test also checks the contrast in the actual music and can find unplanned returns.

In 64 validation songs, we changed one instruction before the first pitched part of a returning bar. A different part of the same instrument and meter was available at least eight bars back. We held the rest of the outline and all previously played music fixed. Preference is the probability of choosing the original part minus the probability of the alternate. At 1,000, 4,000 and 7,000 updates, redirecting the instruction reduced this margin by 1.2, 4.7 and 9.5 percentage points. At 7,000 steps changing only the direct projection reduced it by 9.1 points. Changing only the token seen by attention reduced it by 0.2 points. See [the individual interventions](inside-the-transformer.html#guide).

On generated songs we added four to the logit of the planned part if the plan referred back at least eight bars. Resolve any intervening replays to the most recent legal name for that part. The plan stays identical within each pair. The table counts songs out of 32 development seeds, except for the conditional execution column.

| Steps | Decoder | Planned return realized by bar 64 | Sustained by bar 32 | Sustained by bar 64 | Short loops | Longer loops |
|---:|---|---:|---:|---:|---:|---:|
| 4,000 | Base | 0/19 | 0 | 0 | 3.0% | <1% |
| 4,000 | Distant plan +4 | 4/19 | 4 | 12 | 2.6% | <1% |
| 7,000 | Base | 0/14 | 1 | 3 | 1.3% | 0% |
| 7,000 | Distant plan +4 | 8/14 | 6 | 14 | 1.2% | 2.4% |
| 11,000 | Base | 0/22 | 0 | 2 | 1.9% | 0.3% |
| 11,000 | Distant plan +3 | 6/22 | 5 | 17 | 0.4% | 2.5% |
| 11,000 | Distant plan +4 | 10/22 | 5 | 18 | 0.8% | 2.7% |

At 7,000 steps this improved the 64-bar sustained-return rate by 34.4 percentage points (paired bootstrap interval 18.8 to 50.0). Chroma coordination dropped by 0.018 (interval −0.032 to −0.006 across the 29 comparable pairs). [Hear a matched example](../data/research/listen/index.html#return) where the piano and bass return without the strings. These are exploratory decoder settings on one training seed.

At 11,000 steps the stronger cue brought the 64-bar rate up by 50 percentage points (paired 95% interval 31.3–68.8). All 32 generations finished, compared with 26 at baseline. The trade-off persisted. Pitch-class coordination between simultaneous instruments fell by 0.021 (interval −0.036 to −0.009). Both the plan and the treatment are generated without reference to a real song.

On the 844 validation songs, independently evaluated in FP32, Score used 1.6970 bits per note. Outline used 1.7865. Predicting the outline cost 0.1283 bits per note and reduced the cost of the other events by 0.0388. That leaves a net increase of 0.0895. The remaining events include instrument declarations and part choices. The [held-out comparison](experiments.html#likelihood) breaks down total cost by event on the stricter set.

[The second time around](../data/research/listen/solo.html) is a selected 72-bar example. Bar 12 brings back the piano figure from bar 4. In the last 25 bars the score makes 24 exact references to earlier parts. The similarity map reveals the repeating 16-bar block. This illustrates both the appeal of a recognizable phrase and the risk of following a plan too literally.

#### Inside a return

We redirect one planned destination to a different available part at least eight bars away, keeping the recorded notes and instrument fixed. Preference is the probability of choosing the original part minus the probability of choosing the alternative. The [routing view](inside-the-transformer.html#route) shows the first 64 validation songs used to rank components and the other 64 used for estimation.

For the final Outline checkpoint, mean preference fell from 42.29 to 25.90 percentage points. Restoring just the output of the first feed-forward block at the query raised it to 39.52 points. The recovery was 13.62 points (95% interval 9.61–18.21). Every previous key and value stayed on the changed trajectory. This isolates an effect on this decision, conditional on the entire earlier history.

We also recorded the 1,536 gated activations immediately before the first block’s output projection. For discovery we integrated gradients of preference over a straight line between the two activation vectors, using 16-point Gauss–Legendre quadrature. The maximum difference between the summed contributions and the full change was 0.000002 in probability units. The [channel comparison](inside-the-transformer.html#channels) shows actual replacements on the second half of songs. Restoring the top 32 channels recovered 3.10 points, against 0.36 for a random group. Selecting the largest activation changes recovered 3.06. The top 128 recovered 6.75. These results suggest distributed computation and offer little reason to prefer gradient ranking over the simpler magnitude rule here. Selection of the layer and these follow-up tests share a validation panel.

#### Hearing the intervention

We replay a generated prefix and verify the continuation with the same random draws. Replace short-distance repeat cues by requests for new material, leaving the rest of the outline unchanged. A shadow pass sees the original plan and the exact notes the altered model has played so far. We can replace the outline projection or a single layer’s output at each generation step.

Eighteen of the 32 development seeds at step 11,000 had a qualifying four-bar passage. Removing the cues took the mean number of instrument recalls from 2.67 to 0.78. The altered version shared 24% of its pitched attacks with the original by Jaccard similarity. Restoring the outline projection brought this to 61%, and restoring only the first feed-forward block brought it to 46%. [Listen to one full recovery](../data/research/listen/d-seven-rewrite.mp3) at step 7,000 or [inspect the trajectories](inside-the-transformer.html#rewrite). These four-bar comparisons use short-distance cues and a different set of songs from the long-distance redirection test.

### Can the model learn the choice?

The [Pointer Sentinel Mixture Model](https://arxiv.org/pdf/1609.07843) combines a fixed vocabulary with a distribution over earlier occurrences. We test two distinct approaches to choosing instrument parts in the score grammar.

* `--pointer` adds a query–key score to each earlier occurrence of the chosen instrument. The key comes from the transformer's state after the last event of that part. The query already knows the instrument. A part can be named only by its latest occurrence in the same meter.
* `--outline --binding` adds one learned action to follow the current bar's instruction. A deterministic lookup resolves earlier references to the original part and finds its latest legal occurrence. If the instrument or meter does not match, this action is unavailable. Otherwise, add its unnormalized probability mass to the ordinary lag's mass before softmax. This can follow a cue at a rare distance without learning a separate weight for every distance. The network still decides whether to write a new part or retrieve an old one.

Both use the same event labels and likelihood as the corresponding controls. The tests compare teacher forcing, truncated prefixes, one-event decoding and replay. Version checks prevent silently using weights under a different implementation.

#### Learning when to follow the plan

The code decides where the additional action points. The network learns how much probability it deserves. We keep the entire transformer state fixed and move only the action to a different legal destination. The normalizer stays the same. The change in probability at either destination gives the mass carried by that action alone. As a consistency check the two changes have to cancel and the probability of writing a new part must stay unchanged.

We tested one eligible choice per validation song. In 36 of the first 64, the recording used the planned part. On each trial we score the probability of that part against the binary outcome, so a lower mean squared error (Brier score) is better.

| Updates | Full validation bits per note, Outline → Binding | Probability of the planned part, Outline → Binding | Learned action when used / declined | Brier score, Outline → Binding |
|---:|---:|---:|---:|---:|
| 1,000 | 3.759 → 3.701 | 22.0% → 59.3% | 76.3% / 36.6% | 0.290 → 0.147 |
| 4,000 | 2.110 → 2.068 | 38.5% → 61.6% | 81.3% / 30.7% | 0.206 → 0.130 |
| 7,000 | 1.868 → 1.833 | 47.5% → 62.0% | 78.3% / 30.7% | 0.145 → 0.115 |
| 10,000 | 1.796 → 1.767 | 50.3% → 60.5% | 76.0% / 27.0% | 0.157 → 0.110 |
| 11,000, 128 songs | 1.786 → 1.757 | 46.9% → 59.5% | 77.4% / 26.4% | 0.148 → 0.107 |

At 11,000 steps the paired Brier difference on 128 songs was −0.0409 [−0.0795, −0.0046], with 71 observed uses. The action alone ranked 91.3% of positive–negative pairs correctly. Both models saw a plan extracted from the piece. With full-precision scoring on all 828 validation songs outside the overlap set, Binding improved 712 songs and saved 0.02995 bits per note [0.02783, 0.03211]. The saving included 0.01906 from arrangement and 0.01089 from playing. Distant pitched references alone saved 0.01270 [0.01142, 0.01403]. Adding the choice pays for some of the cost of the outline. The flat Score model still uses fewer bits for the overall song.

The change in Brier score was −0.143 at 1,000 steps (paired 95% interval −0.241 to −0.046) and −0.075 at 4,000 steps [−0.151, −0.002]. The added action distinguished recorded matches from declines in 85.7% and 90.5% of positive–negative pairs, counting ties at half weight. It still received substantial probability when the performer declined. The validation outline comes from the full song. Only free generation can tell us whether the model's own instructions help.

By step 7,000 the outline-only model had narrowed the difference in Brier score to −0.030 [−0.085, 0.023]. The learned action still ranked 90.7% of the pairs correctly. [Hear the openings](../data/research/listen/f7-entrances.mp3)

In two unprompted examples from step 4,000, [seed 19](../data/research/listen/f4-plan-8.mp3) points bars 26–28 eight measures back. The piano repeats two of those bars verbatim and the ensemble keeps a similar groove. In [seed 123](../data/research/listen/f4-plan-24.mp3), bars 48–50 point to 24–26. The guitar rhythm changes and none of the pitched parts repeats verbatim. Each clip presents the original three bars followed by the attempted return. The pitched attack overlaps were 37.5% and 7.5% respectively, averaging the three aligned pairs.

```bash
python -m experiments.guide_gate --control data/research/outline/guide-01000.json \
  --binding data/research/binding/guide-01000.json \
  --out data/research/binding/gate-01000.json
```

#### Do the instructions work in the model's own compositions?

The final Outline and Binding players each generated 32 development pieces at temperature 0.95. We repeated the run with a +4 logit bonus for using a planned part at least eight bars back. Each model generated its own plan. Within a model the two settings produced identical plans, verified bar by bar.

| Model and decoder | First eligible planned passage realized by bar 64 | Sustained return anywhere by 64 | Ends with EOS | Follows plan per eligible part |
|---|---:|---:|---:|---:|
| Outline | 0/22 | 2/32 | 26/32 | 7.9% |
| Binding | 1/18 | 6/32 | 27/32 | 29.3% |
| Outline +4 | 10/22 | 18/32 | 32/32 | 86.1% |
| Binding +4 | 14/18 | 18/32 | 31/32 | 99.4% |

The change in unassisted sustained returns was +12.5 percentage points, with a paired 95% interval of −3.1 to +28.1. In the last column the same pitched instrument must be present in both bars and the plan must point at least eight bars back. The measured rate in validation was 69.0%. The planning algorithm itself favors similar music when deriving recorded plans. Even with that advantage, the recorded musicians varied their performances much more often than Binding +4. No generated piece here matched four consecutive pitched bars of training music in the exact-match screen.

The bonus also changed what came next. With the original unassisted histories, adding +4 to just the current choice would raise average following probability from 29.8% to 83.2% over 3,397 decisions. On histories created under +4, removing the bonus at just the current choice still left 87.3% over 3,411 decisions. Measured probabilities matched the generation traces to within 0.000004.

We matched the plan, song seed, bar and instrument for **3,052 decisions across 26 songs**. With the bonus switched off at the measured step in both histories, the mean probability across songs was 29.0% versus 78.8%. The paired change was +49.9 points [39.9, 59.0]. The parts available to that instrument and other intervening choices could still differ. The comparison shows how strongly past decisions affect later probabilities. It cannot attribute the change to a particular earlier token.

[Hear one unassisted brass return](../data/research/listen/binding-brass.mp3) · [Compare the two guitar takes](../data/research/listen/binding-guitars.mp3). The takes agree through bar 19. At bar 20 one keeps the flourish, the other brings the guitar and bass back to bar 12.

```bash
python -m experiments.guide_sweep --weights data/research/binding/best.pt \
  --out data/research/binding/guide-sweep.json \
  data/research/binding/{development,phrase-11000}
```

#### Borrowing part of a phrase

The optional `--outline --echo` path lets the model write a new part while consulting an earlier performance of that instrument named in the plan. It suggests the next onset strictly after the last played attack. Once the onset is chosen it suggests the first remaining pitch there. Only when onset and pitch agree does it supply the original velocity and duration. Four separate learned adjustments can promote or suppress each suggestion. All start at zero. The lookup excludes drums and mismatched meters. It resolves earlier replays and leaves the score format unchanged.

Echo learned quickly at first but its full validation cost was already slightly higher than Binding's by step 3,000. Before evaluating the final checkpoint, separate the utility of the learned suggestions from the effect of pretraining the rest of the model alongside them. Use 128 validation pieces without exact eight-bar training overlap, with full scores that fit the outline model. Use the same scores for both models. For a third condition retain Echo's own hidden states and remove only the four direct adjustments at readout. Preserve each supplied preceding field and all earlier events.

The primary measurement is the change in total bits per sounding note when we remove the suggestion logits. Also split the difference between Echo and Binding into fields with suggestions and all remaining predictions. Within suggested fields, measure cost per field, probability assigned to the suggestion and how often the suggestion matched the recording. Separate planned lags of 1–7 from 8+ bars. This is a fixed-history diagnostic. The plan in a validation piece is extracted from the piece, and changes of readout omit any downstream effects of changed samples.

Echo and Binding both reached their lowest full training-time validation cost at 11,000 updates. On the 828 validation songs without exact eight-bar training overlap, Echo cost 1.76430 bits per note against 1.75589 for Binding. The increase was 0.00841 [0.00409, 0.01263]. Only 334 songs improved. The paired change in the planner's probability error on 128 songs was −0.0056 [−0.0226, +0.0103].

The readout experiment on 128 fixed songs (593,408 notes) explains how a module can help the model that learned it yet lose to a separately trained control.

| Bits per sounding note | Binding | Echo | Echo with direct suggestions removed |
|---|---:|---:|---:|
| Fields with a suggestion | 0.24143 | 0.22218 | 0.29378 |
| Everything else | 1.44334 | 1.47277 | 1.47277 |
| Total | 1.68477 | 1.69495 | 1.76655 |

Removing just the adjustments cost 0.07160 [0.05811, 0.08759] bits per note. The suggestions helped particularly on 34,523 pitch decisions with a distant source. In the recordings, 92.45% of these pitches matched the suggestion. Binding gave it 84.99% probability and Echo gave it 92.11%. Compared with Binding, the suggested fields saved 0.01925 [0.01514, 0.02408] overall, while the other predictions cost 0.02944 more [0.02395, 0.03535]. This identifies a tradeoff on these pieces, without establishing why the rest of the model learned less. See `experiments.echo_cost` and `data/research/echo/echo-cost.json`.

#### Does Echo change what comes back?

On the paired GPU rerun, Echo carried much more of a planned phrase into a **newly written** part. For a plan naming a bar at least eight bars back, we resolved the named instrument there and looked for the same pitch on the same tick. The fraction rose from 26.3% to 64.6%. Matching the velocity and duration as well rose from 11.2% to 34.4%. This excludes complete part references. We counted 20,595 eligible notes for Binding and 23,137 for Echo. Their plans and continuations differ. In the recordings the attack match rate was 84.4% on 307,316 notes, with the advantage of plans derived from those same performances.

| Model | Bonus for following a distant plan | Return by 32 | Return by 64 | Finished | At least one attack with 13+ pitches on one instrument |
|---|---:|---:|---:|---:|---:|
| Binding | 0 | 2 | 6 | 28 | 1 |
| Echo | 0 | 3 | 7 | 29 | 1 |
| Binding | 1.25 | 5 | 15 | 29 | 1 |
| Echo | 1.25 | 4 | 12 | 31 | 1 |
| Binding | 4 | 7 | 18 | 31 | 2 |
| Echo | 4 | 10 | 18 | 31 | 2 |

These are counts out of 32 unprompted songs per row. Use the paired outputs in `echo/checks/panels` throughout. The earlier CPU Binding run had one fewer clean ending. At +4, entire part references increasingly displace variation. Only 158 and 297 written notes respectively still qualified for the distant attack test. In the scan through bar 128 one Echo +4 song shared a 24-attack line with training music. Neither of the other Echo settings did. Each Binding setting had one such song. I would keep Echo as an example of a mechanism that helps phrase detail. The evidence for a more convincing large-scale form is weak.

### How much should each song repeat?

The base Score model underuses its part library. The mean fraction of pitched part choices that reuse earlier parts is 46.0% across validation songs and 12.6% across the 32 development generations. The distribution is broad. At the 10th and 90th percentiles real songs use 9.9% and 74.9% reuse. A fixed probability would miss that variation.

[Flexible Control in Symbolic Music Generation via Musical Metadata](https://arxiv.org/pdf/2409.07467) and [SymPAC](https://arxiv.org/pdf/2409.03055) study conditioning on musical descriptors. Our `--profile` experiment predicts a descriptor itself, before the instrument list. It records the fraction of pitched parts that refer one to seven bars back and the fraction that reach eight or more bars back. Each rate has a separate zero bin. Positive rates round up to tenths, giving 76 legal pairs. The model pays for that choice in its loss.

At each new instrument a two-layer network sees the two planned rates, the two rates so far, their differences and a count-based indicator of how much has been played. It adjusts the two groups of reference logits. Only past decisions contribute to the running totals. No target is supplied for unprompted generation, and no rule forces the score to match its predictions.

#### How strongly does the predicted rate affect a decision?

Profile completed 11,000 updates with all 441 logged training note counts equal to Score's. On [816 songs outside the broader overlap screen](../data/research/profile/wider-screen.json) Profile cost 1.72662 bits per sounding note versus 1.69712 for Score. The difference was +0.02950 [+0.02690, +0.03230]. The player accounted for +0.02406 and the arrangement for +0.00544.

On [64 recorded validation songs](../data/research/profile/profile.json) I replaced the initial rate bins and replayed the same notes, references and program choices. The starting bins were (20%, 30%] for nearby reuse and (0%, 10%] for distant reuse. I raised one range by 20 percentage points at a time. Each column measures the change in probability at a pitched choice where a reference at that distance was legal, averaged first within songs. The direct calculation keeps the initial transformer states. The transformer calculation keeps the original goal for the small network that adjusts the reference logits.

| Changed goal | Direct adjustment | Transformer alone | Both, paired 95% interval |
|---|---:|---:|---:|
| Nearby, +20 points | +2.95 | +0.44 | +3.47 [3.07, 3.85] |
| Distant, +20 points | +1.84 | +0.38 | +2.24 [2.02, 2.47] |

The player responds weakly to the goal. The direct adjustment carries most of that response. At a fixed goal of 20–30% for both distances and 100 pitched choices, changing the distant fraction so far from 0% to 60% lowered the distant adjustment from −1.75 to −2.43 bits of log odds. The sign of the feedback is useful. This fixed-history experiment cannot tell us whether a complete song converges to the target, since a sampled return also changes the next history.

[Switchback](../data/research/listen/switchback.html) · [MP3](../data/research/listen/switchback.mp3) · [MIDI](../data/research/profile/listening/sample-42.mid). In this 76-bar example, Profile chose (30%, 40%] nearby reuse and zero distant reuse. It played 33 nearby references in 204 pitched parts. Its one distant reference was the bass at bar 23 reaching back to bar 12. The square-wave lead leaves room for the guitar around 0:40, then comes back over a choir. In [a second draw](../data/research/listen/profile-19.mp3), the pan flute and piano sit almost alone around 0:26 and again at 4:22. I found the mass of strings in between too long. The voices and texture return even though neither part uses a repeat instruction in bars 132–137.

#### Why was there so much hiss on one recording?

[Compare both draws at 0:04 and 0:43](../data/research/listen/palette-comparison.mp3) at **low volume**. Each pair starts with 14 seconds of the original, which contains sudden loud bursts of noise. [Hear the full replacement](../data/research/listen/without-effects.mp3) · [MIDI](../data/research/profile/palette-7/sample-7.mid).

Profile's listening seed 7 played 616 of 1,185 non-drum attacks on General MIDI sound effects (zero-based programs 120–127). The first other instrument entered in bar 20. The [training scan](../data/research/effects-initial.json) found 107,363 such attacks out of 50,439,993 (0.213%). These sounds were present in 1,130 of 14,827 training songs, but only two songs had at least one effect and no other non-drum attack in the first 16 bars. None of 844 validation songs did. The count includes legitimate effects and ignores percussion. Empty openings alone never qualify.

I [verified exact reproduction](../data/research/profile/palette-7/branch.json) of the entire 133-bar original. In the other stream I closed the sorted instrument list before programs 120, 122, 124 and 127. The same nine earlier declarations, length and predicted reuse remained. I restored the random generator state just before the first meter choice. The rest was newly sampled. Muting effects on the original would have left the first 19 bars empty. The new draw plays 3,074 attacks. I like the string rise over electric piano and the square-wave answer around 1:05. The whistle and keyboard break around 2:30 is a surprise. The figure after 3:43 overstays its welcome. This one selected failure supports an optional palette edit. It gives little reason to discard entire training songs containing effects.

```bash
python -m experiments.effect_audit --include-train --out data/research/effects.json \
  data/research/{score,scale,expanded}/development data/research/profile/listening
python -m experiments.instrument_branch --weights data/research/profile/best.pt \
  --panel data/research/profile/listening --seed 7 --out data/research/profile/palette-7
```

#### When does reuse fall away?

The [controlled continuation](inside-the-transformer.html#rollout) starts with 16 real bars from each of 48 validation songs outside the overlap set. We examine the next 32 bars. All songs fit both the plain and outline contexts, include at least 49 bars and have an end marker. The reported probability is conditional on a specific pitched instrument starting a part. All four versions share the recorded length and instrument list. Each version completed all 48 continuations. The same seed starts the three sampled branches. A changed decision can alter which random numbers are used later.

| History given to Score at 11,000 steps | Predicted reuse | Predicted at lag 8+ | Actual reuse |
| --- | ---: | ---: | ---: |
| Recorded music | 39.9% | 14.1% | 44.2% |
| Rewrite the notes, keep instrument entrances and reuse choices | 38.6% | 13.8% | 44.2% |
| Choose reuse as well, keep instrument entrances | 16.9% | 3.1% | 16.7% |
| Freely continue | 20.2% | 3.6% | 20.0% |

With the same instrument entrances, regenerating just the newly written parts cost 1.3 percentage points of predicted reuse (paired 95% interval 0.9–1.8). Also sampling the reuse decisions cost 23.0 points relative to the recording (17.3–28.8). A part was available for 98.9% of those decisions. This is strong evidence that the earlier choices affect the model's later willingness to reuse parts. It does not isolate a single feedback mechanism. Changing the choice also changes sequence length, the notes that follow and the library of parts available later. In the fixed arrangement we let the model end each part, then force the next meter or instrument header. A model with a recorded outline or reuse code sees that additional information, so those continuations are conditional diagnostics.

The 66M player finished all four branches on the same 48 songs. It forecast reuse at 40.0%, 38.6%, 18.2% and 21.1%, respectively. The difference from 29M when choosing reuse with entrances fixed was +1.3 points [−3.2, +6.5]. In free continuations its distant retrieval rate rose from 3.4% to 5.3% [change −0.6, +4.3 points]. Both are well below the 18.3% in recordings. The larger model is a better predictor of real music, but the paired continuation experiment did not resolve a difference in how often it could bring the music back on its own.

#### Does the model return to a line we actually gave it?

A model can reuse an earlier line by writing each note again. It can also keep playing its own new loop for 32 bars without ever going back to the prompt. To tell those outcomes apart, expand every reference and extract the highest attack on each instrument at each onset. Look for 12 consecutive attacks spanning bars, with four pitch classes, at least three beats in all and no gap longer than two quarter notes. The rhythm and pitch intervals must match. Allow a change of key or instrument.

The source must lie **entirely** within the first 16 bars for a prompt match. The destination must be entirely in bars 17–48. To count a return after time away, the most recent occurrence across all instruments must start at least eight bars earlier and end at least four quarter notes before the new one. An occurrence straddling the boundary breaks the absence and cannot earn credit as a source. Each attack counts once within each category. A reprise can be accompaniment.

On the [first 48 validation openings](../data/research/prompt-initial.json), 47 supplied a qualifying line. Counts below include the one without a qualifying line. The final column is the equally weighted mean fraction of continuation attacks on those upper lines covered by a distant prompt return.

| Played bars 17–48 | Any prompt match | Distant prompt return | Distant return from within continuation | Prompt return coverage |
|---|---:|---:|---:|---:|
| Recording | 40 | 32 | 34 | 7.01% |
| Score 29M | 15 | 5 | 8 | 0.36% |
| Expanded 29M | 17 | 8 | 10 | 0.57% |
| Scale 66M | 22 | 13 | 14 | 1.86% |

Scale returned to a line from the opening on 12 songs where Score did not, and lost four where Score did. The paired change in the chance of any distant prompt return was 16.67 points [0.00, 31.25]. Coverage rose by 1.50 points [0.42, 2.78]. At [eight attacks](../data/research/prompt-initial-8.json) the counts were 33 for recordings, eight for Score, seven for Expanded and 17 for Scale. These are exploratory measurements chosen after listening. The broader overlap screen would additionally remove song 216 from this panel.

**Replication plan.** Compare Score and Scale on the next 96 validation openings in the existing order, excluding all 48 above and all songs in the augmentation overlap audit. Use the same length, palette, 16-bar prefix and first meter, default temperature 0.95 and one free continuation per opening per model. The primary outcome is the fraction of continuations with a distant return from the prompt at **12 attacks**. Report coverage and the eight-attack sensitivity check separately. Paired estimates use only jointly completed songs and report any exclusions.

```bash
for arm in score scale
do
  python -m experiments.rollout --weights data/research/$arm/best.pt \
    --out data/research/$arm/rollout-more --threads 1 --count 96 --free-only \
    --exclude-panel data/research/score/rollout/result.json \
    --screen data/research/augmentation-overlap.json
done
python -m experiments.prompt_memory data/research/{score,scale}/rollout-more \
  --out data/research/prompt-replication.json
```

**Replication result.** All [96 new openings](../data/research/prompt-replication.json) yielded paired 32-bar continuations. Eleven had no eligible 12-attack line in the opening. I kept all 96 in the denominator. The 66M model's apparent advantage shrank. The interval for the primary comparison now includes both a small loss and a substantial gain.

| Across 96 openings | Recording | Score 29M | Scale 66M |
|---|---:|---:|---:|
| At least one opening line, no minimum time away | 64 | 26 | 29 |
| Opening line after time away, primary | 56 | 12 | 18 |
| Lines first heard after the opening, returning later | 68 | 17 | 19 |
| Mean share of later attacks in distant opening returns | 6.36% | 0.51% | 1.04% |

Both models brought back a distant opening line for three songs. Scale alone did so for 15 and Score alone for nine, giving a paired change of +6.25 percentage points [−4.17, 15.63]. Coverage rose by 0.53 points [−0.11, 1.33]. At [eight attacks](../data/research/prompt-replication-8.json) the counts were 52, 13 and 19. The eligibility test also requires four different pitch classes, at least three beats of music and a bar crossing. A qualifying 12-attack match can have no eight-attack subwindow that qualifies.

##### How much of a returning line was written out?

I [traced the matched attacks](../data/research/origin-initial.json) through the score instructions in the first 48 songs. Of the 488 attacks in 66M returns, 378 were direct references to prompt bars at a distance of at least eight bars. Another five pointed to nearer prompt bars, 22 referred to them through an intermediate part and 18 reused a part first written during generation. Only 65 attacks were written out. In recorded continuations, 996 of 2,216 were written out. The same 12-attack line can contain both written and referenced parts.

On this first sample, both sizes produced a fully written distant return from the prompt on **three** songs. Scale produced a match entirely assembled from prompt references on ten songs, compared with two for Score. A written part can still retrieve its details through attention. These counts describe the instructions used to play a returning line.

The [96 further songs](../data/research/origin-replication.json) tell a similar story about the mechanism. Scale produced 442 attacks using a direct distant reference to the prompt out of 610 matched attacks, versus 160 of 302 for Score. It produced 106 written attacks, compared with 130. Eleven Scale continuations had at least one match entirely assembled from prompt parts versus five at 29M. For matches entirely written out, the counts were four and six. This exploratory breakdown helps explain why better retrieval can coexist with a weak ability to vary a melody.

```bash
python -m experiments.prompt_origin --panel data/research/prompt-replication.json \
  --out data/research/origin-replication.json
```

#### Does the sound of the past or the way it was encoded prompt a return?

The controlled continuation loses the most reuse as soon as the model chooses its own references. A new diagnostic asks whether **seeing a reference earlier** changes its next decision even if the performed music is identical. In 64 validation songs outside the broader overlap screen, replace the exact references in bars 9–16 by all the notes they play. Do this for pitched instruments, drums and both. Keep all note attributes, palette, timing, meter, length, future labels and available choices for evaluation unchanged. Recompute the source pointers. Verify that every modified score expands to the same music and that streaming reconstructs its side information.

Use the first pitched part of bar 17 as the primary prediction. As a secondary check, measure pitched parts in bars 17–20, averaging within song. Require at least one pitched and one drum reference in the intervention region. Select before observing the reuse choice being tested. The control for the longer context uses the original compressed sequence with the rotary positions of the corresponding rows in the longest version. Compare the probability of any reference, probability of reaching at least eight bars back and the cost of the observed choice at temperature one. Do not equate an effect of explicitly writing the notes with an effect of removing those sounds.

Results on the first pitched choice, averaging the 64 songs equally. The observed part repeated in 24 songs and reached ≥8 bars back in 10.

| How bars 9–16 appear to the network | 29M any reuse | 66M any reuse | 29M ≥8 bars | 66M ≥8 bars | 29M bits per choice | 66M bits per choice |
|---|---:|---:|---:|---:|---:|---:|
| Original | 29.64% | 30.02% | 8.66% | 10.17% | 0.96 | 0.92 |
| Original with gaps in rotary positions | 34.12% | 31.01% | 3.99% | 3.72% | 3.41 | 3.39 |
| Drums written out | 30.94% | 29.46% | 9.01% | 8.86% | 1.03 | 1.14 |
| Pitched parts written out | 7.38% | 8.73% | 1.69% | 2.46% | 2.16 | 2.01 |
| Both written out | 7.57% | 7.43% | 1.34% | 1.77% | 2.29 | 2.24 |

Spelling out pitched parts reduced reuse by 22.26 points [paired 95% interval 15.16, 30.00] and 21.29 [14.33, 28.89]. Across 1,078 decisions through bar 20 the drops were smaller, 33.57% → 24.89% and 33.77% → 24.67%. Both players rely on how earlier reuse was **written**. Gaps in position numbers alone hurt the choice of a particular source and the cost of the answer, even when total predicted reuse stayed high. The longer notation changes positions, the visible reference tokens, the pooling path and attention together. It is also uncommon under a deterministic encoder. This intervention isolates a dependence on representation. Its size does not estimate how often the effect causes a theme to disappear in free generation.

Reproduce with `python -m experiments.expansion --root data/research/score` and repeat for `scale`. [29M measurements](../data/research/score/expansion.json) · [66M measurements](../data/research/scale/expansion.json)

#### Which internal signal says that a part has returned?

Before reading the next experiment, fix the same 64 songs, first pitched decision in bar 17 and three switches. Use (1) the lag embedding or the embedding for a new part, (2) the projected mean representation of the old part's notes or zero and (3) the short sequence or the extra written notes. At affected headers in bars 9–16 replace just the activations **before** bar summaries are computed. Recompute the summaries and transformer, retaining the same legal choices. Verify that both natural endpoints recover the earlier forecasts.

Report all eight combinations. Allocate the difference in reuse probability by averaging each switch's marginal change over all six possible orders of turning them on. Use paired intervals across songs. This assigns interaction terms by convention. The short-sequence switch includes omission of the repeated notes, positions and any consequent changes in attention. Intermediate states can disagree with the event stream and need not be likely under the model.

[Switch these activations on and off](inside-the-transformer.html#notation). The original score and written-out endpoints reproduced to within 0.000011 across all four measures.

| What the earlier pitched headers convey | 29M probability of a sign | 66M probability of a sign |
|---|---:|---:|
| Extra notes present, no signals | 7.38% | 8.73% |
| Extra notes present, lag only | 18.89% | 24.15% |
| Extra notes present, old note summary only | 11.50% | 10.24% |
| Extra notes present, both | 27.05% | 27.25% |
| Short sequence, no signals | 7.75% | 9.22% |
| Short sequence, lag only | 23.10% | 26.77% |
| Short sequence, old note summary only | 16.65% | 14.69% |
| Short sequence, both (original) | 29.64% | 30.02% |

Across all orders the lag embedding contributed **13.32 points** [8.65, 18.33] in 29M and **16.01** [10.59, 21.93] in 66M. The old note summary contributed 6.39 [4.17, 8.87] and 3.01 [1.80, 4.40]. Shortening the input contributed the remaining 2.54 [1.38, 3.85] and 2.26 [0.75, 3.93]. We can recover most of the prediction by restoring the two signals in the longer sequence. We cannot conclude that the model tracks song form in general from this result. This particular forecast asks about the same representation that we just changed.

Run `python -m experiments.repeat_path --root data/research/score` after the original probe, then repeat for `scale`.

#### Could the same theme return without the repeat sign?

[Two endings by 29M](../data/research/listen/score-7-endings.mp3) · [Two endings by 66M](../data/research/listen/scale-42-endings.mp3)

For these clips I played the first eight bars of the [original demo](../data/research/listen/example-original.mp3) twice and asked the player for a four-bar ending. The first four seconds in each take are the prompt's last two bars. The endings start at about 0:04 and 0:17. The opening, palette, 20-bar length, meter through bar 17, legal references and seed are the same in each pair. The later music, including the first drum part and every instrument entrance, is sampled. `experiments.answer_ending` saves both versions of all four listening seeds and their decisions.

I prefer the second 29M ending. It holds a chord where the first leaves a clipped bass note. The first version used six signs for 12 pitched parts, the second none. At 66M I could barely hear a difference on seed 42. Every pitched part in the first ending used a sign. Only two of 12 did in the second, yet **83 of 84** pitched attacks had identical instrument, onset and pitch. The last bass note went from F♯2 to D♯2. Two guitar durations and six velocities changed. This pair warns against counting reference decisions as a complete measure of musical recall.

For the same first pitched entry in the earlier 64-song experiment, estimate the chance of actually playing a previous part. Keep the known probability of choosing a reference. Given the alternative decision to write, sample the complete part 16 times at temperature one. Count exact matches and matches of the complete sequence of onsets and pitches, up to dynamics and length, on the same instrument and meter. Fail a draw as soon as its attacks can no longer match. Weight matches by the probability of choosing to write. Use the same random seeds with and without repeat signs. This estimates the probability of reproducing any previous one-bar part, including a one-note part. It does not evaluate resemblance over a phrase.

| What counts as a return | 29M, signs → written | Change in points | 66M, signs → written | Change in points |
|---|---:|---:|---:|---:|
| An actual reference token | 29.64% → 7.38% | −22.25 [−30.00, −15.16] | 30.02% → 8.73% | −21.29 [−28.89, −14.33] |
| Identical performance by either route | 31.53% → 14.00% | −17.53 [−24.13, −11.49] | 32.24% → 15.56% | −16.68 [−23.57, −10.15] |
| Same attacks and pitches by either route | 38.48% → 24.85% | −13.63 [−19.96, −7.59] | 39.23% → 25.63% | −13.61 [−19.63, −7.84] |

The change is partly in notation. About **13.6 points** remain for both models when we look at the music. Among forced new parts, attack matches rose from 14.55% to 19.14% at 29M and from 15.82% to 18.75% at 66M. Two songs have no candidate and contribute zero under both conditions. These are averages by song with paired bootstrap intervals. They include sampling variation on the written branch. Equivalent pitch patterns on a different instrument or at a different transposition are outside this definition.

Run `python -m experiments.sounding_return --root data/research/score` and repeat for `scale`. [29M results](../data/research/score/sounding-return.json) · [66M results](../data/research/scale/sounding-return.json)

#### Can pretraining make a return less dependent on recent reference tokens?

Before the run, freeze the 29M Score architecture, seed 37, 11,000 updates, effective batch eight, original 8,192-row windows, and the same ordinary and distance-adjusted development conditions. Use `--expand-history` by itself. Pick one eight-bar span per 24 bars with a seeded draw based on window index, leaving four bars before, between and after edits. Give the player the recorded notes in place of exact pitched references inside these spans on alternate visits. If it would require trimming the song, skip the rewrite. The normal version always remains available.

At each replaced header the correct answer is **still its original reference**. Never charge for predicting the inserted notes and never embed the extra column used to align targets. The next decision after a written part sees its notes. All original prediction targets and the number of sounding notes per update remain fixed. The rewritten rows increase attention work. There is no change to the vocabulary, validation input, or generation algorithm. Reconstruct the performance, side columns and supervised labels independently for every altered window with `python -m experiments.expansion_audit`.

The primary diagnostic is the change in mean original versus written-out reuse gap on these same 64 songs. Check the original probability, Brier error and bits separately. A smaller gap caused only by lower reuse on ordinary input would be a failure. Compare the clean validation loss, the paired 48-song continuations and sustained returns, completion and loops in unprompted generation before deciding whether to keep this training change.

The A100 reproduced the [audited training variants](../data/research/expansion-audit.json) exactly. With repeated visits, 39,800 of the 88,000 training windows spell out 2,732,398 references in 158,968 spans. They add 21,848,672 input notes and zero prediction targets. [Loss curve](../data/research/expanded/loss.html)

An exploratory check at [step 4,000](../data/research/expanded/notation-4000.json) paired the two checkpoints at the same amount of music. Reuse probability fell from 30.77% to 4.79% for Score when we spelled out earlier notes, and from 36.05% to 13.39% for Expanded. The difference between the two drops was 3.32 points [0.25, 6.68]. On the 24 songs whose next pitched part really did repeat, the edited-history prediction rose from 5.63% to 19.71%. On the 40 new parts it also rose, from 4.28% to 9.60%. Brier error on written histories fell from 0.338 to 0.265. There was still a large dependence on the notation. Both checkpoints were early in training.

At 4,000 the predicted chance of playing the same pitches at the same times fell from 37.46% to 15.44% for Score compared with 41.66% to 24.13% for Expanded. The paired reduction in the effect of the edit was 4.50 points [1.25, 8.03]. The probability of repeating the notes when forced to write by hand changed little. Most of the difference came from greater use of signs. The estimated contribution of the lag embedding was 18.02 and 17.43 points. The old note summary contributed 5.57 and 4.00, shortening the history 2.39 and 1.24. At steps 1,000, 4,000 and 7,000 the absolute reuse predictions of the augmented model on written histories were 18.26%, 13.39% and 12.90%. The gap can narrow as both probabilities fall. [Early measurements](../data/research/expanded/early/)

The original 64 songs helped motivate the change. Reserve the **other 407 qualifying validation songs** as a second analysis at the fixed 11,000 updates. The [full list](../data/research/expanded/notation-songs.json) starts with the original 64 and uses the same eligibility rules and shuffle (SHA-256 `cf4bf2c9222a2d1781aa986ca224115318b4ce093550c16a7d2f94bcbcf65cd0`). Compare the paired change in the original-minus-written probability gap, Brier error, score cost and probability of actually playing the same notes. The last measure combines the exact mass on signs with 16 draws conditional on writing new notes. Separate genuine repeats from new material using the recording. The replication shares the training run and is part of validation. None of these analyses needs the test split.

```bash
for arm in score expanded
do
  root="data/research/$arm"
  python -m experiments.expansion --root "$root" --skip 64 --count 407 --out "$root/notation-rest"
  python -m experiments.sounding_return --root "$root" --out "$root/notation-rest"
done
python -m experiments.notation_effect data/research/{score,expanded}/notation-rest \
  --out data/research/expanded/notation-407.json
```

At [11,000 updates](../data/research/expanded/notation-11000.json), the primary result was a decrease in the reuse gap of **11.38 percentage points** [7.23, 15.88]. The chance of reuse on the ordinary input was almost identical. Most improvement came where a repeat was appropriate. The tests below use the first pitched part of bar 17, given its program, in the same 64 openings used to design the intervention.

| What the player predicts | Score, ordinary | Score, written | Expanded, ordinary | Expanded, written |
|---|---:|---:|---:|---:|
| An exact reference | 29.64% | 7.38% | 29.70% | 18.82% |
| An exact reference given the recording uses one, 24 songs | 58.10% | 11.19% | 59.73% | 35.25% |
| An exact reference given the recording writes a part, 40 songs | 12.56% | 5.11% | 11.68% | 8.97% |
| Same earlier pitches and timing, including newly written notes | 38.48% | 24.85% | 38.53% | 33.70% |
| Same earlier pitches and timing on the 24 true repeats | 67.32% | 35.68% | 67.84% | 55.54% |
| Reference Brier error | 0.138 | 0.307 | 0.129 | 0.194 |
| Cost of the recorded reference choice in bits | 0.962 | 2.165 | 0.978 | 1.398 |

The estimated effect on actually playing a matching part shrank by **8.80 points** [4.18, 13.74]. The observed change was 19.34 points [10.69, 27.72] among the 24 true repeats and 2.47 [−2.15, 7.15] among the 40 written parts. Some written parts can have exactly the earlier attacks but different expression. The interval for the gap on signs at least eight bars back still includes zero.

The [eight activation interventions](../data/research/expanded/repeat-path.json) also changed. Averaging over the six restoration orders assigned 8.51 points of the remaining 10.87-point gap to the explicit lag vector, 1.74 to the pooled part and 0.63 to the shorter sequence, with rounding. For the last two the intervals now cover zero. The lag vector remains the strongest signal. Restoring it *alone* gives a smaller 3.96-point change. These pathways interact.

There was a cost. On [816 validation songs](../data/research/expanded/wider-screen.json), the ordinary score took 1.70655 bits per sounding note versus 1.69712 for Score, a rise of 0.00942 [0.00791, 0.01090]. Arranging accounts for 0.00624 of this rise and playing for 0.00318. All 441 logged batches matched the control's sounding note counts. Spelling out the past makes a clear difference when encoding changes. It is not yet a reason to use this as the everyday player.

On the [407 other validation songs](../data/research/expanded/notation-407.json), the ordinary-to-written change in the probability of choosing a repeat sign went from 37.95% → 7.59% in Score to 38.47% → 27.47% in Expanded. The effect of notation fell by 19.35 points [17.09, 21.70]. Even the sensitivity of the distant choice shrank by 2.48 points [1.75, 3.28]. The written-history Brier error fell from 0.3185 to 0.1781. On ordinary input it was almost unchanged at 0.1255 and 0.1259.

For the 157 true repeats on these songs, the chance of a repeat sign when reading a written-out history rose from 10.49% to 45.99%. For the 250 written parts, it rose from 5.77% to 15.84%. The difference persisted across four bars. The effect of notation on mean repeat probability over those bars shrank by 7.01 points [6.32, 7.70].

The difference also reached the notes. Including newly written parts that reproduce an earlier part's pitch and timing, the estimated probability of a match fell from 46.27% to 31.69% in Score and from 46.52% to 42.23% in Expanded. That narrows the sensitivity to notation by **10.29 percentage points** [8.72, 11.90]. Requiring identical velocities and durations too, the gap narrowed by 14.33 points [12.53, 16.21]. Both comparisons use 16 draws conditional on writing a part per song and notation, combined with the exact reference probability. Intervals resample songs with those draws held fixed.

The distinction matters musically. Where the recording repeated, the chance of matching an earlier set of attacks after spelling out the history rose from 50.44% to 65.41%. Where it wrote a part, it also rose, from 19.92% to 27.68%. Conditional on having chosen to write, the two models reacted similarly to the change in notation. The clearer gain is in **deciding to reuse** when earlier repeat signs disappear.

**Generation after the rewrite experiment.** The [paired development run](../data/research/expanded/checks/panels/comparison.json) generated every piece, including the control, on the same A100. Numbers below are counts out of 32. The fresh setting adds 1.5 to distant references and subtracts 1.5 per previous use.

| Model | Ended | Sustained by 32 | Sustained by 64 | Chord of at least 13 pitches |
|---|---:|---:|---:|---:|
| Score | 26 | 0 | 1 | 2 |
| Expanded | 24 | 0 | 2 | 5 |
| Score, fresh | 29 | 9 | 16 | 2 |
| Expanded, fresh | 30 | 4 | 10 | 5 |

With the adjustment, the change in sustained returns by bar 64 was −18.75 percentage points [−40.62, +3.12]. Median density rose from 52.55 to 60.05 notes per bar. Both intervals include zero change. Among 31 usable pairs the advantage in pitch-class agreement between instruments playing together versus a shifted control fell by 0.0243 [0.0015, 0.0508]. These observations, plus higher ordinary validation loss, are reasons to keep the original training recipe. The clearest gain came on the intervention that changed how the prompt was written.

[Open Water](../data/research/listen/open-water.html) is an unprompted example, independent listening seed 7. A five-bar acoustic guitar passage comes back after 47 bars. [Compare guitar and electric piano](../data/research/listen/overlap-handoff.mp3) in distant-adjusted development seed 71008. The measurement recognizes the upper notes of guitar chords in bars 20 and 21 and electric piano in bars 30 and 31. The second player gets them by replaying its own bars 22 and 27. I hear a persistent accompaniment through both sections. This example made me add a second check requiring single pitches at all attacks in both instruments.

In the [48 matched continuations](../data/research/expanded/rollout/result.json), giving Expanded the recorded entrances and letting it choose its own notes and references produced 18.43% reuse, up from 16.70% [change −2.32, 5.76 points]. When it chose the entrances too, reuse was 20.24% versus 20.01% [change −4.85, 4.88]. Distant reuse was 3.79% versus 3.36% [change −1.52, 2.13]. All branches finished all 48. The new model initially predicted more reuse in bars 17–18, 30.05% versus 26.20%. By bars 33–48 the averages were 16.59% versus 20.45%. The robustness to rewritten history did not translate into a clear improvement in free continuation.

On the [64 cross-instrument fifth-note predictions](../data/research/expanded/answer-probe.json), Expanded cost 0.790 bits versus 0.762 in Score [change −0.145, 0.206]. A single pitch prediction and an entire arrangement pose different difficulties.

#### What happens to votes for older copies?

Suppose the guitar played an identical part in bars 4 and 12. The training encoder always points to bar 12 next. A network can still assign probability to bar 4. The default sampler discards it. We reconstructed every candidate reference at each step from the history and checked that the probabilities matched the saved 29M rollout to within 0.000002 per piece.

Across 6,359 pitched choices on 48 recorded continuations, 5.89% of the probability mass at temperature 1 went to unavailable lags. Of that, 3.17 percentage points named an earlier appearance of a part that was still available. The other 2.71 points had no matching instrument and meter in range. The table averages within songs first. The program and entrance are given. The outcomes are the choices made in the recording.

| Distribution | Any reuse | Reuse after ≥8 bars | Brier error for ≥8 bars | Bits per part decision |
|---|---:|---:|---:|---:|
| Recording | 44.19% | 18.28% | — | — |
| Default legal choices, temperature 0.95 | 39.90% | 14.13% | 0.0652 | 0.9264 |
| Default legal choices, temperature 1 | 40.38% | 14.34% | 0.0649 | 0.9117 |
| Merge identical parts, temperature 0.95 | 41.16% | 14.69% | 0.0606 | **0.8602** |
| Keep available distance groups' full mass, temperature 0.95 | 42.28% | 16.56% | 0.0628 | 0.8897 |
| Keep available distance groups' full mass, temperature 1 | 42.98% | 17.01% | 0.0626 | 0.8799 |

Merging identical parts saved 0.0663 bits per choice [0.0432, 0.0932] and reduced distant retrieval Brier error by 0.0047 [0.0025, 0.0070]. In the group alternative, a group is NEW, 1–7 bars back, or 8+ bars back. Its total probability goes to legal choices within the group in proportion to their original probabilities. Empty groups receive zero. Although this came closer to matching aggregate rates, merging identical parts better predicted which specific part the musician chose.

On *already generated* free continuations, merging raised the next reuse probability from 20.15% to 20.66% [change +0.36, +0.66 percentage points]. Far less discarded mass was recoverable in these histories. This comparison holds the notes and all earlier retrieval decisions fixed. The rollout with `--lag-pooling aliases` measures what happens when the altered choices can change the future. It only changes pitched references. It sums probabilities after temperature and applies any optional bias to the canonical destination.

The same calculation at 66M saved 0.0639 bits [0.0405, 0.0900] per pitched part on the same 6,359 recorded choices. The reuse forecast rose by 1.30 points on the recorded examples, and by just 0.71 on the model's own continuations. The Brier improvement in recorded music was 0.0039 [0.0021, 0.0058].

The 29M resampling run finished all 48 continuations. With the recorded instrument entrances, pooling votes for identical parts raised actual pitched reuse from 16.70% to 19.47% [change +0.70, +5.15 points]. Distant reuse changed little, from 2.91% to 3.04% [−0.52, +0.79]. With free entrances overall reuse remained around 20% [change −1.81, +1.79 points]. Distant reuse rose from 3.36% to 4.08% [change +0.08, +1.46]. The large cost saving on individual recorded decisions did not produce a similar gain in musical structure.

```bash
python -m experiments.lag_mass --weights data/research/score/best.pt \
  --rollout data/research/score/rollout --out data/research/score/lag-mass.json
python -m experiments.rollout --weights data/research/score/best.pt \
  --out data/research/score/rollout-aliases --lag-pooling aliases --threads 2
```

#### Repetition with variation

The following shares weight each pitched note in a complete bar equally. The classes are exclusive, in priority order from left to right. We look back up to 128 bars on the same instrument in the same meter. A rewritten part can equal an earlier part exactly, change only velocity or duration, transpose every pitch, or keep just the multiset of attack times.

| Sample | Reference | Exact rewrite | Dynamics or length | Transposed | Timing alone | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 48.7% | 0.0% | 10.8% | 2.6% | 7.2% | 30.7% |
| Score, 11,000 | 12.7% | 2.0% | 3.0% | 1.0% | 10.4% | 70.9% |
| Score, distant bonus and reuse cost | 40.5% | 1.3% | 2.0% | 1.0% | 9.0% | 46.1% |

The validation encoder always takes an available exact reference. Its zero exact-rewrite rate follows from that rule. A decoder can still spell out the same notes. Increasing the use of exact references left a substantial deficit in expressive variations.

#### Give the model a way to repeat a phrase with different expression

The two 66M endings reveal a useful middle ground between exact copying and a fresh part. The player can repeat a line with different velocities and durations. In the recordings, 10.8% of played pitched notes belong to parts that do this. The ordinary sampler produces far fewer such notes. The new `--reprise` pretraining run tests a way of learning this choice directly.

1. Predict the instrument. Keep the existing choice between exact reference and writing a part.
2. If writing a pitched part, predict either free composition or a lag to an earlier pattern on the same instrument in the same meter. This costs a separate probability in the track header. Label the most recent matching sequence of onsets and pitches. An exact match anywhere within 128 bars still has priority.
3. If the player chose a pattern, read its pitches and ticks from that earlier part. Predict every velocity and duration, generate those note rows, and stop the part when its source ends. The new performance becomes available for later reference. All of these operations use the existing score length and causal history.

The two decisions use the same distance embeddings, with separate readouts. For a variation, the input contains both the write signal and the borrowed distance. When measuring total cost we charge the header choice to arranging and the expressive fields to playing. There is no cost for guessing a pitch already fixed by a paid decision. The code can still choose the same expression as before. Count actual changes in the notes separately from requests to borrow a pattern.

Before training, freeze the same 11,000 updates with 29M Score, seed 37, and the 32 development seeds at temperature 0.95 with and without the usual distant adjustment. The adjustment applies to the original exact reference choice only. The main question is the **share of pitched notes that repeat positions and pitches but change expression** in complete generated bars. Also inspect the share on lines with four attack times and at least two pitches, distant returns, exact replays, completion, training overlap, high-density chords and new music by ear. A larger count of requested variations alone will not count as success. The validation comparison uses ordinary unmodified music with every pattern marker predicted.

Run `python -m experiments.reprise_audit --split validation --out data/research/reprise-validation.json` for the recording audit. Use `--panel data/research/reprise/development` instead of `--split validation` for the sampled pieces. The preregistered generation settings are in `data/research/reprise/check-study.json` (SHA-256 `3186b0e68897a04b84695ee2120f04dc3cb8beee4b816fddadadec0853d90646`).

The audit replayed all 15,359 training and 859 validation windows. Every annotated variation reproduced the recorded attacks. The original targets and sounding notes stayed in place. In training, 790,677 of 6,277,337 pitched parts qualified. They contained **5,905,669 of 50,439,993 pitched notes**, including 2,389,215 that came back after at least eight bars. In validation the corresponding counts were 41,660 of 364,768 parts and **311,560 of 2,874,967 notes**. Among the validation lines with at least four distinct attacks and two pitches, 239,628 of 2,247,308 notes qualified. This is enough material to inspect the expressive choices separately from exact returns.

#### Does one entrance cue the next instrument?

Once one player has committed to a distant return, does the next player know which earlier bar to use? We will intervene on the **first pitched instrument** after at least four bars without a distant pitched reference. The second pitched program is supplied. Its choice of part stays hidden. Only consecutive instrument headers are eligible. Both instruments must be able to refer to two distinct earlier bars by exactly the same legal lags of at least eight bars. Prefer an alternative separated by a multiple of four bars, then the closest distance. This tests where a return goes after the first cue, with the entrances fixed.

Use the first eligible pair in bars 9–64 of each validation song outside the eight-bar overlap set. There were 295 eligible songs before balancing direction. Draw 64 where the alternative is nearer and 64 where it is farther, with a fixed permutation. Select a single attention or feed-forward block on the first 32 songs from each direction. Measure it on the other 64. Use the same pairs for 29M, 66M and the standalone arranger.

The primary measure is the drop in probability of the original lag when the cue points to the alternative. Also measure the gain for that particular alternative and the probability of writing a new part. Separate the lag embedding from the retrieved note summary by swapping each alone. The coherent edits change both. The mixed inputs are artificial. To test the mechanism, replace one block's attention output or feed-forward output at the cue with its original activation. Recompute the rest of the layers. Test the reverse transfer too. Compare these with adding just the original input difference into the final residual before normalization. The latter bypasses all intervening computation.

[Inspect the two players](inside-the-transformer.html#relay). In 28 of the 64 held-back pairs, the recorded second instrument chose the same earlier bar as the first. On average the original bar was 12.94 bars back. Both models independently selected the first layer's feed-forward output. The following numbers are conditional probabilities of the second player choosing the original bar.

| What the first player says or what we swap | 29M | 66M |
|---|---:|---:|
| Original part | 32.75% | 36.62% |
| Redirect the part | 3.17% | 4.65% |
| Change just the distance | 2.73% | 4.67% |
| Change just the retrieved summary | 33.54% | 36.36% |
| Keep the redirect, restore layer 1 feed-forward output | 32.62% | 36.37% |
| Keep the original, insert the redirected output | 3.52% | 4.89% |
| Keep the redirect, restore the input difference at the end | 3.24% | 4.70% |

Changing the cue moved probability to the specific alternate bar, from 2.0% to 29.5% at 29M and from 1.3% to 31.1% at 66M. The reverse swap worked too. Restoring the block recovered 29.5 points [23.2, 35.9] and 31.7 points [24.8, 38.9] respectively. The difference in the original loss of probability between the two sizes was +2.4 points [−2.2, +7.3]. The whole feed-forward update is a causal route for an explicit distance signal in these selected cases. This does not isolate a neuron, demonstrate understanding of a chorus, or explain who cues the first instrument.

```bash
python -m experiments.part_cue --weights data/research/score/best.pt \
  --out data/research/score/part-cue.json
python -m experiments.part_cue --weights data/research/scale/best.pt \
  --against data/research/score/part-cue.json --out data/research/scale/part-cue.json
```

The separate 6.55M arranger learned a similar route without seeing any pitches. It selected the first feed-forward layer. The corresponding sequence was 31.74% → 4.24% → 29.64%, a recovery of 25.4 points [20.1, 30.9]. The content-only swap had no effect, as expected from the header-only input. Adding the missing input at the end recovered 1.7 points. An explicit reference distance and instrument identity are enough to support this narrow skill.

```bash
python -m experiments.part_cue --arranger --weights data/research/arranger/best.pt \
  --against data/research/score/part-cue.json --out data/research/arranger/part-cue.json
```

[A generated duet](../data/research/listen/scale-19-cue.mp3) tests the swap on an actual draw. We replayed Scale listening seed 19 through score index 2,904. At bar 67, both piano and guitar retrieve from bar 51. We made the piano play bar 55 and kept the guitar program, valid choices, temperature 0.95 and random draw fixed. The guitar chose to write. Continuing its part from that point produced a sustained G♯3–B3–E4 chord. A third take keeps the redirected piano but restores the first feed-forward output only at the guitar choice. It gets back the three B4 eighth notes. The original source probabilities were 7.69%, 0.65% and 6.90%. We used a generated example with a known matching response outside the validation experiment's first 64 bars. This illustrates a mechanism. It contributes no observations to the effect estimates.

```bash
python -m experiments.cue_audio --weights data/research/scale/best.pt \
  --sample data/research/scale/listening/sample-19.score.npz \
  --probe data/research/scale/part-cue.json --out data/research/scale/relay-19
uv run experiments/render.py data/research/scale/relay-19/2904-{original,redirect,restore}.mid \
  --font data/lakh-eval/muse.sf3 --seconds 6.9 --out data/research/listen/scale-19-cue.mp3
```

#### Does a cue learned in one song transfer to another song?

The whole feed-forward update changes hundreds of numbers. To test whether the same direction carries a specific instruction across music, use a contrast of **eight versus sixteen bars**. These two offsets often occupy the same position in a four-bar pattern. Use new validation songs outside the overlap set and outside the previous pitched cue study. Take the first bar through 64 after four bars without a distant pitched retrieval in which the first two pitched programs can both legally use either distance. The first player can originally have been writing fresh music. Truncate at its header, put a legal reference to eight or sixteen bars back there, and supply just the second program. Both inputs are interventions.

Choose 64 songs for discovery and 64 different songs for measurement if there are enough. Average the difference between layer one's feed-forward outputs across discovery songs. Freeze that one vector. For each held-back song move the eight-bar state toward the sixteen-bar state and vice versa. First add the mean vector directly, without access to the opposite input for that song. Then swap the component along that vector, the orthogonal remainder, or the entire output as separate interventions. Use an equal-length perpendicular random perturbation as a control. Report the mean probability of the requested destination over both directions, alongside the opposite destination and total retrieval. Also inspect sparse changes restricted to the strongest 1, 8, 32 or 128 intermediate channels selected by the norm of their average contribution on the discovery songs. Treat these as secondary. We update no weights.

This builds on the distinction between localizing a representation and *using* it for generation in [Harmonic Representations in Symbolic Music Transformers are Localized and Controllable](https://arxiv.org/abs/2610.15957). That paper studied harmony in Bach chorales. Our task is much narrower because the serialized score states the distance explicitly. [How Far Back Should a Transformer Look?](https://arxiv.org/abs/2610.02837) also shows why the frequency and representation of exact repeats matter when interpreting apparent long-range benefits. We report the recorded costs separately from the free generations.

We found 381 eligible songs. Both groups of 64 had identical song IDs, bar numbers, programs and legal choices across the three models. Each percentage below averages both directions of the intervention. For a cue of eight bars the outcome is the probability of choosing sixteen, and vice versa.

| What the second player reads | Arranger | 29M | 66M |
|---|---:|---:|---:|
| Original first player's cue | 1.23% | 1.06% | 1.25% |
| Equal-length random perturbation | 1.77% | 1.28% | 1.55% |
| Mean difference from 64 other pieces | **24.87%** | **23.27%** | **24.10%** |
| Whole output from the alternative cue in this piece | 24.73% | 23.47% | 24.72% |
| Only the component parallel to that mean difference | 25.00% | 23.38% | 24.07% |
| Only the perpendicular remainder | 1.22% | 1.08% | 1.19% |

For 66M, adding this frozen signal beat the random direction by 22.54 percentage points [17.57, 27.62]. The probability of repeating the *original* distance fell from 24.80% to 1.31%. The probability of **any** reuse moved only from 39.54% to 38.45%. The effect is mainly about which earlier bar to play. The probability of selecting eight when the cue said sixteen became 26.26%. In the other direction it became 21.93%. These are choices made after supplying the second instrument.

The strongest single channel gave a probability of 1.34% at 66M. The strongest 8, 32 and 128 together gave 1.90%, 3.76% and 13.64%. A useful direction in the output is distributed over many intermediate channels. The input explicitly encodes the distance. We have evidence that the first layer communicates this distinction, with little evidence here about recognizing a chorus by ear. The intervals condition on the chosen donor set, the trained model and a single random direction.

```bash
for arm in score scale arranger
do
  run=data/research/$arm
  flag=""
  if [ "$arm" = arranger ]; then flag=--arranger; fi
  python -m experiments.lag_code --weights "$run/best.pt" $flag \
    --out "$run/lag-code.json"
done
```

[Compare the interventions](inside-the-transformer.html#transfer) · [Hear the original and the transferred signal](../data/research/listen/scale-19-transfer.mp3)

In the 66M listening example we left the piano intact in bar 67 of seed 19. We subtracted the frozen signal for a single guitar choice and reused its exact random draw. The chance of the original source, bar 51, dropped from 7.69% to 0.79%. The chance of the requested bar 59 rose from 0.08% to 2.38%. The original take and the random control both played three B4 notes. With the transferred signal, writing a new part had 94.89% probability and won the draw. I heard a sustained chord replace the three notes. The guitar plays G♯3, B3 and E4 together while the nine piano attacks stay identical.

The [29M illustration](../data/research/listen/score-29-transfer.mp3) had a larger shift to the requested distance, from 0.15% to 27.11%. Even there, the exact draw chose to write a new part. The random change did so too. I hear a busier high ending to the second take. Both examples illustrate why shifting a probability does not guarantee hearing the desired bar. We checked the recorded random choices through the query and applied the intervention only to the selection of a part. Later notes see the original prefix. The earlier 29M file predated score digests, so we first regenerated the example and checked that every score row and all decoded notes matched.

```bash
python -m experiments.cue_audio --transfer --weights data/research/scale/best.pt \
  --sample data/research/scale/listening/sample-19.score.npz \
  --probe data/research/scale/lag-code.json --out data/research/scale/transfer-19
uv run experiments/render.py data/research/scale/transfer-19/2904-{original,donor}.mid \
  --font data/lakh-eval/muse.sf3 --seconds 6.9 --out data/research/listen/scale-19-transfer.mp3
```

#### Do those cues help over a whole continuation?

Use the 48 existing 16-bar openings and the next 32 bars. Keep the meter and choice of instruments in each measure. Generate new notes in every newly written part, including drums. Cross two independent interventions. Supply the drummer's recorded choice of earlier bar or new part. Supply the same decision for the first pitched part of every measure. In the baseline the player samples both. Compare also to the histories with all recorded decisions and new notes, and to recorded music. The first pitched instrument means the lowest numbered active pitched program, which may be accompaniment.

The primary outcome is the probability of reusing a part at least eight bars back among **subsequent** pitched players. They make their own decisions in all four experimental conditions. Also measure their sampled returns, any reuse, and the change in first pitched entrances when we supply the drums. Give each song with eligible subsequent players equal weight. Report paired 95% intervals by song. When the originally named part has since been reused by a different history, resolve the reference to its most recent legal name. Count these cases. The intervention specifies a bar in the newly played song. It does not import the notes of the recorded continuation. Keep the 29M player, temperature 0.95 and the same per-song sampling seeds for the primary test.

All 48 continuations finished in all six conditions at 29M. The primary comparison covers 4,826 later entrances in 47 songs. We average within a song first. The remaining piece had no such entrance.

| Recorded choices given at each bar | Mean predicted reuse from 8+ bars ago, later players | Actual distant reuse | Change in prediction from none, percentage points |
|---|---:|---:|---:|
| None | 2.20% | 1.99% | — |
| Drums only | 3.15% | 3.27% | +0.95 [−0.06, 2.04] |
| First pitched player only | 6.02% | 6.05% | +3.82 [1.71, 6.40] |
| Both | 5.51% | 5.00% | +3.30 [1.58, 5.35] |
| All players, regenerate only notes | 13.59% | 17.95% supplied | — |

The first pitched decision affected later players well beyond the single decisions in the activation experiments. Even with both cues we recovered less than a third of the 11.39-point gap in predicted reuse. The drum-only intervention had uncertain effects over a whole passage. Three of the 2,972 supplied choices in the combined condition mapped to an equivalent later occurrence of a generated part. The roster and meter were known in every condition.

The 66M player also finished all six continuations on every song. With no supplied reference choices it gave distant returns 2.86% probability on the same later entrances. Supplying the drummer raised this to 3.48%, a change of +0.62 percentage points [−0.83, 2.16]. Supplying the first pitched player raised it to 5.41%, a change of +2.55 points [1.03, 4.10]. Together they reached 6.11% [change +1.85 to +4.74]. Keeping every choice while rewriting the notes reached 13.80%. So the first pitched instrument matters at both sizes. Even that cue leaves a substantial gap between the model's own arrangement decisions and the recorded ones.

#### What could an instrument take from its planned source?

We excluded exact references and drums. For every remaining note in a completed bar we looked up the same program in the same meter in the bar named by the outline. If the earlier part was itself replayed, we followed the link to the original notes. An attack matches when both onset and pitch match. An exact note also requires equal velocity and duration. The percentages below weight individual notes equally, including all 844 validation songs or all 32 development seeds.

| Written pitched notes with a source at least eight bars away | Notes | Onset only or better | Matching attack | Exact note |
|---|---:|---:|---:|---:|
| Validation, recorded outline | 307,316 | 92.5% | 84.4% | 53.3% |
| Outline, 11,000 updates | 24,852 | 73.8% | 39.1% | 19.7% |
| Same checkpoint with distant plan +4 | 1,982 | 65.3% | 23.0% | 12.6% |

Across all distances, a source existed for 39.9% of newly written pitched notes in validation, and 33.8% matched an attack in that source. This includes music that would be expensive to predict note by note. The recorded outline selects bars by similarity, so its agreement is partly by construction. The stronger sampling policy moved many easy examples into the exact reference category. The last row describes the smaller set still being written out. These conditional comparisons cannot estimate the effect of a learned editing mechanism.

[MeloForm](https://arxiv.org/pdf/2208.14345) builds motifs, phrases and sections under a supplied form and refines the melody. Here the question is how much information a model can retain from its own plan for a multi-instrument arrangement generated without a supplied form.

```bash
python -m experiments.echo --reference data/research/validation-echo.json \
  data/research/outline/{development,phrase-11000,plan3-11000,fresh-11000}
```

#### Choosing a four-bar source just before playing

Conditional continuations require special care here. A recorded cue at bar 14, even a negative decision, can reveal information about bar 17. When handing control to the model there, keep only labels whose entire four-bar span is before the prompt boundary. Use NEW for any undecided opportunities in bars 14–16 and sample the bar 17 cue from the past and its supplied meter. The recorded and notes-only controls keep the true arrangement, including cues. In the free and choices branches a test changes the overlapping cue labels without changing the generated continuation. The unprompted panels never see recorded music.

The outline commits to every source before any notes sound. How would the model do if it could hear the previous section first? Work on [motifs and phrase planning](https://arxiv.org/abs/2403.07995) and [variations in repeated passages](https://arxiv.org/pdf/2209.11426) motivates a test with a short, explicit decision.

At bar nine, and at eligible bars thereafter, predict either no cue or a source 8–128 bars back. Make this choice just after predicting the meter, before the first part. A cue lasts four bars. Each instrument can take the corresponding earlier part if the meter and program match, follow a different reference, or write new notes. As in Binding, if the part has several identical copies, the learned score for following the cue contributes to the probability of the most recent legal copy. No player has to follow. A bar without a cue leaves the next bar eligible. Stop offering new cues when fewer than four bars remain.

To make the **training label**, compare every non-overlapping earlier four-bar group with the same meters. Compute Jaccard similarity between sets of (tick, program, pitch) for the corresponding bars, omitting drums. Require both the first bar and the four-bar average to reach 0.60. Take the best average, breaking ties in favor of the closest match. If a match only four to seven bars back wins, label the bar as having no distant cue. This keeps a four-bar loop from earning a distant label just because it has already cycled twice. At generation the player sees only the past and its own decisions. The new choice uses an empty field of the bar token and is charged in full to the likelihood.

The [round-trip audit](../data/research/passage-audit.json) recovered every note in 14,827 training and 844 validation songs. It found 161,545 cues in 1,018,933 eligible training bars and 9,520 in 55,057 eligible validation bars. In validation the cues covered 38,080 of 92,506 bars. Of 164,533 pitched parts under a cue, 154,639 could use the suggested source and 108,545 matched it exactly. **59,988 of those matches had a more recent identical copy.** Comparing only the written distances would miss over half the uses. These rates describe labels chosen with knowledge of the music that follows.

The local 20-update run with two layers, width 128 and 8,192 rows resumed at step ten with identical weights and validation scores. For the full run compare with Binding at 11,000 updates on the same 32 development seeds, both unadjusted and with a +4 preference for the aligned part. Two extra Passage settings add +1.5 to suggesting a cue, with and without the +4 preference for following one. The primary outcome is a sustained return through bar 32. Check through bar 64 as well, including how often a recognizable line changes pitch when it returns. Track cue frequency, available and followed parts, completion, density, large chords, short loops and validation cost. The [six settings](../data/research/passage/check-study.json) were frozen before pretraining (SHA-256 `33f2ad1daf079d3bbfd97caf833f1691380c52a3040ac74b2275afc9d31629a2`).

##### Can the player choose the right passage before hearing the new notes?

Ask at bars 17, 33, 49 and 65 wherever at least four bars remain. Use complete single-window validation songs outside the broader overlap screen. Give the player the recorded length, palette, prior notes and current meter. Keep only the earlier decisions whose whole four-bar targets are in the prefix. At each opportunity in the last three bars use the no-cue option, including where the original score began a cue. Recompute the target at the chosen bar even when this falls inside a cue in the recording.

The simple comparison is the empirical distribution of lags in complete training songs at that bar, including no return. Give each legal option half a count. The stronger comparison also uses the best match for the *preceding* four bars. Pool this smaller group with 20 observations from the simple distribution. Both comparisons use the same meter mask as the player. Evaluate probabilities at temperature one. Primary measures are bits for the full decision and Brier error for any return. Report the top choice and probability of the right lag given a return separately. Average first across questions per song and bootstrap paired changes by song.

The [training frequencies](../data/research/passage-prior.json) rise sharply. At bar 17 there were 1,837 returns in 14,330 questions (12.8%). At bar 33 there were 4,264 in 14,194 (30.0%). At bar 49 there were 5,883 in 13,765 (42.7%). At bar 65 there were 5,882 in 12,575 (46.8%). These questions include potential starts inside a longer return. The encoder normally suppresses new decisions for three bars after selecting a source.

```bash
python -m experiments.passage_query --prior
python -m experiments.passage_query --weights data/research/passage/best.pt
```

### Predicting several bars ahead during training

The local restart check used the first 24 training and six validation songs, a two-layer player of width 128, the full 8,192-row context and 20 updates of two windows. The run resumed from step 10 had identical final weights and all four validation scores matched exactly. The weighted forecast cost appears separately in the CSV and the combined training objective is shown in green. The validation metric excludes the forecast task. This checks the implementation only.

The [multi-token prediction experiments](https://arxiv.org/abs/2404.19737) attach independent prediction heads to the same causal state for multiple future targets. Their results concern language and code. In music, a fixed number of tokens can span a single chord or a whole arrangement change. [The Power of Fragmentation](https://arxiv.org/abs/2205.08579) explicitly models several musical time scales. We can test a simpler question in the ordinary chronological score. Does requiring a forecast at each barline improve the music the same player writes?

At the meter token, before any player enters, predict properties of the current, second, fourth and eighth bars counting from that token. Omit targets beyond the window. Each horizon has three distributions.

1. Each pitched player contributes one vote for writing a new part or for the distance to its earlier source. There is a separate class for a silent bar.
2. Each pitched note, including one performed by a reference, contributes one vote for its pitch class. A bar without pitched notes has its own class.
3. Predict the number of pitched notes in bins of 0, 1–3, 4–7, 8–15, 16–31, 32–63 and 64 or more.

The auxiliary readout sees the same bar state as the rest of the player. It receives no future inputs. Sum these cross-entropies at available horizons and weight the sum by 0.25 before adding it to the ordinary training objective. Keep the primary music loss separately for reporting. Use only the original score likelihood for checkpoint selection and the same sampler at generation. The player will not be given the forecasts at inference.

Compare against 29M Score, seed 37, 11,000 updates, effective batch eight, the same windows and ordinary references. At 128 recorded openings, check whether future distributions differ from simply repeating the most recent completed bar or always predicting a training-set average. The main downstream question is whether sustained returns improve through 32 and 64 bars while completion, density and short loops stay reasonable. Also check the 816-song screened cost, note-level effects of hiding distant music, 48 paired continuations and the four usual listening seeds. The development plan includes the ordinary sampler and the same distant adjustments for both models. It is saved in `forecast/check-study.json` (SHA-256 `1cbe63cd43f7c7f52c0a4d9dae797050adb6e4673f811f78ca249ea845209fe8`).

### Which distances should an attention head know?

#### Capacity comparison decided before training the larger model

[MuPT](https://arxiv.org/pdf/2404.06393) studies parameter count and repeated training data in ABC notation on a much larger corpus. Its scaling estimates do not establish an optimum for these Lakh scores. [CAST](https://pmc.ncbi.nlm.nih.gov/articles/PMC13237092/) connects a harmonic plan to a separate generator through cross-attention. Together they motivate testing capacity and access to a plan as separate questions.

The two Score models have 29,119,979 parameters (8 layers, width 512) and 65,942,507 (12 layers, width 640). Both keep 64 dimensions per attention head. Use the same cleaned scores, sample order, context of 8,192 rows, effective batch of eight, 11,000 updates and learning-rate schedule. The larger model uses more compute. This tests one practical scaling choice at fixed data exposure.

* **Distant context.** Predict bars 65–68 in 128 validation songs outside the eight-bar overlap set. Fix the instrument list, prior notes, teacher-forced target and position indices. The primary intervention removes bars 1–48 from the transformer's input while preserving their effects on the part and bar summaries. Compare the increase in bits per sounding note against the same change in the smaller model, paired by song. Repeat with 32 recent bars and with the summaries also deprived of the distant history. A greater penalty is informative only alongside the absolute loss on unmodified songs.
* **Generation.** Use the 32 development seeds at temperature 0.95, with unmodified reference logits. Count sustained returns through bars 32 and 64, completion, short loops and longer cycles. Check exact training overlap, listen to the same four separate seeds and inspect free continuations. A high loss penalty on missing history can reflect predicting a literal reference. Report pitch on newly written notes and lag decisions separately.
* **Selection.** Keep generation settings fixed for the first comparison. Try the same distant bias and repeated-use penalty as for Score in a second comparison. Reserve the unused confirmation seeds for the final shortlist. Do not select by test-set likelihood.

The sample order normally depends on microbatch size because length buckets are shuffled. If a smaller GPU requires two windows per microbatch, use `--micro 2 --order-batch 4 --effective 8` to preserve which windows make up each update. Floating-point reduction order can still differ.

At 4,000 updates we rescored the same 64 validation songs in full precision, 324,085 notes in total. The 66M model saved 0.0398 bits per note [0.0307, 0.0499], improving 59 of 64 songs. The player saved 0.0341 [0.0258, 0.0440] and the arrangement saved 0.00570 [0.00278, 0.00916]. These represent 1.95% and 2.62% of their respective starting costs. The contribution from predicting a distant pitched reference fell from 0.05237 to 0.05095 bits per note, improving 32 of 58 songs with such references. This is a pilot. The two roles share parameters. This decomposition assigns the cost of stopping a newly written part to the player.

[Listen to step 7,000 in 3/4](../data/research/listen/horns.html) · [MP3](../data/research/listen/horns.mp3) · [MIDI](../data/research/scale/step-7000/sample-123.mid). Seed 123 leaves space between horn phrases around 0:22. At 1:00 the short calls speed up, then stretch into long high notes. I found the ending abrupt. Ten of 255 parts were literal references, accounting for 68 of 1,213 notes. The model finished all 67 bars. Another take, seed 19, filled the 8,192 rows in 89 of its planned 138 bars. Training coverage of full songs does not guarantee completion under sampling.

The attention check has two additional controls. Remove the older keys and values only at the target, preserving the states of the most recent 16 bars. Or keep the older keys and values, replacing only the recent ones with states computed while the older bars were hidden. The first intervention tests direct lookup. The second asks how much was carried forward in later activations. Reassembling the unmodified cache and the fully changed cache must reproduce both endpoint trajectories. Effects can interact. We do not add them up.

At 11,000 updates the 29M model scored 1.677 bits per sounding note on the four target bars, averaging songs equally. Restricting attention to 32 earlier bars cost 0.251 bits [0.191, 0.320]. With 16 bars the cost was 0.388 [0.304, 0.482]. The penalty reached 0.466 after also restricting bar summaries and 0.546 after additionally removing pooled part lookups into the opening. Removing direct access alone cost 0.409 [0.322, 0.508]. Removing just the indirect path through later attention states cost 0.014 [0.009, 0.020]. Maximum absolute discrepancy on either replay was below 0.000004. [Interactive results by prediction type](inside-the-transformer.html#distance)

Hiding the opening affected the pitch field of newly written notes, even though no such note requires predicting a reference label. Their cost increased by 0.588 bits per pitch [0.432, 0.762] on the 115 songs containing them. By last occurrence of an attack, the increase was 1.080 [0.839, 1.338] in 93 songs for opening-only matches, 0.502 [0.331, 0.720] in 111 for recent matches, and 0.165 [−0.007, 0.333] in 95 for previously unseen attacks. Different subsets of songs qualify. These overlapping groups describe the result and do not test differences between groups.

An exploratory breakdown asks whether a written note's onset and pitch have ever occurred together on this program in this meter. We expand earlier references before assigning the labels. A match can appear only in the opening, appear recently, or be absent altogether. These labels are used only for scoring. [How Far Back Should a Transformer Look?](https://arxiv.org/pdf/2610.02837) found that written repeats in folk music explained much of the benefit of longer histories in its experiments. Our split tests a related possibility with a different representation and corpus.

```bash
python -m experiments.score_history --weights data/research/score/best.pt \
  --out data/research/score/distant-context.json
python -m experiments.score_history --weights data/research/scale/best.pt \
  --against data/research/score/distant-context.json \
  --out data/research/scale/distant-context.json
```

#### Results after scaling

Both training runs finished at 11,000 steps and reached their best full validation result there. Logged training note counts matched at every one of the 397 common updates with counts. The larger model and control were then scored in full precision on the same A100. The repeated 29M control differed from the CPU result by at most 0.0000011 bits per note on any song. A separate pair on the L4 compared Outline with Binding. Its repeated control differed by at most 0.0000015. The intervals below resample complete songs, using 5,000 draws and a ratio of sums. Training seed variation is unmeasured.

| Cost on 828 validation songs without exact eight-bar overlap | Score 29M | Score 66M | Saving, paired 95% interval | Songs improved |
|---|---:|---:|---:|---:|
| Total | 1.69588 | 1.65414 | 0.04174 [0.03876, 0.04487] | 777 |
| Playing | 1.51414 | 1.47941 | 0.03472 [0.03175, 0.03792] | 741 |
| Arranging | 0.18175 | 0.17473 | 0.00702 [0.00635, 0.00769] | 658 |
| Pitched references at least eight bars back | 0.05114 | 0.04956 | 0.00158 [0.00126, 0.00190] | 498 |
| Pitch of newly written pitched notes | 0.41063 | 0.39882 | 0.01181 [0.01071, 0.01302] | 696 |

Each row uses all sounding notes as denominator. The two field-specific rows overlap with the two roles. Across all 844 validation songs, full precision costs were 1.69702 and 1.65431. The 66M run saved 2.3% of playing cost and 3.9% of arrangement cost on the screened set. All windows and exposure were fixed, so the larger model used more computation to get there.

| Bars 65–68 in 128 long songs, equal weight per song | Score 29M | Score 66M | Increase in sensitivity from scaling, paired 95% interval |
|---|---:|---:|---:|
| Original | 1.67692 | 1.61857 | — |
| Hide first 48 bars in attention | 2.06453 | 2.03956 | +0.03338 [0.0165, 0.0517] |
| Block only direct access | 2.08600 | 2.07871 | +0.05106 [0.0303, 0.0735] |
| Block only indirect access through the recent attention states | 1.69098 | 1.63667 | +0.00404 [−0.0008, 0.0092] |

The last column compares changes from each model's own original cost. The larger model's advantage shrank from 0.05835 to 0.00729 bits per note without direct access. This localizes much of its advantage on these four bars to direct access to older material. For the pitch field alone the change in sensitivity to hiding the first 48 bars was +0.0174 [−0.0446, 0.0723] bits per written pitch. We cannot identify which field accounts for the overall effect from this test.

The effect of removing access to the first 48 bars also splits by how familiar each attack is. The [context and copying study on folk tunes](https://arxiv.org/abs/2610.02837) found large effects of exact repeats in rendered scores containing many such passages. Here we can use the stronger and weaker definitions of familiarity available in a multi-instrument performance. Classify **newly written** pitches by whether this instrument played the same pitch on the same tick in the same meter earlier. Retrieved parts contribute to the history.

| Last matching attack | Pitches | Songs | Extra bits per pitch at 29M | Extra bits per pitch at 66M |
|---|---:|---:|---:|---:|
| Only in the hidden opening | 1,031 | 93 | 1.080 [0.839, 1.338] | 1.093 [0.852, 1.348] |
| Also or only in the visible 16 bars or target | 6,288 | 111 | 0.502 [0.331, 0.720] | 0.525 [0.347, 0.760] |
| No match | 1,365 | 95 | 0.165 [−0.007, 0.333] | 0.246 [0.073, 0.426] |

The largest effects are on precise old matches. Even where there is no such match the 66M model gets measurable help from the opening. The latter case can still include transpositions, rhythmic shifts, another instrument playing the idea or the same pitch on a different beat. The intervals measure the cost of hiding those bars for each player separately. They do not establish a difference between the players.

#### What came out of each model?

The original A100 session ended during generation after verified training and validation. We replayed all four registered arms together on an L4 using the saved weights, code and seeds. The 32 lines of recorded lengths, bars, note counts, instrument counts and end flags for plain 66M agreed with the original log. We compared those fields, not every original note. All 128 replayed songs were backed up eight at a time and verified again in the final archive.

| 32 pairs at temperature 0.95 | Ends | Sustained by 32 | Sustained by 64 | Pieces with 13+ pitches at one onset on a single pitched instrument |
|---|---:|---:|---:|---:|
| 29M | 26 | 0 | 1 | 2 |
| 66M | 20 | 1 | 2 | 9 |
| 29M with distant bonus and revisit cost | 29 | 9 | 16 | 2 |
| 66M with the same adjustments | 27 | 8 | 13 | 8 |

The unmodified larger model ended 18.75 percentage points less often [−40.63, 0.00]. Its most crowded attack had 34 pitches. These clusters of at least 13 accounted for 1.95% of its pitched notes versus 0.11% at 29M. The adjusted policy reduced the fraction at 66M to 0.45%. One plain 66M piece and no adjusted 66M pieces shared a qualifying 24-attack line with the training split, against two and four for the corresponding 29M settings. This line detector can match accompaniment shared by multiple songs. It misses other ways of reproducing training music.

#### Can I hear a difference before seeing the labels?

[Listen and reveal each set](../data/research/listen/blind.html). For each of six validation openings I heard the same eight seconds of music and then 32 seconds from each of three possible continuations. Two are sampled freely after a 16-bar prompt using 29M Score and 66M Scale. The third is the recorded continuation rendered with the same SoundFont. Both models receive the true length, instrument palette and first meter after the prompt. No model is given the next notes. The playback gain is shared across the three takes for a given opening.

I sampled six of the 48 existing continuation pairs with seed 1491 and randomly assigned all six permutations of the labels across the sets. I ranked the anonymized takes for continuity, development of a recognizable phrase and clarity of the parts. I also guessed which came from the recording. The [notes](../data/research/listen/set-one/notes.json) and [18 audio digests](../data/research/listen/set-one/excerpts.json) were saved before looking at the [key](../data/research/listen/set-one/key.json). This qualitative exercise has one listener. Some of these models and their other outputs were already familiar.

| Set | Validation index | Preferred first → last | Guessed recording |
|---|---:|---|---|
| 1 | 256 | Recorded, 66M, 29M | Recorded |
| 2 | 20 | Recorded, 29M, 66M | Recorded |
| 3 | 550 | Recorded, 29M, 66M | Recorded |
| 4 | 320 | 66M, Recorded, 29M | 66M |
| 5 | 376 | 66M, Recorded, 29M | 66M |
| 6 | 235 | Recorded, 66M, 29M | Recorded |

Set five is instructive. I liked the guitar phrase, short stop and answer. Looking at the score afterward, the **66M** player wrote a 19-note overdriven guitar part in bar 18 and ten notes in bar 19. It retrieved exactly these two parts in bars 22 and 23. The bass and oboe change, and the second guitar drops out. A convincing four-bar callback gets no credit on our distant-return metric. In the [longer excerpt](../data/research/listen/overdrive.mp3) the guitar keeps piling on notes. The last four generated bars contain 310 guitar notes, up from 49 in the first four. There is a short break, then the part gets so busy that individual attacks blur together.

I removed the prompts after expanding references and [screened the full 32-bar continuations](../data/research/lines-rollout.json) against the 14,827 training songs. None of the 342 eligible 16-attack or 336 eligible 24-attack windows in that 66M continuation matched a training line under the timing and transposition check below. Across all 48 continuations, 24-attack matches appeared in five recorded pieces, four 29M and one 66M. All six openings also passed the stricter eight-bar overlap screen. These tests can miss altered versions or shorter quotations.

```bash
python -m experiments.listen_blind data/research/{score,scale}/rollout \
  --out data/research/listen/set-one --renderer "$AUDIO_PYTHON"
python -m experiments.rollout_audit data/research/{score,scale}/rollout \
  --out data/research/lines-rollout.json
python -m experiments.listen_page data/research/listen/set-one \
  --out data/research/listen/blind.html
```

Use the Python environment from `experiments/render.py` for `AUDIO_PYTHON`. Rebuilding with the original key preserves the order. A fresh study needs a new directory and its own listening notes before building the page.

#### Separate openings for the next comparisons

I reserved different songs for each listening question before hearing the takes. Starting with seed 1491, take the next integer whose six draws from the sorted 48 opening IDs have no overlap with earlier sets. Use the same three-way comparison with the recording, shared gain and eight-second lead-in. Save a ranking and a guess at the recording before revealing any source labels for a set. No test songs enter this exercise.

| Set | Selection seed | Control | Candidate |
|---|---:|---|---|
| One | 1491 | Score 29M | Scale 66M |
| Two | 1492 | Score 29M | Expanded 29M |
| Three | 1499 | Scale 66M | Long 66M |
| Four | 1505 | Scale 66M | Large 125M |
| Five | 1543 | Score 29M | Profile 29M, sampled at the start |
| Six | 1612 | Score 29M | Forecast 29M |
| Seven | 27141 | Scale 66M | Wide 66M, extra screened MIDI |

This keeps repeated listening to the same song from giving away the recorded version. Differences between sets also reflect the different music. Compare the two models **within** a set. The test only covers the first 32 seconds after the prompt, so listen further into examples with particularly clear callbacks or failures.

**[Set two](../data/research/listen/blind-two.html)**. I listened through all 18 clips. I guessed the recorded continuation four times and preferred Score over Expanded four times. Score was my first choice four times and the recording twice. I saved the [rankings, notes and guesses](../data/research/listen/set-two/notes.json) before checking the [key](../data/research/listen/set-two/key.json). The SHA-256 of those notes is `679e23597592836e0950bfa492e719014191eb721bb5319ac5a7017fdbb8fe06`.

| Opening | Validation index | Preferred first → last | Guessed recording |
|---|---:|---|---|
| 1 | 635 | Score, Recorded, Expanded | Expanded |
| 2 | 164 | Score, Recorded, Expanded | Score |
| 3 | 439 | Recorded, Expanded, Score | Recorded |
| 4 | 564 | Recorded, Expanded, Score | Recorded |
| 5 | 291 | Score, Recorded, Expanded | Recorded |
| 6 | 102 | Score, Expanded, Recorded | Recorded |

In [5B](../data/research/listen/set-two/05-b.mp3) the guitar dies away and a slower string line grows out of the break. The 29M Score continuation starts at 0:08. The meter moves from 12/8 through 6/8 and 3/8 into 4/4. The guitar falls away after bar 19. In bar 21 (0:14.25–0:16.25) the drums have the only new attacks. One bass and six string notes carry in from bar 20, some lasting until 0:18.25. There are four new string attacks in bar 22 and 25 in bar 30. The [recording](../data/research/listen/set-two/05-a.mp3) makes a much more literal loop. In [4C](../data/research/listen/set-two/04-c.mp3) I preferred Expanded over Score for its low guitar and the rest before a swell. The [recording](../data/research/listen/set-two/04-b.mp3) brings the opening back unmistakably around 0:32.

I also listened to the [full 32-bar 5B continuation](../data/research/listen/return-strings.mp3). The meter returns to 12/8 at 0:20.75. The choir enters around 0:54 and the guitar comes back around 1:09. The rapid pulsing texture in the second half obscures the line. All 32 generated bars were written out, without a single repeat sign. None of the 112 eligible 16-attack or 151 eligible 24-attack windows matched a training line under the transposition screen. The clip stops at the continuation boundary, partway through the planned 65 bars.

#### More updates or more parameters?

The 66M player made better use of an opening but finished fewer pieces and produced more extreme clusters. [Generating Piano Music with Transformers](https://arxiv.org/abs/2511.07268) also finds that likelihood and listening judgments need separate checks. Test two more allocations of compute. Train each from initialization seed 37. Keep the 8,192-row representation, eight windows per update, shuffled example order, 300 warmup steps and peak learning rate fixed. The cosine schedule runs to the end of each run.

| Run | Parameters | Layers × width | Updates | Windows seen | Physical batch |
|---|---:|---|---:|---:|---:|
| Scale | 65,942,507 | 12 × 640 | 11,000 | 88,000 | 4 |
| Long | 65,942,507 | 12 × 640 | 22,000 | 176,000 | 4 |
| Large | 124,918,251 | 16 × 768 | 11,000 | 88,000 | 2 |

These are approximate alternatives at similar parameter-times-example budgets. The extra attention work, sequence padding and gradient accumulation can give them different runtimes. Large uses `--order-batch 4` so reducing the physical batch does not reorder the windows. Long changes the schedule from the beginning. It is an independent pretraining run.

* Compare each best full-validation checkpoint with Scale. Show the final loss curve too, so that choosing an early checkpoint cannot hide overfitting. Use paired bits per sounding note, including the 816-song overlap screen. Reuse the 128-song opening ablation above, with newly written pitches scored separately.
* Regenerate Scale alongside each candidate on the 32 development seeds. Include unmodified sampling, the +1.5 distant bonus with 1.5 prior-use cost, and that policy together with the instrument-specific [chord adjustment](#can-a-player-stop-adding-pitches-without-a-hard-limit). The Long study also isolates the chord adjustment on its own. Check completion, sustained returns, repeated cycles, 13-pitch clusters, density and training overlap. Listen on the four independent seeds. No seed from the confirmation panel enters selection.
* The saved plans are `long/check-study.json` (SHA-256 `bde49cc420b57eecc2b61339c27994573c1d161fd65c461b439e2ef7f949875c`) and `large/check-study.json` (`d296ae1660371876b6cb1016d53d0790e11758c5038d16d571f4fd791250da97`). A folder suffix identifies the planned training budget, while each panel records the actual selected step.

#### Does the next pitch depend on a particular old note?

The context ablation can penalize the model simply for receiving an unusual history. A second test keeps the history length fixed. In 128 validation songs outside the overlap set, find a pitched part that starts with at least three of the same attacks as a part played at least 32 bars earlier. Require no such start in the intervening 31 bars. Give the model the next onset and withhold the pitch. The trial is selected without checking that pitch. Change the corresponding old note by a semitone. As a control change the same pitch, at the same onset on the same instrument in the same meter, in a different old bar within eight bars of the source. It must follow the same number of notes but a different pattern. Neither edited part can have been retrieved since it was played.

Balance upward and downward edits and which of the two sources is older. Use 64 songs to select the attention head whose restoration at the current query recovers the most probability of the old pitch. Score that head on the other 64. On those same songs, measure the effect of replacing only the original note's cached keys and values at the query in every layer. Compare the loss of probability of the original pitch and the gain for the altered pitch against the matched edit. This tests a particular form of distant recall on eligible songs. It cannot show that the model decides when to write the return.

The 29M model selected layer 7, head 5. On the other 64 songs it directed 26.84% of attention to the specific note and 0.73% to the control, 49.84 and 49.88 bars back on average. In 54 of these songs the recorded next pitch agreed with the old one. Maximum replay discrepancy was below 0.000009. [Explore the complete intervention](inside-the-transformer.html#recall)

| Intervention | Original pitch | Pitch a semitone away | Recorded next pitch | Total variation from unmodified |
|---|---:|---:|---:|---:|
| None | 79.94% | 0.54% | 77.67% | 0.00% |
| Shift control | 79.85% | 0.73% | 77.27% | 1.24% |
| Shift matched old note | 55.64% | 21.71% | 55.65% | 25.92% |
| Keep edit, restore one head | 79.02% | 0.73% | 76.93% | 1.13% |
| Keep edit, restore old note's keys and values | 80.43% | 0.52% | 78.07% | 0.68% |

Restoring this single head recovered 23.38 percentage points of probability for the original pitch [15.97, 31.51]. Restoring one position's cached keys and values across all layers recovered 24.79 points [17.20, 32.91]. Each intervention was run separately on the edited history at the prediction itself. A near-complete recovery does not imply that this head is necessary on every song.

```bash
python -m experiments.distant_note --weights data/research/score/best.pt \
  --out data/research/score/distant-note.json
python -m experiments.distant_note --weights data/research/scale/best.pt \
  --against data/research/score/distant-note.json \
  --out data/research/scale/distant-note.json
```

In generated seed 19, 14 predictions met the same conditions with no simultaneous following pitch. We verified all 3,452 rows of a newly generated copy against the original sample, including the complete score archive and MIDI digests. Both directions of the edit at bar 28 moved the last bass pitch of bar 100 from E1 to G♯1. These were the only two changes among 28 trials. The selected head and the intervention on the source's keys and values each reversed both, with no new changes. For E2 to F2 in the source, P(E1) fell from 62.33% to 58.12% and returned to 60.82% after restoring the head. P(G♯1) was only 0.78% after the edit. The random draw explains why a small shift can be audible. Only the single answer pitch was resampled. [Listen to three matched pairs](../data/research/listen/c11-long-answer.mp3)

To find out which part of the readout matters, keep the same held-back songs and frozen head. In **both directions** between the original and changed histories, replace one source key, its value, both, all other positions' values in that head, or the same position's values in all other heads. Restore the entire head as a check. Only the last query is recomputed in higher layers. A value intervention leaves the selected layer's attention weights unchanged. Key and value effects can interact.

| What moved between histories at layer 7 | P(original pitch), original → edited history | P(original pitch), edited → original history |
|---|---:|---:|
| Nothing, recipient unchanged | 55.64% | 79.94% |
| Head 5, old note's value only | 80.73% | 63.37% |
| Head 5, old note's key only | 59.77% | 81.26% |
| Head 5, both | 79.47% | 59.72% |
| Head 5, values of all other positions | 55.37% | 80.08% |
| Other heads, same position's values | 59.50% | 78.99% |
| Head 5, full output | 79.02% | 60.24% |

Replacing a single 64-dimensional value recovered 25.09 percentage points [17.64, 33.26]. Reversing the transfer cost 16.58 points [10.49, 23.41]. Restoring the key moved average attention on that position from 32.96% to 26.93% while recovering only 4.13 points. Once a matching phrase had begun, the content read from that specific old note carried much of the pitch effect. This is a follow-up on the same 64 songs, with no new head selection. A spliced activation can put the network in a state it would never reach on real music. [Try both directions](inside-the-transformer.html#recall)

The larger model selected layer 9, head 6 independently on the same discovery songs. On the other 64 songs its attention to the matching old note averaged 28.27% versus 2.18% at the control. Original-pitch probability was 83.01% clean, 83.32% with the control edit and 54.71% with the source edit. Restoring the whole head gave 76.22%, the value alone 77.59%, the key alone 57.29%, and the source position across layers 83.59%. Reversing the value transfer reduced clean probability to 75.57%. Across models the control-to-source edit effect grew by 4.40 points [−1.14, 10.08]. This supports a similar mechanism in both sizes and leaves the size difference uncertain.

```bash
python -m experiments.note_path --weights data/research/score/best.pt \
  --probe data/research/score/distant-note.json --out data/research/score/note-path.json
python -m experiments.recall_audio --weights data/research/score/best.pt \
  --probe data/research/score/distant-note.json \
  --sample data/research/score/recreated/sample-19.score.npz --out data/research/score/recall-19
```

#### Can it anticipate a return before the first pitched part?

The distant-note intervention starts after at least three attacks. Here we stop **before any pitched track in the bar**, including its program. Give the model the recorded history, song length, palette, current meter and any drums already played in this bar. Condition on a pitched entrance, marginalize over all legal pitched programs, then over each program's legal reference lags. Use temperature 1 and no extra biases. The outcome is a specific decision, whether the first pitched part exactly reuses a part last heard at least eight bars earlier. A different voicing of a theme can be an excellent musical return and still count as a new part.

* Evaluate bars 9 through 64 in a fixed random sample of 128 validation songs with at least 32 bars and an eligible pitched entrance, excluding exact eight-bar overlaps. Average within songs first. The primary metric is Brier score for this decision after at least four bars with no distant pitched retrieval by **any** instrument. Also report observed and predicted frequencies, the same measurements for all entrances and bits for the exact program and lag.
* Separately find 128 examples, one per eligible validation song, where a four-bar phrase returns after contrasting music. Require at least 50% attack overlap in the first bar, below 50% in the aligned previous bar, and an average of at least 65% across the four bars. Pick a control entrance in the same piece, same meter, same position in a four-bar cycle and at least eight bars after the source. Its first bar and four-bar average must each share at most 35% with the source. Prefer the nearest control. Compare the model's total probability of choosing one of the source bar's exact pitched parts at the two entrances. Map a reused source to its most recent legal name. Also show the fraction of these pairs where it favors the real return. This is a selected contrast, not the prevalence of returns.
* Score the 29M and 66M models on identical prefixes and bootstrap their differences by song. Check the header-only arranger on the same examples without any pitched note history. Exclude models that see an outline or a profile extracted from the future. This tests a forecast after percussion and before melody or accompaniment. It does not measure unconditional song quality.

The Score model assigned a mean probability of 2.20% to a distant first part after a gap, against an observed 4.84% over 3,475 entrances in 128 songs. The paired shortfall was 2.64 points [1.72, 3.62]. Brier score was 0.03962 and joint cost 1.180 bits. For all 6,970 first pitched entrances the model forecast 16.30% versus 20.32% observed, with Brier score 0.07316 and 1.274 joint bits.

On the distinct matched comparison the source parts received 6.56% at a real return and 3.47% at the control. The difference of 3.09 points [−0.28, 6.42] was positive in 93 of 128 pairs. The real return came second in 93 pairs, winning 70 of those and 23 of the 35 where it came first. The mean advantage was 4.41 points when it came second and −0.42 points when it came first. Position or other changing features may contribute. The paired samples were chosen **using the future music** for this particular comparison, so the observed rates of 42.97% and 2.34% cannot be used to judge calibration. The ordinary random sample above serves that purpose.

```bash
python -m experiments.entry --weights data/research/score/best.pt --out data/research/score/entry.json
python -m experiments.entry --weights data/research/scale/best.pt \
  --out data/research/scale/entry.json --against data/research/score/entry.json
python -m experiments.entry --arranger --weights data/research/arranger/best.pt \
  --out data/research/arranger/entry.json --against data/research/score/entry.json
```

At 66M, the probability of a distant first part after a gap rose from 2.196% to 2.297%, a difference of +0.101 points [−0.122, 0.389]. The observed average was 4.837%. The Brier score fell from 0.03962 to 0.03889, a difference of −0.00073 [−0.00204, 0.00050]. Across **all** 6,970 entrances the Brier score improved from 0.07316 to 0.06776 [change −0.00831, −0.00283]. The larger model distinguished the 128 chosen returns from their control in 95 cases. Its mean probability difference was 3.76 points [0.52, 6.94]. The *change* in that difference from 29M was only 0.67 points [−1.30, 2.53]. Scaling improved aggregate prediction, with little evidence so far for the specific first return after a gap. [Compare the three questions](inside-the-transformer.html#entry)

#### What if the instrument or starting beat changes?

The four-bar detector requires aligned bar lines and matching instrument IDs. An exploratory second test looks for a repeated line across two or more bars, starting anywhere. [Collins and colleagues](https://www.tomcollinsresearch.net/pdf/collinsEtAlAES2014.pdf) discuss translations of musical note sets. Our test is narrower. Select the highest pitch at each onset separately by program. Keep windows of 8 or 12 attacks spanning at least three quarter notes, with no gap over two quarter notes, and at least four distinct pitch classes. Compare exact relative onset times and semitone intervals, independent of meter, program and starting pitch. A match requires at least eight bars between starts and at least four quarter notes between the earlier last attack and the later first attack. The most recent matching window must qualify, which excludes continuous repetition of the same line. A new performance has to match this upper envelope exactly. Accompaniment qualifies, and an ornament can break a match.

Coverage counts each later program onset in the matching windows once as a proportion of all pitched program onsets, then averages across pieces. These are through bar 64 with unfinished pieces retained. The final column allows a different instrument or a constant transposition, including octaves. It does not imply a change of key.

| 12 attacks | Pieces with a return | Coverage | Pieces with a changed instrument or transposition |
|---|---:|---:|---:|
| Validation, 844 | 90.2% | 15.47% | 21.6% |
| Score | 10/32 | 0.89% | 0/32 |
| Outline | 16/32 | 2.46% | 2/32 |
| Vertical | 13/32 | 2.96% | 1/32 |
| Score with distant bias and repeated-use penalty | 28/32 | 11.88% | 1/32 |
| Outline with distant plan +4 | 24/32 | 11.67% | 1/32 |

```bash
python -m experiments.motif --reference data/research/validation-motifs-64.json \
  data/research/{score,outline,vertical}/development \
  data/research/{score/fresh-11000,outline/phrase-11000}
```

#### Does a recognizable line change on the way back?

Listen to four short comparisons from Echo with the +4 plan bonus. Each file plays four bars of music, four bars from the intervening passage and four from the return. The three excerpts are separated by a short silence. These are selected examples.

* [Piano figure, bass break, piano with drums](../data/research/listen/return-echo-19.mp3). The different accents on the return are easy to hear. The piano keeps 16 of the original upper attacks. This is development seed 71019.
* [Strings](../data/research/listen/return-echo-14.mp3) · [Full player for Mineral](../data/research/listen/mineral.html) · [MP3](../data/research/listen/mineral.mp3). In seed 71014 the first and third excerpts begin at 0:44 and 1:32. The strings share 20 top pitches on matching ticks. In the third bar of the phrase a C♯5 moves to D5. The piano and saxophone around the line are easier to hear than that one change. The full piece makes a bigger break at 2:10.
* [Guitar, voices and brass](../data/research/listen/return-echo-4.mp3) · [Full player for Mosaic](../data/research/listen/mosaic.html). In seed 71004 the guitar keeps picking underneath the changing chords. It passed the contrast check but I still hear much the same pattern throughout.
* [Guitar and synth](../data/research/listen/return-echo-8.mp3). Seed 71008 goes back to much the same buzz after the piano break. There are several pitch changes at the very end.

Keep the original four-bar sustained-return test. Within each passing triple, look for a pitched program sharing at least eight upper attacks at the same time and pitch, spanning three bars and four pitch classes. The two outer passages must match in meter and their upper attacks must have a Jaccard similarity of at least 0.65. At most a quarter of those shared attacks can remain in the intervening four bars on this instrument, even after shifting by whole bars with wraparound. Count a change only when a pitch differs at the same time. An extra note, a mute or a change in velocity alone is insufficient. The upper note can be part of a chord or accompaniment. These numbers say little about the direction of the melody or how satisfying a change sounds.

| Sampling | Shared line by 32 | With a pitch change by 32 | Shared line by 64 | With a pitch change by 64 |
|---|---:|---:|---:|---:|
| Validation | 206/844 | 99/844 | 600/844 | 435/844 |
| Score | 0/32 | 0/32 | 1/32 | 1/32 |
| Scale | 1/32 | 1/32 | 2/32 | 2/32 |
| Score with distant bonus and revisit cost | 9/32 | 2/32 | 15/32 | 6/32 |
| Scale with the same adjustments | 7/32 | 2/32 | 11/32 | 5/32 |
| Dynamics with the same adjustments | 9/32 | 4/32 | 14/32 | 7/32 |
| Binding with plan bonus +4 | 7/32 | 1/32 | 17/32 | 9/32 |
| Echo with plan bonus +4 | 8/32 | 3/32 | 17/32 | 10/32 |

Use the full panel as denominator and require enough complete bars for each horizon. The 39-bar Mosaic qualifies for the 32-bar comparison only. The rows come from the Scale, Dynamics and Echo paired reruns. This is an exploratory measure developed after hearing the earlier pieces. [Bar numbers and substitutions](../data/research/return-line-1.json) · [Analysis code](../experiments/return_line.py)

#### Could the line come from a training song?

A complete bar match can miss a part that crosses the bar line, moves to another instrument or shifts in pitch. Inspired by [Yin and colleagues' work on originality](https://eprints.whiterose.ac.uk/id/eprint/190005/), we search for much longer passages in the upper envelope of each pitched program. Encode exact consecutive gaps and semitone steps for each eligible 16- or 24-attack window. Compare directly against every position of every program in all 14,827 training songs. The query windows have the same rhythm, range of gaps and pitch-class requirements as above. The source may cross a different number of bars. Each hit retains a witness and the number of training songs with that sequence. Coverage counts each matched program onset once, then averages over all songs, including zeros. Here we use up to 128 complete bars.

| Sample | Pieces with a 16-attack hit | 16-attack coverage | Pieces with a 24-attack hit | 24-attack coverage |
|---|---:|---:|---:|---:|
| Random validation songs with no eight-bar match | 44/128 | 4.383% | 26/128 | 3.581% |
| Score | 6/32 | 0.241% | 2/32 | 0.200% |
| Score with distant bias and repeated-use penalty | 7/32 | 0.411% | 4/32 | 0.394% |
| Outline | 3/32 | 0.158% | 1/32 | 0.084% |
| Outline with distant plan +4 | 2/32 | 0.104% | 1/32 | 0.035% |
| Vertical | 4/32 | 0.680% | 1/32 | 0.182% |

These are flags for listening and review. Common accompaniment, familiar tunes and alternate arrangements can all trigger the check. The validation results show why a positive match alone cannot establish memorization. A missing match gives little assurance about shorter quotations or a phrase with ornaments.

The second version of the line analysis retains the last bar of each cached song. Its length is stored externally. A generated sequence without an end marker still excludes its potentially unfinished last bar. This correction added one validation song to the 12-attack return count. Rerunning the overlap scan over the full training split left all 814 generated records in 30 panels unchanged, including the witnesses. The 128 validation pieces had the same counts with slightly different coverage. [Corrected overlap scan](../data/research/lines-inclusive.json)

```bash
python -m experiments.line_overlap --out data/research/lines-reference.json \
  data/research/{score,outline,vertical}/development \
  data/research/{score/fresh-11000,outline/phrase-11000}
```

#### Can a smaller transformer handle the arrangement?

[A Multi-Scale Attentive Transformer](https://arxiv.org/pdf/2305.16592) combines note, bar and track features. [PhraseVAE and PhraseLDM](https://arxiv.org/pdf/2512.11348) use a sequence of compressed phrases. Our experiment tests an explicit separation suggested by the continuation results above. The arranger generates length, instruments, meter, entrances, exact part references and the ending. It never sees pitches, velocities, durations or counts of notes. It is an independent causal transformer with six layers of width 256. Strip NOTE rows *after* windowing, retain the original length buckets for data order, and start both models from random weights. Only the denominator of its loss uses the number of sounding notes.

At inference we first sample the full arrangement. The previously pretrained Score or Vertical player then receives each entrance as it arrives, choosing whether to continue a new part or stop. On stopping it uses the next header from the arranger. Future headers are invisible to the player. There is no supplied song, fitting on generated music or fine-tuning. Giving both players an identical saved arrangement lets us isolate how they handle the same returns.

The arranger's own validation cost omits all note content. Do not compare it to a whole-song loss. To assess the combined system, split the player's event distribution into NOTE versus all possible exits, then the conditional distribution over exits. Keep the binary decision and all written-note fields. Replace the exit identities and header fields with the arranger's probabilities. Check that the same split with the original probabilities reproduces the player's unmodified likelihood.

Before evaluating this model, fix the 32 development seeds, temperature 0.95 and the same 8,192 row budget on the complete realization. Retain every truncated sample. Compare sustained returns by bars 32 and 64, completion, cycles, and coordination of simultaneous instruments against Score. Also compare the fraction of pitched parts that are new and those retrieved from at least eight measures earlier. The risk is that a pattern of entrances looks plausible but recalls a part in the wrong harmony. Listen to the usual four separate seeds and measure overlap with training songs.

```bash
python -m experiments.colab --view score --out data/research/my-arranger \
  --arranger --width 256 --layers 6 --steps 11000 --micro 4 --effective 8 --gpu L4 --temporary-optimizer
python -m experiments.arranger_panel --arranger data/research/my-arranger/best.pt \
  --plans data/research/my-arranger/plans --player data/research/score/best.pt \
  --out data/research/my-arranger/score --panel development --batch 4 --threads 1
python -m experiments.heldout --weights data/research/my-arranger/best.pt data/research/score/best.pt \
  --names arranger score --out data/research/my-arranger/validation.json
python -m experiments.paired_loss --control score --candidate arranger+score \
  --results data/research/my-arranger/validation.json --out data/research/my-arranger/comparison.json
```

In the validation file, `combined` holds the joint scores. The `headers_only` entry contains a partial cost. The paired comparison samples whole songs with replacement 5,000 times and divides each difference in total bits by the sounding notes in that draw. It checks matching song order, counts, precision, corpus, overlap exclusions and split. A fixed `--sample 64` development run scores the same 64 whole validation songs without eligible eight-bar overlaps. Subsampling is disabled for test.

At 11,000 updates the 6.55M arranger alone cost 0.17664 bits per sounding note over 844 validation songs. On the 828-song screened comparison, substituting it for the 29M player's own header predictions improved total cost from 1.69588 to 1.69121. The paired change was −0.00467 [−0.00563, −0.00371], with 525 songs improved. Substituting it for 66M instead raised cost from 1.65414 to 1.65649 [change +0.00136, +0.00336], with only 330 songs improved. For the latter comparison we joined the FP32 role costs from the verified Scale and Arranger runs by song after checking identities, counts and exclusions. Rerunning the common 29M control on the L4 changed no song by more than 0.000002 bits per note.

The arranger predicted 2.16% for a distant first entrance after a four-bar break. Its Brier difference from 29M on these entrances was +0.00083 [−0.00059, +0.00230]. Among 32 complete plans or plan prefixes, 30 chose EOS. The mean per-song rate of pitched reuse was 14.92%, the median 8.33%. The mean for distant parts alone was 4.43%. Those are decisions in the plans before the player tries to fit them into the event budget.

With the same 66M player we rendered the four separate listening seeds. [Seed 42, after the break](../data/research/listen/arranger-42.html), finishes all 76 bars. At 1:06 the horns leave a syncopated guitar exposed, an effective change of texture. The long final repetition works less well to my ear. Seed 19 reached only bar 82 of 138. None of the four rendered scores matched a four- or eight-bar training window in the exact scan. This small panel illustrates what the player can do when the decision to repeat is taken elsewhere.

On the registered 32-seed panel we checked the same 32 plans against both players. The 29M and 66M players reached the last planned header in 26 and 25 cases and generated a proper ending in 25 and 24. With the arranger, each made a sustained return by bar 64 in 2 of 32 cases. The end-to-end models did so in 1 and 2. This does not support a large improvement to form from separating the arranger. One 66M realization put 68 different pitches on the same instrument at one time. Attacks with at least 13 pitches accounted for 4.74% of its panel’s pitched notes. The same seed need not produce the same piece under a different factorization.

#### Musical coordinates

[Rotary Informational Embeddings](https://proceedings.mlr.press/v318/schon26c.html) found that adding musical coordinates to rotation-based attention improved predictive performance on Lakh and POP909, particularly on longer sequences. [BEAT](https://arxiv.org/pdf/2604.19532) explores the related idea of grouping events by musical time in piano music.

We test this with three versions of the same decoder. The default uses ordinary token distance. The clock variant devotes 16 of each head’s 32 rotary pairs to token distance, eight to bar distance, and eight to positions within the bar. The pitch variant uses four of the grid pairs for pitch differences with periods of 6, 12, 24 and 128 semitones. Drums and header rows receive no pitch rotation. This mixes coordinates inside each head, which differs from the per-head strategy in the first paper.

The attention mask and cache still advance in token order. Only consumed events supply coordinates. Moving from one instrument to another can move the notated time backward without exposing a later token. Tests compare streaming and full-sequence predictions and check that changing a suffix leaves its prefix unchanged.

### Does the model hear the end coming?

An end token and a musically satisfying ending are different measurements. We compare the bar containing the final pitched onset to an interior played bar. In the 844 validation songs, median pitched attack density in that final bar is 47% of the preceding four bars. The median duration of the last pitched attack is one beat, and the median space to the barline is 2.5 beats. The corresponding interior medians are 100%, half a beat and half a beat. These are separate medians over defined values. We exclude cut-off generations from the ending descriptors and keep them in the completion rate.

To look inside the model, we find the first newly written pitched note in the final bar and the same type of note 16 bars earlier. Both bars must have the same meter. We switch only the countdown embeddings for the consumed detail events in that bar between “last bar” and “at least 17 bars left.” We keep the entire musical history, plan, onset, pitch and velocity fixed, then measure the probability of holding this note for a beat or more. This is a local intervention on a learned input. The changed countdown deliberately disagrees with the original plan. It does not show how an entire ending would sound.

At step 4,000 the experiment selected the first layer’s feed-forward block on 32 eligible validation songs. On the other 32, the probability of holding this note for a beat or more was 59.2% with the distant ending signal and 63.7% with the actual last-bar signal. Restoring that one block’s output at the query raised it to 62.2%. The same block ranked first at steps 1,000 and 7,000. At step 10,000 a different component ranked first. A localized effect can move during training.

The [ending comparison](../data/research/listen/index.html#ending) tests the first block during generation. We resampled the last four bars of 31 development songs at step 4,000. Each branch used the same fresh seed. In one branch the model read its real countdown. In another we hid the final four countdown values. In a third we kept the countdown hidden and restored only that block's output from a parallel pass over the branch's **own** notes. All branches kept the original length and grammar. To avoid inflating the blind branch's final bar, we let a request to start another bar at the limit count as an ending in all three branches.

The blind branch ended 31 of 31 songs, the ordinary countdown 30 and the restoration 29. On jointly completed pairs the full countdown reduced final-bar pitched attacks by 19.6 on average (95% paired bootstrap interval 11.2–29.3). Restoration reduced them by 15.4 (6.2–25.9). These are different subsets. In the linked example, restoration recovered the pitches, instruments and attack times. Eight durations and one velocity still differed. This selected case illustrates one mechanism and is unusually close to the ordinary countdown.

### Inspecting the transformer

The [interactive study](inside-the-transformer.html#trace) includes direct interventions. To trace a real note, we select a repeated eight-event cue on a validation song and shift the earlier continuation by one semitone. A control changes an identical note after a different cue. The final pitch distribution is conditional on the actual onset and instrument.

For each of 64 attention heads, we restore its clean output at the final query, holding earlier activations fixed in the altered context. We choose a head on 32 songs and measure its effect on 32 others. Separate interventions change only the attention weights, all values, the value at the earlier continuation, or every other value. The fast replay shares earlier keys and values across all interventions. We cross-check it against full forward passes with hooks.

In v2, the selected head was layer 7, head 2. On the second half of the songs, restoring only the 64-dimensional value at the earlier continuation raised original-pitch probability from 49.0% to 79.1%. Restoring only the weights reached 52.8%. These results show a route for pitch retrieval on matching cues. They do not establish that the model chooses when to bring back an entire section.

### Steering the recall heads

We also tested whether this circuit can bring a phrase back during generation. The control applies a gradually increasing cost to programs that have yet to enter. The altered model adds a positive bias to the attention logits of a particular earlier measure, starting at bar 21 for eight bars and repeating every 32 bars. For example, events in bar 21 can more easily read bar 5. The sampler still writes every note. Before the first cue, each altered output must have exactly the same event rows as its control.

On the 29 development seeds that reached the cue with pitched source material, adding 12 to heads 2 and 4 in layer 7 raised average aligned note overlap with the earlier passage from 12.36% to 29.09%. The increase was 16.73 percentage points, with a paired 95% bootstrap interval of 9.89 to 24.19 points. Across all 32 seeds, four passed the sustained 32-bar return test, compared with zero in the instrument control. This is exploratory. The schedule specifies when and where to look back, so a successful cue does not show that the model planned a return.

For comparison, multiplying the output of head 2 by 1.5 throughout generation increased short loops to 27.5% of analyzed bars on average, up from 6.3% in the control. One piano example repeated the same onsets, instruments and pitches for 43 consecutive bars. We rejected global gain.

We tested each member of the pair separately at the same strength. Aligned overlap reached 17.08% for head 2 alone and 14.66% for head 4 alone. Across these seeds the two-head result exceeded the sum of the individual improvements by 9.70 percentage points, with a paired bootstrap interval of 2.57 to 16.76 points. This includes all downstream effects of letting the models generate different histories.

To check the effect on [unmodified music](inside-the-transformer.html#pair), we used 64 further validation songs, excluding the previous head tests, pitch intervention songs and exact overlap with training. The 60,269 returning note targets incurred 0.95 extra bits per note with head 2 disabled, 0.49 with head 4 disabled and 2.10 with both disabled. Pitch contributed 1.02 of the 2.10 bits. For the 16,679 previously unseen targets, disabling both reduced the cost by 0.15 bits. A target counts as returning when the same onset, program and pitch occurred in an earlier bar. These estimates give each song equal weight.

### Following a bad drum intro

The [listening room](../data/research/listen/index.html#drums) compares three continuations of a difficult intro. The deduplicated model at step 19,000 generated three silent bars and 94 consecutive bars with drum attacks only. The first pitched note arrived in bar 98. Its pitched loop score over the song was just 2%. Two of 844 validation songs had even 16 consecutive bars of drum attacks with no pitched onset. The longest such stretch in validation was 37 bars.

Replaying the generated notes, we found that the program head assigned an average of 0.079% to all pitched programs together per attack after bar 8 through the first pitched entry. The estimate conditions on the actual note positions. We masked one attention head at a time throughout this replay. Removing layer 8, head 7 produced the largest increase, to 0.210%.

We then sampled 32 continuations of the first eight bars for each condition. All three groups used the same 32 new seeds and a 16-bar budget. The last condition subtracts 3 from the drum program logit until the first pitched entry.

| Intervention | Any pitched entry | Pitched attacks in at least four bars |
| --- | ---: | ---: |
| Original model | 8/32 | 7/32 |
| Remove layer 8, head 7 | 18/32 | 11/32 |
| Temporary drum penalty | 32/32 | 30/32 |

These are repeated samples of **one** intro, chosen because it sounded stuck. The strongest intervention sometimes produced another repetitive ostinato. Neither the ablation nor the penalty is enabled by default.

### Testing the score memories

The score replay recomputes probabilities from the saved generation. We compare hidden vectors against those captured during incremental sampling and verify the probability of the chosen part at every track header. With the generated prefix and legal choices fixed, we can then disable the part summaries, bar summaries or outline projection independently.

A separate intervention samples one position per eligible validation song outside the exact-overlap set. It selects a pitched reference followed immediately by a new pitched track whose first attack coincides with a note in the reference. We shift the part by a semitone up and down **only in the vector retrieved at that moment**. The control applies the same two shifts at the previous retrieval of the same original part, at most 32 bars earlier. Both the actual notes and the reference tokens stay fixed. We test whether the next instrument's pitch probabilities move in the direction of the shift. Selection does not require the two instruments to play matching pitches.

### Why longer loops appeared

A repeated part can perpetuate itself. In the validation scores, a pitched part that follows a newly written part on the same instrument is a reference 14.1% of the time. After eight consecutive references that rises to 94.3%. These rates condition on the instrument playing in consecutive bars of the same meter. A gap resets the counter.

We tested three ways of encouraging references at step 4,000. Adding 1.5 to all reference logits put 48.6% of analyzed bars in short loops. Limiting the bonus to parts last heard at least eight bars ago made phrases come back after contrast, but longer loops appeared. We then charged 1.5 per previous distant reuse of the same original part, up to three reuses. This cost follows the original part through chains of references. Each row below uses the same 32 development seeds.

| Steps | Decoder | Returns in first 32 bars | Returns in first 64 bars | Short-loop share | Longer-loop share |
|---:|---|---:|---:|---:|---:|
| 4,000 | Base | 0 | 3 | 3.1% | 0.0% |
| 4,000 | Distant bonus | 6 | 16 | 1.5% | 12.0% |
| 4,000 | Bonus and reuse cost | 6 | 13 | 2.2% | 4.0% |
| 7,000 | Base | 0 | 1 | 1.8% | 0.0% |
| 7,000 | Distant bonus | 8 | 11 | 1.8% | 15.0% |
| 7,000 | Bonus and reuse cost | 5 | 11 | 2.0% | 0.5% |
| 11,000 | Base | 0 | 1 | 0.9% | 0.4% |
| 11,000 | Bonus and reuse cost | 9 | 16 | 0.5% | 0.8% |

Returns use the sustained test below. A longer loop repeats a 5–32 bar block at least three times with mean overlap of at least 0.80 in every pair of the three adjacent blocks. Only the repeated bars count, excluding any already counted as short loops. Listen to [the piano loop](../data/research/listen/piano-loop.html) and [the alternative ending](../data/research/listen/index.html#breakaway). All notes match until the piano in bar 29.

At 11,000 steps, Score spent 1.697 bits per note on all validation songs and 1.696 on the 828 without an exact eight-bar match. The base sampler completed 26 of 32 plans with an end-of-song token. The bonus and reuse cost brought this to 29 of 32. The improvement in returns came with weaker timing coordination (0.028 to 0.021) and more adjacent pitch classes in simultaneous notes (median 7.3% to 8.2%). Listen to [After the choir](../data/research/listen/organ.html), a selected complete 96-bar piece with the adjusted sampler. The organ pattern keeps returning even as the voices sustain for longer.

#### Can we rank the moments when a return should start?

The after-gap probability could be small for two different reasons. The model may recognize the right moments but underestimate how often they lead to a return. Or the model may fail to distinguish those moments. Use the same first-entrance predictions, excluding the separately selected contrast pairs. The primary ranking measure compares positive and negative entrances within the same song, averaging ties at one half and songs equally. Also pair each actual return with the nearest negative entrance at the same bar position modulo four within eight bars. Report the subset sizes. A pair is a diagnostic constructed with labels, not a feature given to the model.

For calibration, split the ordinary validation songs deterministically into two halves. Estimate one additive shift to the log odds on one half so the mean forecast matches its empirical frequency, weighting songs equally. Test on the other half, then swap. Keep exact zeros and ones fixed. Evaluate the held-back Brier change and compare the two model sizes on the same songs. Do this separately after a break and after recent distant retrievals. This post-processing check uses stored predictions with a supplied pitched entrance and an unknown program, before any free generation experiment. No model parameters change.

**These first comparisons were confounded.** In 77 songs with both kinds of entrance after a gap, the 66M model put higher probability on the actual return in 85.9% of within-song comparisons [81.9, 89.8]. Restricting controls to the same phase nearby gave 81.9% [73.2, 89.1] over 92 pairs in 69 songs. The corresponding 29M results were 86.7% and 82.6%. Neither difference between models was resolved. After a recent distant retrieval, 66M improved overall within-song ranking by 2.26 points [1.10, 3.50]. The narrower same-phase interval still included zero. See the corrected controls below.

There were 114 positives in 3,475 after-gap decisions. The pooled rate was 3.28%. The 4.84% used in the forecasts gives every song equal weight. On the two training halves, the 66M log-odds corrections were +1.13 and +0.97. In the held-back halves they moved the mean forecast from 2.30% to 4.81%, but the Brier score changed by only −0.00107 [−0.00322, +0.00101]. These paired intervals resample songs with their cross-fitted predictions held fixed. Replicating the mean rate is insufficient evidence of improved decisions. The score for recognizing a return also depends on which instruments have an eligible part available.

```bash
python -m experiments.entry_timing data/research/{score,scale,arranger}/entry.json \
  --out data/research/entry-timing.json
```

#### How much timing information is already in the current drum part?

Repeat the same forecasts immediately after the meter token. The first pitched instrument remains unknown. The model still sees the song's entire earlier history, including previous drums. In the original condition it also sees the drums of the current measure if present. Keep the legal choices and song identities identical. Check reconstruction against the stored entrance probabilities, and require identical forecasts in measures without drums. For the primary comparison restrict to entrances after a gap where drums have just played and at least one instrument has a legal distant part. Report within-song ranking and Brier differences. Include a baseline that guesses using only the number of available choices and one that detects a distant drum reference. This tests where the signal appears in a score with drums serialized first. It cannot establish how a real ensemble takes cues.

**Correction to the within-song comparison.** After a positive return the next four bars cannot qualify for the after-gap test. Of the 92 nearest same-phase negatives, 78 came four bars earlier, 12 came eight bars earlier, and only two came later. A rule favoring the later bar would win 90 of 92 pooled comparisons. Ranking by the fraction of all currently legal instrument and lag pairs that are distant reached 95.3% with equal song weighting. I withdraw the interpretation that the raw 82% demonstrates good timing. Keep those data only to show what went wrong. The unrestricted within-song ranking can also reflect how many old parts are available.

For a new diagnostic use the same 128 ordinary songs across models. Compare every positive first return to **other songs at the same bar** after the same gap condition. For the primary analysis require drums, at least one legal distant option, and a difference of at most five percentage points in the share of all legal program and lag pairs that are distant. Include all matching negatives. Average ties at half, weight cases equally within their song, then average the songs. Resample **songs**, recomputing the case and control weights together because a song can appear on both sides. Retain the timing and opportunity baselines. This exploratory comparison removes the earlier-bar advantage. The arrangements and instruments still differ across songs.

Of 109 actual returns at 2,386 eligible entrances in 115 songs, 105 returns in 71 songs had at least one match. Those 105 matched 1,184 comparisons. Here is how often the model ranked the actual return higher, with 95% intervals obtained from 5,000 song resamples.

| Forecast | Immediately after the bar starts | After the drums | Change in points |
|---|---:|---:|---:|
| Share of legal options that are distant | 50.7% | 50.7% | 0 |
| Did the drums just make a distant return? | — | 61.9% | — |
| 6.55M arranger | 68.8% | 80.6% | +11.8 [5.0, 19.4] |
| 29M | 70.0% | 85.7% | +15.7 [9.1, 23.4] |
| 66M | 72.0% | 85.5% | +13.5 [6.6, 21.5] |

After the drums, the difference between 66M and 29M was −0.2 points [−4.5, 3.9]. Tightening the tolerance to two points left 99 cases and put 66M at 84.2% versus 51.0% for counting options. With only the same-bar requirement, all 109 cases contributed and the scores were 86.8% and 53.5%. On all 2,386 decisions, the 66M Brier score fell from 0.0741 to 0.0617 after the drums [change −0.0181, −0.0070]. In the earlier readout we ask for a pitched player immediately after the bar token. This can be an unusual input. These rankings test relative likelihood across different pieces. They do not measure where within a new song the model will initiate a return.

#### Can a drum return cue a pitched part at exactly the same moment?

The readout after the bar token implicitly skips the drum entrance. It can be an uncommon context for a pitched player. To isolate percussion choices, change a distant drum reference to another legal drum reference one to seven bars back. Prefer the shortest alternative. Keep all earlier music, the meter, drum program and number of input rows identical. Let the model marginalize over the identity of the first pitched player. Measure its probability of a distant return and separately its probability of choosing the original drum source lag. No actual pitched response is required for inclusion.

Use the first eligible distant drum return after the four-bar gap in bars 9–64 per song. Require at least one pitched player able to use that exact lag. Exclude eight-bar training overlaps. Select the same 128 songs for Score, Scale and the standalone arranger if available. Use a fixed permutation and two equal halves to select and verify an intervention block. Also swap the distance and retrieved summary separately as artificial controls. Compare the mean loss of source probability and change in the probability of *any* distant return.

In 64 held-back cases, the first pitched part used the exact drum lag four times and any distant source 13 times. All three models selected the first layer's feed-forward output on the other 64 songs. The outcome below is **the probability of any distant pitched return**, with the identity of the next player still hidden.

| Model | Original | Redirect drums | Change distance alone | Change note summary alone | Redirect and restore layer 1 feed-forward output |
|---|---:|---:|---:|---:|---:|
| 6.55M arranger | 12.09% | 1.98% | 1.98% | 12.09% | 10.51% |
| 29M | 13.02% | 2.43% | 3.09% | 12.66% | 13.01% |
| 66M | 15.34% | 3.66% | 4.21% | 15.16% | 15.18% |

At 66M the paired effect of redirection was −11.68 points [−15.96, −7.86]. Restoring that output recovered 11.52 [7.73, 15.76]. For the narrower outcome of reusing the original drum source, 66M moved from 6.77% to 0.87% and back to 6.62%. The distance token carries most of the effect. The arranger has no note inputs, explaining its identical results in the notes-only control. The encoded drum choice is an actionable signal inside the model. The ordering of instruments in this file format prevents drawing conclusions about who cued whom in a performance. [Compare each intervention](inside-the-transformer.html#relay) by choosing an entry marked **drums first**.

```bash
for arm in score scale arranger
do
  run=data/research/$arm
  python -m experiments.drum_entry --weights "$run/best.pt" \
    --entry "$run/entry.json" --out "$run/drum-entry.json"
  flag=""
  if [ "$arm" = arranger ]; then flag=--arranger; fi
  python -m experiments.drum_cue --weights "$run/best.pt" $flag \
    --out "$run/drum-cue.json"
done
python -m experiments.entry_pairs data/research/{score,scale,arranger}/drum-entry.json \
  --out data/research/entry-pairs.json
```

#### Before any player has named a source

The previous tests involved a cue that stated a distance explicitly. Can the model anticipate a *particular source bar* before any instrument gives that cue? Use only bar entrances where the drums play first. Require four preceding bars with no exact reference eight or more bars back **on any instrument**. Select a recorded drum return in bars 9–64, then find another song at exactly the same bar and meter that returned to a different source. Both source distances must be at least eight, available in both songs and equal modulo four. Thus a pair might have returned to bar 9 and bar 17 respectively at bar 33. Supply the drum identity. Truncate immediately after the meter token. No decision for that measure has been seen.

Excluding training overlaps leaves 124 possible song pairs on the validation split. Choose a deterministic maximum matching to keep 53 independent pairs. Among multiple trials for a pair take the earliest bar. Freeze them before scoring. The primary metric is the model's mean log odds in bits favoring the recorded source over the other source, averaged across both songs in each pair. A rule based only on the current bar, meter and two lags scores exactly zero because the correct answer reverses. Also report two-choice accuracy and the absolute probability of the recorded part including the option to write new notes. Selection on actual returns makes this an identification task. It cannot establish that the model would have started a return on its own.

For each trial remove direct attention from the current bar token to all events eight or more bars back. Preserve the song header, positions, recent states and bar memory. Compare with removing only the most recent seven bars at that query, only the matching old drum header, only the competing header, and the entire prior music at that query. Keep every earlier state intact. Check a full-cache replay against the original before accepting any intervention. Use paired intervals resampling both songs together. Measure Score 29M, Scale 66M and the standalone arranger on the same pairs. These models differ in how many intervening tokens they see.

All 53 pairs passed the replay check, with maximum error below 0.000007. Intervals below resample the 53 pairs together.

| Before the drum reference | Score 29M | Score 66M | Header-only arranger |
|---|---:|---:|---:|
| Correct vs alternative, log odds in bits | 0.594 [0.298, 0.896] | 0.631 [0.342, 0.943] | 0.621 [0.350, 0.917] |
| Two-choice accuracy | 60.4% | 59.4% | 54.7% |
| Mean probability on the actual source among all choices | 3.77% | 3.8% | 3.3% |
| Change in bits without distant attention | −0.133 | −0.298 | −0.077 |
| Change without recent attention | −0.305 | −0.480 | −0.373 |
| Remove matching drum header vs competing header | −0.091 | −0.158 | −0.014 |

For 66M, removing access to the matching old header hurt relative to removing its rival [−0.297, −0.045]. Removing distant attention and recent attention both hurt, with intervals [−0.580, −0.032] and [−0.740, −0.223]. The larger model uses information from both time scales in this task. Its log-odds advantage over 29M was only 0.037 [−0.205, +0.293]. Even the small arranger that has never seen a pitch could favor the correct bar. A positive result here is consistent with recognizing patterns in the sequence of instrument entrances and reuse. It cannot establish that the models understand a theme.

#### Where should we encourage a return during generation?

Keep 29M Score, 32 development seeds, temperature 0.95 and the same generation budget. Cross a distant bonus of +1.5 and previous-visit cost of 1.5 on drums with the same adjustment on pitched instruments. The four settings are neither, drums only, pitched only and both. Only the two reference adjustments can change. No extra tokens, changes in temperature or forced entrances. The primary measure remains a sustained return by bar 32, with a second check by 64. Also check completion, loops and coordination. If the drummer alone changes the form, we should see the effect even when the pitched logits are untouched. The sampler uses one RNG per song. Once a choice differs, later draws can land at different positions.

### Which instrument does the model listen to?

[Harmonic Representations in Symbolic Music Transformers](https://arxiv.org/pdf/2610.15957) uses altered Bach cadences to study an Aria model. We ask a different question about instrument interaction in our generated arrangements. In a validation song we find two newly written instrumental parts that attack together. We move one note of the first instrument up or down by one semitone. We measure the change in the **entire pitch distribution** for the second instrument's first note, given the program and attack time. The location control edits the same pitch on the same instrument at the same onset in a bar 2–32 measures earlier. No reference can have replayed that earlier note into the prefix. We choose cases without checking whether the two instruments agree.

At step 4,000, we selected layer 8, head 3 on 64 songs, then measured on another 64. The one-note change moved 31.4% of predicted pitch probability mass on average, versus 1.7% for the earlier control. Restoring only the head's output at the query reduced the change to 18.0% (paired reduction 13.4 percentage points, 95% interval 10.0–17.0). The probability of the recorded pitch fell from 40.8% to 25.8% and recovered to 33.2%. These are controlled single decisions, conditional on writing new notes. They tell us little about an instrument that came back through a compressed reference.

The interval audit counts each pair of notes once per tokenizer tick of overlap, omitting unisons and octaves. At step 7,000 the median fraction of pairs on **different instruments** separated by one semitone modulo the octave was 7.2% in the base sample and 3.0% in the validation set. With the distant bonus the fraction was 5.7% between two written parts and 10.8% when one was retrieved. These are associations. The two categories have different musical contexts and adjacent pitches can be intentional.

The final checkpoint selected the same head again. Across the held-back 64 songs, the simultaneous edit moved 29.5% of the probability mass, the earlier edit moved 1.7% and restoring layer 8, head 3 left 13.1% moved. The recorded pitch had mean probability 57.1% before the edit, 37.4% after it and 48.1% after restoration.

#### A single decision you can hear

[Compare three takes](../data/research/listen/index.html#duet) or [play them in sequence](../data/research/listen/ex-sax.mp3). The bass and alto sax come from the same seven-instrument generation, seed 19. At the start of bar 90, two seconds into each clip, we change the bass D2 to D♯2. The sax note sampled with identical random numbers drops from A4 to D♯4. Restoring just the 64 values from layer 8, head 3 before output projection in the final query returns it to A4, with D♯2 still in the bass. The instruments, timing, dynamics, duration and every other note are fixed. The sampler chose a relatively unlikely note in the middle take.

We replayed the full sampler, recovered its random state before each tested pitch and verified original pitch probabilities to within 0.000003. Of 86 eligible attacks in this piece tested in both directions, 23 of the 172 edits changed the response pitch. Restoring that head reversed 11 changes and introduced none in the others. Both directions use the same underlying attacks. This is a demonstration in one piece, separate from the validation estimates.

### Can the transformer hear a note inside a retrieved part?

For 128 validation songs we located a shared attack between a retrieved part and a newly written part. We changed one pitch at the matching onset in the retrieved representation. Then we spelled out the same notes at the retrieval site and repeated the edit. We checked that expanding the unedited part produced exactly the same score. Both directions of a semitone were averaged within each song.

| How the first part reaches the second | Pitch probability mass moved | Mean drop in probability of the recorded pitch |
| --- | ---: | ---: |
| Edit the earlier retrieval as a location control | 0.35% | −0.06 points |
| Edit the current retrieval | 2.37% | 0.44 points |
| Write out the same part and edit the note | 21.81% | 12.18 points |

The paired difference in sensitivity was 19.43 points (95% interval 15.32–23.92). Expanding a part also changes token positions and the number of attention keys. The unedited target probabilities were similar, so this experiment alone cannot establish that the retrieval loses musically useful information.

The Vertical experiment gives the pitch predictor two 12-bit sets of pitch classes. One indicates earlier notes struck at this instant. The other indicates earlier notes still sounding. They include exact notes from retrieved parts, reset each bar and exclude drums. At prediction time the instrument and onset are already known. A shared network evaluates the two sets relative to each candidate pitch class. It learns how much to adjust the pitch logits without prescribing an interval preference. The adjustment is zero when no earlier pitched notes sound. This representation deliberately excludes notes held across a bar line.

#### What the interval layer learned

The [interval view](inside-the-transformer.html#interval) tests the first attack of each newly written pitched part when another instrument already sounds in the bar. This avoids the sorting constraint on later notes in a chord. For each eligible query we hold the transformer state and attack time fixed and supply one pitch class to the interval layer. We center its twelve adjustments and express them in bits. The interval difference between two alternatives gives the log base two change in their odds.

At step 1,000 a simultaneous attack favored the same pitch class by 2.96 bits above the mean, compared with 1.16 for a held note. In a separate intervention using the natural sounding notes we scaled this residual without changing any weights. Across 18,871 entrances in 128 validation songs, switching it off raised mean pitch loss from 3.33 to 4.33 bits. Probability on any sounding pitch class fell from 70.0% to 24.6%. The observed frequency was 72.7%. All three figures average within a song first. This comparison measures dependence on a trained component. Only the separate pretraining runs address the cost or benefit of including it in the first place.

| Vertical steps | Pitch loss in bits | Layer off | Probability on a sounding class | Layer off |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3.329 | 4.327 | 70.0% | 24.6% |
| 4,000 | 2.295 | 2.677 | 72.5% | 48.0% |
| 7,000 | 2.007 | 2.240 | 73.2% | 55.2% |

At 4,000 steps, on the same 128 retrieval queries, shifting one retrieved note moved 19.05% of predicted pitch mass with Vertical and 0.23% with Score. The difference was 18.82 percentage points (15.90–21.84). The estimated loss difference on those unmodified pitches was −0.13 bits (−0.36 to +0.11). A stronger response alone does not establish improved accuracy.

[Listen to the bass and pan flute](../data/research/listen/index.html#flute) in seed 19 at step 7,000. Moving the bass from E1 to F1 dropped the last flute note from C♯5 to E4. Giving just the pitch head the original set of sounding notes restored C♯5, with the edited bass still audible. In this generation 9 of 38 edits changed the response pitch. Restoring those inputs reversed five changes and introduced one. Restoring the previously selected layer 4 head 6 alone reversed none. Both paths together reversed five with no additional changes.

### When one chord triggers another

[The trio at normal speed](../data/research/listen/twentythree.html) · [Isolated bassoon](../data/research/listen/bassoon-feedback.mp3) · [Quarter speed](../data/research/listen/bassoon-slow.mp3)

In Binding step 10,000, listening seed 123, the last sixteenth of bar 24 has 27 distinct pitches for one bassoon program. The downbeat of bar 25 has 29. This is a set of simultaneous attacks, independent of how long earlier notes are held. One MIDI program can represent several instruments, so polyphony alone does not establish that the music is wrong. The sound prompted the check.

| Source | Pieces with a pitched program playing at least 13 pitches at once | Fraction of pitched attacks in groups that large |
|---|---:|---:|
| Training | 146 / 14,827 | 0.0180% |
| Validation | 8 / 844 | 0.0146% |
| Score development | 2 / 32 | 0.1062% |
| Outline development | 1 / 32 | 0.0345% |
| Vertical development | 8 / 32 | 0.9852% |

There were only two bassoon onsets above seven pitches in 39,390 training onsets. None of the 2,405 validation bassoon onsets exceeded two pitches. In this trio 35 of 274 exceeded seven. [Corpus counts](../data/research/stack-reference.json)

**Trace.** The player chooses between continuing the current onset and moving on repeatedly. After seven bassoon pitches at the last tick of bar 24, the unmasked probability of another note on the same tick was 0.448. After the grammar removed impossible instruments and later positions it was 0.865. On the next downbeat, after seven pitches, these were 0.989 and 0.997. Even after 29 the unmasked probability was 0.935. Ascending pitch order ran out of allowed values. The saved trace checks 1,498 decisions against incremental sampling. [Decisions](../data/research/binding/chords-10000/trace.json)

**Intervention.** Retain one of the first attack's 27 pitches, remove the other 26, and hold the intervening music and the first pitch of the second attack fixed. In 64 matched continuations from there, median width fell from 18 to 3, mean from 16.95 to 3.11 and the number reaching eight pitches from 58 to zero. The audio plays the original, the edit with the second attack unchanged, and the edit with the second attack sampled again using the original random draws. That particular draw went from 29 pitches to three. [Replayed draws](../data/research/binding/chords-10000/audio/matched.json)

**Attention.** Keep all original tokens and positions. After three pitches of the second attack, blocking that decision's direct attention to the 26 earlier pitches reduced the probability of continuing from 0.9941 to 0.6826. Blocking their influence only through the intervening attention states left 0.9958. Blocking both routes gave 0.5880. Physically shortening the sequence also changes positions and the content of pooled summaries. Keeping the original position gap after deleting the notes gave 0.9506, versus 0.6051 with the shorter positions. These interventions interact. They do not isolate an instrument-specific mechanism or estimate how often feedback occurs. [Interventions and paired draws](../data/research/binding/chords-10000/transfer-1.json)

The evidence comes from one passage selected by listening. The exact interim checkpoint was transient. The original score, traces, paired draws, audio and weight digest are retained. The final Binding checkpoint is a different model. To replay this specific case one would need the matching step 10,000 snapshot with SHA-256 `67b7039ce249cc8d0b3f791cb192e7be1f9be689a9a26ff8466be71607f0a439`.

```bash
python -m experiments.stacking --reference --out counts.json data/research/{score,outline,vertical}/development
s=data/research/binding/step-10000/sample-123.score.npz
python -m experiments.stack_trace --weights "$weights" --sample "$s" --out decisions.json
python -m experiments.stack_source --weights "$weights" --sample "$s" --source 537 --target 587 --keep 1 --out transfer.json
python -m experiments.stack_audio --weights "$weights" --sample "$s" --source 537 --target 587 --keep 1 --out excerpts
```

#### Does normalizing each field separately create the burst?

After a written pitched note, the sampler chooses whether to keep writing, then an onset, then a pitch. It discards illegal options separately at each step. An alternative is to pass the amount of legal probability left after pitch filtering back to the current onset, then pass the remaining onset mass back to the event choice. The pitch must rise only when staying on the same tick. Leave probabilities for switching tracks and bars unchanged before the final normalization. This is a local adjustment involving one future note. It uses no knowledge of the actual next event.

Before using it in a sampler, compare the cost of the same legal next events on 128 randomly selected validation songs without eight-bar training overlap, drawn with seed 28617. Keep the original temperature 0.95 and report the change in bits per eligible prediction after a written pitch. Separately replay 32 development songs from each plain Score model. Examine the change in the conditional chance of continuing at the same tick after seven or more pitches, separating the final tick of a measure. Do not interpret that change on fixed trajectories as a count of clusters prevented.

Across 211,662 predictions in those recordings, passing the legal mass back **increased** the cost by 0.00084 bits at 29M [0.00044, 0.00128] and 0.00124 at 66M [0.00085, 0.00165]. At 66M it changed a 40.0% predicted continuation rate to 39.8%. The recordings continued 39.9% of the time. Replaying all 32 paired 29M control scores used the newer, checksummed copies from the Scale comparison. All 32 expanded score hashes matched the earlier panel.

| Already played together | 29M generated histories | 66M generated histories | Observed in recordings |
|---|---:|---:|---:|
| At least one pitch | 48.1% → 47.8% | 54.0% → 53.6% | 39.9% |
| At least seven | 46.5% → 45.4% | 68.0% → 67.0% | 50.7% |
| At least seven, last tick | 48.8% → 48.3% | 71.9% → 71.0% | 59.1% |
| At least twelve | 65.7% → 64.3% | 76.8% → 74.4% | 45.8% |

The final row rests on 30, 893 and 24 decisions respectively. The 66M model's own histories reach a different part of the distribution. Most of the excess survives the change in normalization. I would leave that setting alone. See `experiments.note_mass` for the calculation.

#### Can a player stop adding pitches without a hard limit?

For each non-drum General MIDI program take the 99.9th percentile of the number of simultaneous pitches in the cleaned **training** performances, counting retrieved parts as played. There are 128 cutoffs, from three to ten pitches. The result is a measure of how unusual a group is for the instrument. Different MIDI tracks can share a program, so it is a poor way to define whether an instrument could physically play a chord.

On the paired Scale development panel 1.805% of 66M pitched onsets exceed this threshold, compared with 0.402% for 29M, 0.104% of validation and 0.049% of training onsets. With the existing distant adjustment these rates are 1.191% and 0.196% for the two models.

Test a sampling intervention on ordinary Score players. After reaching that instrument's cutoff, restrict the probability of adding another simultaneous pitch to at most 25%. Beyond it, divide that bound by four with each additional pitch. Preserve the relative odds of every alternative, including advancing the tick, switching players and closing the bar. Leave lower probabilities unchanged and preserve the model's choices of pitches and note lengths. Never apply the adjustment to drums, complete references or a player that has already committed to a group size.

Check the sampler on the same histories first, including its extra cost on the recorded scores. Then compare the number of spontaneous pieces with at least one group of 13 or more pitches, note share in these groups, ending rate, repeated sections, and note density. The model still learns the original score likelihood. The sampling adjustment has no place in that comparison.

On 128 validation songs the adjustment intervened at 256 of 211,662 written pitched notes for 29M and 242 for 66M. The increase in cost per such note at temperature 0.95 was **0.00182** bits [0.00070, 0.00326] and **0.00169** [0.00062, 0.00305]. Unusual clusters sometimes belong in the music. Across 32 frozen generated songs per player the respective costs were 0.0130 and **0.2228** [0.0556, 0.4590]. On the 66M generated histories there were 5,025 decisions at or above the threshold. The expected number continuing the same attack fell from 3,318 to 404. A change to an early choice would alter subsequent notes. These are replay costs, not the result of regenerating the panel.

I also stopped the **66M** model as soon as one written attack reached that instrument's threshold. I held those pitches fixed and sampled the rest of that part in the bar with and without the adjustment, 16 matched draws per song. The first such attack occurred in 28 of 128 recorded openings and 26 of 32 generated pieces. A separate stress test went back to the threshold at the first known burst in each of nine generated songs. Those nine deliberately select for a bad outcome and cannot estimate prevalence.

| Prefix | Mean pitches at that tick, before → after | Chance of 13+ pitches here or later in the part | Change in later attack times per part, paired 95% interval |
|---|---:|---:|---:|
| Recorded, 28 songs | 6.81 → 6.28 | 5.4% → 0% | +0.009 [−0.063, +0.085] |
| Generated, 26 songs | 6.63 → 6.12 | 4.3% → 0% | +0.007 [−0.046, +0.058] |
| Known burst, 9 songs | 10.79 → 7.47 | 36.8% → 0% | −0.70 [−2.19, +0.38] |

The number of later pitches also fell, by 0.81 on recorded prefixes and 1.14 on generated ones. There is little indication of simply pushing the extra notes into the next tick. Resampling is by song so that 16 draws from one history count as a single unit. The [paired draws](../data/research/scale/chord-branch.json) measure local recovery. End-to-end generation could still differ in form and density.

I heard the difference most clearly in [two bars of piano](../data/research/listen/piano-chord.mp3). The crash in bar 19 of seed 71032 shrinks from 23 simultaneous pitches to ten, and the next chords have distinct attacks. In the [alto sax comparison](../data/research/listen/alto-chord.mp3) the reduction from 13 to six pitches in bar 59 of seed 71022 is harder to hear under sustained strings and the other players. The band and the opening bar are identical across each pair. The second version changes only the sampled remainder of that one part.

#### What if the chords are small and still sound bad?

In blind set five, the [29M continuation](../data/research/listen/set-one/05-b.mp3) made a harsh buzz at 0:20. The model added a trombone part in bar 23. It played 76 pitches across 16 consecutive attacks in two seconds. The widest had six pitches, exactly the program's individual chord cutoff. The four beats had 21, 18, 20 and 17 notes. This was an audible problem even though no attack exceeded the cutoff.

For each MIDI program I counted pitched notes in groups of four grid positions aligned to the bar. These are quarter notes in 4/4 and eighth notes in 6/8. Count a unison just once at a given position and include complete references as performed. Among 50,439,993 pitched training notes in 18,268,708 active groups, 11,581 groups exceeded their program's 99.9th percentile. The trombone cutoff is 12. [Per-program histograms](../data/research/beat-reference.json)

| Music | Active groups | Above cutoff | Of those, no oversized individual chord | Share of notes in above-cutoff groups |
|---|---:|---:|---:|---:|
| Validation | 1,064,234 | 810 | 468 | 0.53% |
| Score | 34,779 | 140 | 72 | 2.34% |
| Scale | 33,241 | 612 | 225 | 11.77% |
| Scale with distant adjustment | 37,859 | 467 | 198 | 8.20% |
| Onsets | 36,258 | 70 | 60 | 1.06% |
| Echo with distant plan +4 | 36,114 | 54 | 26 | 0.60% |

The [development counts](../data/research/beat-initial.json) include 32 seeds in each generated row. As a secondary intervention, `--chord-tail lakh-beat` applies the original individual-chord adjustment and then caps the probability of *any more pitches in this group* at 50% when it reaches the cutoff, halving the cap after each additional pitch. It preserves the relative odds of choices within the group and the relative odds of all ways out of it. This is an optional sampler setting. The training code and the previously fixed size comparison remain unchanged.

For the [trombone](../data/research/listen/trombone.mp3) I replayed every draw up to pitch 12 and verified that the original sampler reproduced the entire part. The single-chord adjustment also produced all 76 notes. Adding the four-tick constraint stopped the part at 12. The initial rasp is still audible. In [32 extra draws](../data/research/beat-trombone/comparison.json) from that same point the mean part sizes were 51.56, 47.94 and 16.38. The original, chord and combined settings on a second case, [bar 41 of the 66M guitar](../data/research/listen/overdrive-beat.mp3), gave 78, 78 and 52 notes. I hear less drive at the end of the last take. [The same 32 draws](../data/research/beat-overdrive/comparison.json) averaged 78.06, 77.03 and 54.09. The histories were selected by ear and the draws all start inside these same two parts.

How much recorded music would this interfere with? On the same 128 validation songs as the chord check, the additional intervention touched ten songs per model. The extra cost **over the single-chord adjustment** was 0.00191 bits per written pitched note [0.00019, 0.00446] for [29M](../data/research/score/beat-tail.json) and 0.00196 [0.00022, 0.00452] for [66M](../data/research/scale/beat-tail.json). On each player's 32 fixed generated pieces it cost 0.0402 and 0.4087 bits respectively. The 66M player gets into dense patterns that it then strongly prefers to continue. Those replay penalties measure sensitivity at fixed histories. They do not predict whether the listener will prefer the adjusted music.

```bash
python -m experiments.beat_density --out data/research/beat-initial.json \
  data/research/{score,scale,augmented,onsets}/{development,fresh-11000} \
  data/research/{binding,echo}/phrase-11000 --rollouts data/research/{score,scale}/rollout
python -m experiments.chord_tail --root data/research/score --beat \
  --generated data/research/scale/checks/panels/score/development
python -m experiments.chord_tail --root data/research/scale --beat
python -m experiments.beat_branch --root data/research/score --out data/research/beat-trombone
python -m experiments.beat_branch --root data/research/scale --out data/research/beat-overdrive \
  --bar 41 --program 29
```

#### Predict the size of the onset

[SymphonyNet](https://arxiv.org/pdf/2205.05448) groups simultaneous pitches with a learned musical vocabulary. Our `--onsets` experiment keeps the existing notes and training windows. It predicts one count after choosing the tick and before drawing a pitch. A countdown then fixes the next event and position until all the pitches have been sampled in ascending order. The size cost is included once per written onset. Exact references already specify all their notes. No future count is supplied to the backbone.

The first small pretraining check produced a 69-pitch group. We initialized the count distribution from each program's written training onsets, adding 64 observations distributed according to pooled training frequencies. The pooled distribution includes one observation spread uniformly across count classes. The model learns context-dependent corrections. We mask counts beyond the available pitch range and reserve enough rows for the entire group. A repeat on the same 64 training pieces at 80 updates produced a maximum of four in that seed. This verifies a cold start on one short sample. It cannot establish that the intervention helps after pretraining. Compare onset widths, attack density, completion, repetition and validation loss on the full run.

The full Onsets run reached its lowest recorded validation cost at step 11,000. On the 816-song overlap screen it cost **1.76021** against **1.69712** for Score, a paired increase of 0.06308 bits per note [0.05854, 0.06799]. The player contributed +0.06400 and the arrangement −0.00091. Savings on pitch and event kind could not cover the extra cost of position and group size. The complete validation split gave the same direction. Two of four unprompted listening seeds reached the end of the piece.

The [next-pitch check](../data/research/onsets/answer-probe.json) asks for the first pitch at an attack, averaging the forecast over all possible group sizes. On 64 validation prefixes where the answering player differed from the earlier one, Onsets used 1.152 bits and Score 0.762. The paired increase was 0.391 bits [0.192, 0.610]. On the other 405 prefixes, where the players matched, the increase was 0.062 bits [−0.028, 0.155]. Giving the count head access to the true group size at evaluation would have exposed part of the future.

[Overcast](../data/research/listen/overcast.html) is seed 42. The high lead and distorted guitar are easy to distinguish. The long string passage delays the return of the guitar until about 2:05. The bass ending feels like the start of another idea. The other three listening seeds are represented by [two shorter exchanges](../data/research/listen/chord-size-7-19.mp3) and [the last section of seed 123](../data/research/listen/onsets-123-coda.mp3). These four draws are separate from the development comparison.

The [development study](../data/research/onsets/checks/panels/comparison.json) generated every row with the same 32 seeds. One variant pools the probability of references that would play the same notes. The other gives distant sources a +1.5 bonus and charges 1.5 per prior visit. Apply both parts of the adjustment to the indicated instruments.

| Model and sampling | Finished | Return by 32 | Return by 64 | Pieces with 13+ pitches | Widest attack |
|---|---:|---:|---:|---:|---:|
| Score | 26 | 0 | 1 | 2 | 23 |
| Onsets | 23 | 1 | 1 | 0 | 12 |
| Score, pool identical references | 26 | 0 | 1 | 4 | 38 |
| Onsets, pool identical references | 23 | 2 | 2 | 0 | 12 |
| Score, adjust all instruments | 29 | 9 | 16 | 2 | 15 |
| Onsets, adjust all instruments | 30 | 4 | 8 | 0 | 11 |
| Score, adjust drums only | 28 | 2 | 4 | 1 | 15 |
| Score, adjust pitched parts only | 29 | 9 | 17 | 1 | 15 |

Onsets produced no 13-pitch bursts in these three panels. The panels reuse the seeds, so there are only 32 independent starting draws. With the adjustment, the 64-bar return rate fell 25 percentage points [−46.88, −3.12]. Both models still brought back a short 12-attack pattern in most pieces (27 and 28). Sustaining the idea over several bars proved harder. The new count head cost more on real music, so I would keep the ordinary note head and test the gentler sampling adjustment separately.

On the same Score weights, rewarding distant pitched references instead of distant drum references increased sustained returns by 40.62 points at bar 64 [18.75, 59.45]. Compared with adjusting all instruments the difference was only +3.12 [−6.25, 12.50]. The return measure itself excludes percussion. A drum pattern can still cue other instruments, but targeting drums alone did much less for this measure. These are exploratory paired intervals over development seeds.

[Chord counts](../data/research/stack-onsets.json) · [Changed lines](../data/research/return-line-onsets.json) · [Loss curve](../data/research/onsets/loss.html)

#### The same chord can keep coming back without a repeat sign

In the dynamics model's [guitar passage](../data/research/listen/guitar-saturation.mp3), bars 61–70 of listening seed 7 contain 79 guitar attacks. Fifty-six use precisely D3, G3, B3, D4 and G4 together. The guitar part at bar 69 refers to bar 62. The model wrote the other nine bars out note by note. Of 409 notes, 288 are at maximum velocity.

Count attacks on one pitched MIDI program with the **identical set of five or more pitches** inside any eight adjacent bars. Ignore volume, duration and other players. In the busiest eight bars the model hit this voicing 48 times. The maximum reached 48 in 74 of 14,827 training songs, four of 844 validation songs, two of 32 original Score development samples and zero of 32 Scale development samples. These cutoffs come from a listening example, so the counts describe the samples and are unsuitable for model selection. Real strumming can be very insistent too.

To see whether the other instruments or the guitar history explain the choice of chord, take bars 61–68. Lower only the guitar's B3 to B♭3 at each occurrence. Ask about each pitch **before** the model sees it, supplying that attack's timing and lower pitches. The same 63 decisions are queried in each history. In a separate control, lower every guitar note by two velocity levels and leave all pitches alone. Reuse the two full attention caches with an independent causal mask at every query. A test compares this replay against stepping through the prefixes separately. The maximum hidden-state replay error was below 0.000004.

Select one head per model in the first 32 queries by how well restoring its values from the original B3s recovers the B3 forecast. Report the other 31 queries in bars 65–68. Values are mean probabilities of **B3** given a note on this instrument at this tick, before sampling adjustments.

| Player | Selected head | Unmodified | Softer guitar | Lowered third | Restore earlier B values | Restore keys | Restore values one row before the B's |
|---|---|---:|---:|---:|---:|---:|---:|
| Dynamics 29M | L8 H2 | 98.85% | 99.07% | 1.47% | 8.73% | 1.70% | 1.48% |
| Score 29M | L7 H5 | 98.76% | 99.03% | 1.41% | 15.34% | 1.49% | 1.37% |
| Scale 66M | L10 H2 | 99.36% | 99.26% | 4.96% | 19.46% | 5.77% | 4.94% |

By the **second attack**, after changing just the first B3, the dynamics model gave B♭3 a probability of 98.0%. The rest of the ensemble was unchanged. For later decisions, the selected head attends to older chord tones too. Restoring only the last occurrence in Score brought 1.41% to 1.42%. Restoring only the older occurrences brought it to 15.08%. The value swap shows one route through which an old pitch influences a new one. Most of the effect of editing the notes remains unexplained. This is one sampled passage with correlated decisions. Only the dynamics model generated the input.

Next, supply only the first guitar attack of bar 61 and let the dynamics model finish that player's part. Use 64 fresh paired draws, seeds 864001–864064. Compare the original with a lowered third, the softer chord, and the lowered third with either the original value or key restored at the edited row of L8 H2 after prefill. Count later attacks containing B3 and B♭3, the number of attacks and their widths. The first supplied chord never counts. The choice of head used this passage, so this is a mechanism check within one musical context.

[Listen to three matched takes](../data/research/listen/guitar-third.mp3) · [A rhythm change](../data/research/listen/guitar-rhythm.mp3) · [Play all 320 examples and inspect each forecast](../data/research/listen/guitar-memory.html)

The six pitches at the first instant are supplied. The guitar can still strike more pitches on that tick. We exclude **all** attacks at that instant from the counts. The first draw after prefill has the same hidden state between the minor and activation branches. Only the cached key or value at the earlier third is replaced. Subsequent queries see the change. Every version starts with the same generator seed, but choices can change how many draws it consumes.

| First chord and cache | Later B3 attacks | Later B♭3 attacks | All later attacks | Notes after the opening tick |
|---|---:|---:|---:|---:|
| Major | 2.23 | 0.03 | 4.16 | 15.11 |
| Minor | 0.23 | 2.50 | 4.13 | 18.17 |
| Minor with one major value | 1.47 | 0.55 | 4.02 | 15.11 |
| Minor with one major key | 0.36 | 2.17 | 4.11 | 16.50 |
| Major, quieter | 2.86 | 0.02 | 5.03 | 19.19 |

Compared with minor, restoring one saved 64-dimensional value added **1.23 B3 attacks** [0.73, 1.80] and removed **1.95 B♭3 attacks** [1.36, 2.59]. Restoring the key added 0.13 B3 attacks [0.02, 0.27]. These intervals resample paired draws within this one bar, not songs. B3 counts rose for 26 draws and fell for three. In 22 of 64 draws the value change left every generated event identical. Listening take 18 is a clear positive case. The opening is minor but the next 30 notes match the major continuation exactly, including their timing, dynamics and gates. Take 5 had the largest change in B3 count. These were chosen after listening and inspection.

This explains a piece of the model's commitment to a chord tone. It leaves open why the wider arrangement stays on a chord for ten bars. A blanket penalty on repeated pitch sequences would also interfere with successful accompaniment.

```bash
python -m experiments.strumming --reference --out data/research/strum-original.json \
  data/research/{augmented,onsets}/listening data/research/{score,scale}/{development,fresh-11000}
python -m experiments.chord_memory
python -m experiments.chord_reply
# Use the audio environment specified in experiments/render.py
python -m experiments.chord_player
```

### Choice of measurements

#### Repeated accompaniment

In the first 128 complete bars, measure the longest uninterrupted rhythm on one pitched program, and the longest exact attack pattern on one pitched program. Each drum pitch is a separate voice. Count periods of one, two or four bars that last at least eight bars and span at least three cycles. Each bar must have an attack, the meter must stay constant, and a cycle must average two or more distinct attack times per bar. Give a song zero if the relevant instrument plays but no pattern qualifies. Exclude songs lacking that instrument. Compare medians across songs.

| Panel | Single drum sound | Pitched rhythm | Pitched rhythm and pitch |
|---|---:|---:|---:|
| Validation | 31 bars | 16 | 9 |
| Ordered | 0 | 0 | 0 |
| Score | 17 | 9.5 | 0 |
| Outline | 17 | 8.5 | 0 |
| Outline with distant plan +4 | 17 | 8 | 0 |

The [guitar and strings example](../data/research/listen/e11-electric.mp3) from Vertical, seed 42, carries the same kick pattern over bars 29–62. That's close to the median longest drum pattern in the 798 validation songs with drums. Ending a perceived loop can require movement elsewhere in the arrangement while the rhythm section keeps time.

```bash
python -m experiments.pulse --reference data/research/validation-pulse.json \
  data/research/{ordered,score,outline}/development \
  data/research/outline/phrase-11000 data/research/vertical/listening
```

#### Can a steady part drown out the rhythm of the ensemble?

In [this trio](../data/research/listen/written-brass.mp3) from Expanded, listening seed 123, the trombone articulates the same rhythm through bars 35–66. I heard a persistent thump from the opening, a lift when the trumpet entered at 0:28 and little rhythmic relief after it left around 0:48. The ending sustains a long low tone. Counting a chord as one attack per instrument, 558 of 568 pitched attacks in 67 bars land on quarter notes. The first 32 bars have 292 of 296 attacks on the beat and cover every one of the 128 beats. No drums.

The same rhythm on just one pitched instrument for 32 bars is fairly ordinary. We saw it in 162 of 844 validation songs, four of 32 Score and two of 32 Scale development pieces, using the first 128 bars and periods of one, two or four bars. Across *all* pitched instruments, a much narrower pattern is uncommon. In the first 64 bars look for 32 consecutive 4/4 bars with at least 15 of every 16 beats covered overall and at least 15 of every 16 pitched attacks on a beat. This occurred in [three of 778 eligible recordings](../data/research/validation-ensemble.json) and no song from the ten initial development panels in the [handoff comparison](data-augmentation.md#will-a-full-player-learn-to-hand-off-a-melody). For 16 bars, seven of 796 recordings and one piece in each Dynamics panel qualified. These thresholds describe the listening example that inspired them. I would keep this as a check for unusually rigid samples, without penalizing a steady bass or drum part in training.

#### Other measurements

The [survey of structure in symbolic generation](https://arxiv.org/pdf/2403.07995) discusses how repetition and variation work at multiple levels. [MIDI-GPT](https://arxiv.org/pdf/2501.17011) motivates controlling the instrumentation. [PhraseVAE](https://arxiv.org/pdf/2512.11348) also organizes music around one instrument in a bar. Our representation uses an exact discrete dictionary, with no latent autoencoder. The [study of context and copying](https://arxiv.org/pdf/2610.02837) motivates scoring identical targets with different available histories and checking what exact repeats can explain.

* Selection uses full validation checkpoints. Development uses seeds 71001–71032. Seeds 7, 19, 42 and 123 are separate listening examples. The confirmation set is 92001–92064. A final held-out comparison uses frozen selections.
* Scores are inspected before MIDI rendering. We track the ending, length, note density, rare programs with fewer than five notes, simultaneous notes, tonal coverage, and short loops. Coverage in a diatonic collection is a description of pitch use. It does not measure harmonic quality.
* A strict return matches four aligned pitched bars with mean Jaccard similarity of at least 0.65, at least eight bars apart, with a contrasting intervening phrase below 0.35. Keys are onset, program and pitch. The first-32 rate counts short outputs as failures. We also show eligibility and the rate among eligible songs. Variations in instrumentation, rhythm or key can evade this measure.
* A local loop repeats a one- to four-bar pattern for at least three cycles with similarity at least 0.8. The loop share counts the repeated bars after the original cycle. Sustained ostinatos can be intentional.
* A sustained return also needs at least three active bars in each phrase and a four-bar contrast that stays distinct even when shifting the beat pattern to another phase. The middle phrase must differ by at least 0.25 in total variation of the instrument or pitch-class profile from each outer phrase.
* Texture checks use the first 128 complete bars, keeping rests and counting pitches over their full duration on the tokenizer grid. Program turnover divides changed instrument memberships by the union of adjacent active sets, summed across transitions. The semitone statistic counts adjacent pitch classes among simultaneous distinct pairs. A higher or lower value can suit different music.
* Matched comparisons use the same seed numbers. Bootstrap intervals resample complete songs. Estimates on new samples from one checkpoint describe sampling variation, without measuring variation across independently trained networks.

## Reproduce the workflow

Use the repository root, an authenticated Colab CLI and the local cache at `data/lakh.npz`. The remote launcher installs the versions in `requirements-colab.txt`. A separate local environment with PyTorch and those requirements runs probes and generation.

```bash
python3 -m experiments.colab --view unique --out data/research/unique --gpu A100
python3 -m experiments.colab --view ordered --out data/research/ordered --gpu L4
python3 -m experiments.colab --view score --out data/research/score \
  --steps 11000 --micro 4 --effective 8 --gpu A100
python3 -m experiments.colab --view score --outline --out data/research/outline \
  --steps 11000 --micro 4 --effective 8 --gpu A100
python3 -m experiments.colab --view score --vertical --out data/research/vertical \
  --steps 11000 --micro 4 --effective 8 --gpu A100 --temporary-optimizer
```

Choose new directories for new runs. The launcher writes the command, hashes of the corpus and sources, a code archive, JSONL statistics, CSV and HTML loss curves, and verified checkpoints. It keeps an attached training command and independently downloads progress. A successful transfer at the end releases the dedicated VM. If the launcher disconnects, check `colab sessions` before restarting. Pass `--session NAME --monitor` with the original options to reattach. Use `--resume` on a new VM if the old machine is gone. A pretraining checkpoint can resume only a compatible run. When validation has started, the monitor uses the digest of the original check bundle to retrieve results without re-uploading weights. Uploads stage at most three 6 MiB shards at a time. A passing test run removes its temporary checkpoints.

Use `--temporary-optimizer` to keep resumable snapshots while a run is in progress and discard the temporary optimizer after verified completion. This saves disk space and retains the best model for evaluation. Omit the option for runs whose final optimizer state is needed later.

If even the temporary optimizer is too large, `--weights-only` leaves it on the Colab VM. The local copies retain weights and complete metrics. The live VM can still be monitored with `--monitor` but losing it requires restarting pretraining. The 66M experiment used this option when storage became tight, before the first transfer.

### A reproducible sampling comparison

The optional `--batch 4 --threads 1` runs four songs in lockstep. Each has a separate random stream. The registration includes batch size, execution device, library versions, context, seed list and model hashes. An incomplete batch replays all its slots and checks existing results before writing new ones. The default uses one song per batch. For experiments using `--backbone-device cuda`, the transformer runs on the GPU and the event grammar remains on the CPU.

Build the local event cache once. The validator checks its source digest against the pretraining run. Open a new study file under `data/research/studies`. The example assumes a completed outline run with its best validation at step 11,000.

```bash
python -c 'from src.compound_codec import build_cache; build_cache("data/lakh.npz", "data/research/compound.npz")'
mkdir -p data/research/studies
```

Save this example as `data/research/studies/plan-example.json`. All experiment paths in the file are relative to `data/research`. The first arm is the control.

```json
{
  "panel": "development",
  "out": "example/results.json",
  "arms": [
    {"folder":"example/control", "weights":"outline/best.pt", "step":11000},
    {"folder":"example/cue", "weights":"outline/best.pt", "step":11000,
     "policy":{"alignment_bias":4, "alignment_min_lag":8}}
  ]
}
```

```bash
python -m experiments.study data/research/studies/plan-example.json --workers 2 --threads 2
```

This runs two local generation processes. An adjacent lock records weights, seeds, sampling controls, versions, data and source digests before generation. The workers and analysis run from an archived copy of those sources. Repeating the command verifies each completed sample and finishes missing ones. Use `--prepare` to freeze a specification alone, or `--report` to verify and analyze all completed samples. Each arm retains MIDI, chronological events, compressed scores, probability traces, per-song measures and training overlap checks. A comparison file includes paired intervals and the original registration. Use new paths when changing the plan.

If the working tree has changed, use the saved code for a study you registered locally. This example verifies the archive, corpus, environment and weights without generating anything. Omit `--prepare` to resume or replace it with `--report` to rebuild from completed songs.

```bash
python -m experiments.study data/research/studies/plan-example.json --from-snapshot --prepare
```

### Synthetic training music

[Augmentation methods, audio and registered comparisons](data-augmentation.md) covers the five transformations, a compact screen at two seeds per condition and the full-size checks. Only the training split can be edited. The held-out scores remain fixed.

### Freeze the final comparison

Use the same study JSON structure with `"panel": "confirmation"`, `"out": "comparison.json"`, explicit policies and fresh `MODEL/NAME` folders. Each arm uses `MODEL/best.pt`. Decide every model and decoder before generating those 64 seeds. The first command registers a concrete set of inputs locally. The second runs the frozen sources on a new Colab GPU, backs up batches, verifies the returned songs and releases that runtime. Choose a dedicated name. If another research GPU is active, specify its name with `--peer`.

```bash
python -m experiments.colab_confirm --plan data/research/shortlist.json \
  --out data/research/confirmation-run --batch 8
python -m experiments.colab_confirm --out data/research/confirmation-run \
  --session score-confirm-01 --gpu L4
python -m experiments.colab_confirm --out data/research/confirmation-run --verify
```

Omit `--gpu` if you already allocated the dedicated runtime. To follow an existing job use its recorded `--session` with `--monitor` and omit `--gpu`. The selection locks model, corpus, overlap index, code and policies before upload. The CUDA run records the GPU and package versions as well. The original seed lists, input digests and raw scores stay beside the comparison. The separate `experiments.colab_eval` command scores held-out likelihood only after selection.

### Checks and interventions

```bash
python -m experiments.audit
python -m experiments.guide_channels --weights data/research/outline/best.pt \
  --out data/research/outline/channels.json --layer 1
python -m experiments.vertical_response --weights data/research/vertical/best.pt \
  --out data/research/vertical/intervalhead.json
python -m experiments.rollout --weights data/research/score/best.pt \
  --out data/research/score/rollout --start 17 --horizon 32 --count 48
python -m experiments.variation data/research/score/development \
  --reference data/research/validation-variation.json
python -m experiments.audit --outline
python -m experiments.capture
python -m experiments.inspect_compound
python -m experiments.intervene
python -m experiments.patch
python -m experiments.recall_heads
python -m experiments.pitch_intervention
python -m experiments.pitch_trace --out data/research/v2/pitch-trace.json
python -m experiments.history --weights data/lakh-eval/compound-v2/best.pt \
  --out data/research/v2/history.json
python -m experiments.activation_report
```

The standard panels preserve raw events and record the exact policy and weight digest. The chronological models use `experiments.panel`. The score representation uses `experiments.score_panel`, which also records the plan, reference links and sampling trace.

```bash
python -m experiments.panel --weights data/research/ordered/best.pt \
  --out data/research/ordered/development
python -m experiments.score_panel --weights data/research/score/best.pt \
  --out data/research/score/development
python -m experiments.metrics --reference data/research/reference.json \
  data/research/{ordered,score}/development
python -m experiments.form --reference data/research/validation-form.json \
  data/research/{ordered,score}/development
python -m experiments.texture --reference data/research/validation-texture.json \
  data/research/{ordered,score}/development
python -m experiments.overlap --reference data/research/validation-overlap.json \
  data/research/{ordered,score}/development
python -m experiments.heldout --names ordered score \
  --weights data/research/{ordered,score}/best.pt --out data/research/validation.json
python -m experiments.score_probe --weights data/research/score/best.pt \
  --out data/research/score/probe.json
python -m experiments.part_intervention --weights data/research/score/best.pt \
  --out data/research/score/part-intervention.json
python -m experiments.countdown --weights data/research/score/best.pt \
  --out data/research/score/countdown.json
python -m experiments.ensemble --weights data/research/score/best.pt \
  --out data/research/score/ensemble.json
python -m experiments.part_visibility --weights data/research/score/best.pt \
  --out data/research/score/visibility.json
python -m experiments.guide_intervention --weights data/research/outline/best.pt \
  --out data/research/outline/guide.json
python -m experiments.guide_trace --weights data/research/outline/best.pt \
  --out data/research/outline/route.json
python -m experiments.rewrite --weights data/research/outline/best.pt \
  --panel data/research/outline/development --out data/research/outline/rewrite.json
python -m experiments.duet --weights data/research/score/best.pt \
  --sample data/research/score/listening/sample-19.score.npz \
  --layer 8 --head 3 --out data/research/score/duet-19
python -m experiments.duet --weights data/research/score/best.pt \
  --sample data/research/score/listening/sample-19.score.npz \
  --layer 8 --head 3 --out data/research/score/duet-pair \
  --queries 2104 --export 2104 --isolate --shifts 1
python -m experiments.feedback --reference data/research/validation-feedback.json \
  data/research/score/development
python -m experiments.intervals --reference data/research/validation-intervals.json \
  data/research/score/development
python -m experiments.ending_branch --weights data/research/score/best.pt \
  --prefixes data/research/score/development --out data/research/score/merge --merge-boundary
python -m experiments.score_playback --weights data/research/score/best.pt \
  data/research/score/development/sample-71001.mid
python -m experiments.compare data/research/{v2,unique,ordered,score}/development \
  --out data/research/development.json
python -m experiments.report
```

The [experiment report](experiments.html) is an offline snapshot. Rebuild it after adding full checkpoints, changes to the matched panels or validation results. It reads `sampling.json`, `development.json` and `confirmation.json` from the research directory when present. The listening room and individual loss log links require the corresponding local outputs.

The renderer uses a separate pinned environment, a local General MIDI SoundFont and FFmpeg. Supply the font path with `--font`. Excerpts preserve notes, timing and instrumentation, with peak normalization and a short fade at the cut.

```bash
uv run experiments/render.py data/research/score/development/sample-71001.mid \
  --font data/lakh-eval/muse.sf3 --start 0 --seconds 30
uv run experiments/song_player.py data/research/score/development/sample-71001.mid \
  --out data/research/listen/example.html --model Score --title "Full recording"
```

The full-song player packages audio, the original MIDI, an instrument timeline and a bar similarity matrix in a single HTML file. If the matching replay exists, it also shows the choice probabilities for each part. Select two bars in the matrix and press **Play A then B** to compare passages.
