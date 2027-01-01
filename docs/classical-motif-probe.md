# When does a theme come back?

The [classical player](classical.md) scored substantially better on held-out notes after more pretraining. Yet just 2 of its 16 sampled 48-bar pieces had a matching eight-note pattern at least eight bars later. I separated three questions.

* **Timing.** Can a readout of the model's hidden state anticipate a return before this bar's notes?
* **Retrieval.** Given that a return is coming, which earlier bar supplies it?
* **Generation.** Will the player bring it back while writing its own continuation? That requires a separate sampling test after pretraining.

## What counts as a return?

Within one part, find eight single-note attacks with at least four distinct pitches and no gap longer than three quarter notes. The intervals and onset spacings must match a previous run at least eight bars back. All eight earlier attacks must be complete before the query bar. Count only the start of each group of overlapping matches. A transposed return requires a different starting pitch from every earlier match for that run. Different parts can return simultaneously. This narrow definition misses rhythmic variations, ornamentation and transfers between voices.

The [probe plan](../data/research/classical/motif-plan.md) fixes the player at step 3,250. We fit separate diagnostic readouts on 219 training movements selected by a hash of the score. All 81 validation movements came from different work groups than the fit sample. No readout changes the player's weights. The test split stays closed.

## What did the activations reveal?

The [timing readout](../data/research/classical/motif-probe.json) had 13,170 eligible validation bars, of which 1,133 began returns. In each movement with both outcomes, compare one return bar with one other bar. The table shows how often a linear classifier ranked the return higher, averaging across 69 such movements. Chance is 50%.

| Information given to the readout | Within-movement AUC |
|---|---:|
| Meter, phase, length, instrument count, candidate count and earlier activity | 0.587 |
| Those cues plus evidence of a recent repeat and two-bar pitch similarity | 0.618 |
| Final decoder state at the bar marker alone | 0.649 |
| Musical cues and final state together | 0.654 |

The combined readout gained 0.036 AUC over the musical cues alone, with a paired 95% work-group bootstrap interval of 0.015 to 0.065. Its probabilities were slightly worse on pooled log loss, 0.401 versus 0.398 bits per eligible bar. For transposed returns alone, the difference in AUC was −0.004 with an interval of −0.037 to +0.021. These results support a modest ability to rank likely returns within a piece. They do not establish reliable timing for transposed entries.

For source retrieval we trained two 32-dimensional projections on 2,721 training queries. One maps the state just after the meter, before the first part, and the other maps mean states from earlier bars. The contrastive objective rewards the total probability assigned to all matching sources. Adding its scores to a learned bar-distance prior raised top-choice accuracy from 11.6% to 13.0%. The paired interval for the gain ran from −4.0 to +6.5 percentage points. The correct source was hard to recover through this readout.

The contrastive probe overfit. Across five initializations it averaged 39.3% on its fit queries and 9.0% on validation. Adding the distance prior brought the validation mean to 12.1% (10.8–13.5%). This tests what a small readout can extract from a frozen player. Joint training could change what the player represents.

## When does a simple similarity measure work?

For each return, choose from earlier bars that begin at least one completed eight-note run. Multiple earlier sources can be correct. Require at least one distractor. Credit ties fractionally. The typical query had 97 candidates.

| Method | All 1,118 returns | 355 transposed returns |
|---|---:|---:|
| Uniform candidate | 3.4% | 2.8% |
| Distance in bars, learned from training | 11.6% | 10.7% |
| Pitch classes in the previous two bars, trying all shifts | 50.9% | 32.4% |
| Pitch classes in the target bar, original key | 52.4% | 8.2% |
| Pitch classes in the target bar, trying all shifts | 58.6% | 39.2% |

The last two rows use the completed target bar. They measure recognition and are useful for choosing a score-derived target. Only the first three methods are available at generation time. The two-bar method applies the same pitch shift to both bars and compares their normalized pitch-class histograms to the two bars preceding each candidate.

An exploratory split exposed a shortcut. In 739 cases, one of the previous two bars had finished a matching run or explicitly copied an instrument's bar from at least eight bars back. Two-bar similarity got **66.9%** of those right. In the 379 cases without either cue it got **19.6%**, versus **17.4%** for distance alone. The paired 95% interval for the difference was −2.6 to +8.6 percentage points, resampling related works together. For the 154 transposed returns without a recent cue, both scored about 15.5%.

In the [full training corpus](../data/research/classical/motif-support.json), 5,904 of 21,079 return bars had neither recent cue. Those included 2,650 transposed returns across 230 work groups. These counts describe the score windows available to pretraining, before random transposition.

## What I would train next

Keep the current next-event loss. Compare it against the same pretraining run with a small binary prediction head at the meter event. Predict whether any qualifying return begins in this bar. Score all bars with eligible history, including those with no return. Normalize that loss by eligible bars so dense accompaniment cannot dominate it. Keep the existing per-note normalization for the primary loss. The future score supplies labels only, and the sampler needs no labels.

Match initialization, training windows, transpositions, updates and generation seeds. Track timing with and without recent cues. Judge the change on free generations by counting non-overlapping returns, transposed returns and short loops, checking held-out note loss, and listening blind. A better diagnostic score alone would be insufficient. If timing improves and phrase identity remains weak, test a second objective that retrieves earlier phrases.

## How this relates to the literature

[Theme Transformer](https://arxiv.org/abs/2111.04093) finds themes with contrastive representations and clustering, then uses gated attention to condition the decoder. [Motif-Centric Representation Learning](https://arxiv.org/abs/2309.10597) evaluates retrieval. Both motivate testing recognition separately from spontaneous generation. [MuseMorphose](https://arxiv.org/abs/2105.04090) uses a Transformer VAE for bar-level style control. None of those results guarantees a theme will return at the right moment in an unconditional sample.

Our classical checkpoint uses event-order rotary embeddings, a 16-bar phase, and memory over completed bars with learned biases at selected distances. [Rotary Informational Embeddings](https://proceedings.mlr.press/v318/schon26c.html) supports a separate experiment with explicit musical coordinates. Predictive performance in that work concerned other datasets.

## Reproduce the diagnostic

From the repository root, with the classical corpus and selected checkpoint in their existing locations, run

```bash
python -m experiments.classical_states
python -m experiments.classical_motif_probe
```

[State extraction](../experiments/classical_states.py) checks for agreement with an independently truncated prefix. The [label code](../experiments/classical_motifs.py) resets history at window boundaries. The [readouts](../experiments/classical_motif_probe.py) use the saved states and work-group bootstrap intervals. The cache holds only per-bar summaries and can be regenerated.
