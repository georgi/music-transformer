# Classical score pretraining

For a new classical run I recommend [the Qwen3 recipe](classical-qwen3.md#reproduce-the-comparison). Add `--backbone qwen3` to the Score training command and use a fresh output directory. With the same training music, event vocabulary and update budget, its [selected checkpoint](../data/research/classical/qwen3-v1/best.pt) reached 2.785 bits per note. A second seed confirmed the validation gain. The [paired generation tests](classical-qwen3.md#does-it-write-themes-that-come-back) still show a large gap to composers in melodic returns. The results below document the original Llama run.

[Listen and browse the library](../data/research/classical/study.html) · [MIDI collection](../data/training/classical/classical-midi.zip) · [Model inputs](../data/training/classical/classical.npz) · [Catalog](../data/training/classical/catalog.csv) · [Quality audit](../data/training/classical/audit.json)

The model starts from random weights. Its only musical input is written classical repertoire from three score collections. It receives no prior model weights, performance MIDI, Lakh, PDMX, generated pieces or fine-tuning examples. I chose multipart works so the model can learn how players interact.

## Result

The [selected checkpoint](../data/research/classical/score-v1/best.pt) scored **3.087 bits per sounding note** on 80 held-out movements and songs. Lower loss means the model assigned the actual music a higher probability. It does not rate musical quality.

For a first listen, try the [193-bar quartet opening](../data/research/classical/free/sample-101.mp3) or [the full MIDI](../data/research/classical/free/sample-101.mid). The model chose the duration and instrumentation without a prompt. The [16-second comparison](../data/research/classical/meter/sample-42-comparison.mp3) plays a decoding error and its correction in a different piece.

| Optimizer step | Full validation loss | Test loss |
|---:|---:|---:|
| 250 | 8.867 | |
| 1,000 | 5.303 | |
| 2,000 | 3.951 | |
| 3,000 | 3.644 | |
| **3,250** | **3.615** | **3.087** |
| 3,500 | 3.620 | |

We selected the lowest validation loss before measuring the test set. Exact references supply 26.7% of played test notes and 20.3% of validation notes. Test and validation also contain different works. The lower test loss may reflect these differences in difficulty. The [test breakdown](../data/research/classical/score-v1/evaluation/test.json) gives 3.437 bits per note for quartets, 3.113 for Lieder and 2.277 for the four orchestral movements. Pitch and reference distance together cost 1.932 of the 3.087 test bits per note.

The [Colab run](../data/research/classical/score-v1/completed.json) finished all 3,500 optimizer steps, about 15 passes through the training windows. The balance decreased by 1.59 compute units between checks. The L4 session was released. The stored weights are for inference. The temporary optimizer backup was removed after the download was verified.

The [local validation replay](../data/research/classical/score-v1/evaluation/validation.json) used full precision on CPU and reproduced the selected checkpoint's Colab loss to within 0.00003 bits per note. The MIDI port metadata changed after launch. I rebuilt the archive and verified that the token arrays, manifest, catalog and exclusions were byte-identical to the files at launch.

### Listen to the same seed at two stages

| Seed | Step 1,000 | Step 3,250 | Selected MIDI |
|---|---|---|---|
| 37 | [Early version](../data/research/classical/early/sample-37.mp3) | [Voice and piano in 4/4](../data/research/classical/final/sample-37.mp3) | [Complete](../data/research/classical/final/sample-37.mid) |
| 19 | [Early version](../data/research/classical/early/sample-19.mp3) | [Voice and piano opening in 6/8](../data/research/classical/final/sample-19.mp3) | [Continuation marked](../data/research/classical/final/sample-19.mid) |

I supplied only the length of 48 bars. Each checkpoint chose its own meter, notes and instrumentation, so these are different compositions. In short listening checks I heard a recurring piano figure in seed 37 before the singer enters around 14 seconds. The voice settles on a sustained note after a sharp piano accent near the end. The ending still feels abrupt to me. Seed 19 starts with a lilting exchange between short vocal runs and piano chords. The final model indicated that it would continue beyond that example.

### What improved, and what still goes wrong?

I measured 16 generations of 48 bars and four of 160 bars at each checkpoint. I used the same seeds and the original sampler throughout. The [results](../data/research/classical/final-diagnostics.json) include every piece, including ones marked for continuation.

| 48-bar comparison | Step 1,000 | Step 3,250 | 66 validation openings |
|---|---:|---:|---:|
| Notes in the closest local scale | 85.0% | 90.0% | 92.0% |
| Leaps larger than a fifth | 10.6% | 7.9% | 6.8% |
| Same-key overlaps within a part | 2.2% | 1.4% | 0.0% |
| Eight-note patterns returning at least eight bars later | 2.1% | 0.5% | 10.3% |

The later checkpoint produced smaller melodic jumps and fewer overlapping retriggers. Distant returns got rarer. In the 160-bar set, none of 6,003 eligible runs repeated after eight bars, versus 19.7% across 29 validation openings. Four generations are too few to generalize to the entire model. This measure also misses a varied return, a change in rhythm or a theme handed to another instrument. The [memory intervention](learnings.md#what-changed-with-classical-scores) shows why improved prediction with the correct musical history can coexist with weak long-form composition.

None of the 20 selected-checkpoint generations matched an eligible 16-note training run under the exact rhythm and relative pitch test. That is a narrow check. It cannot rule out memorization.

### Why one vocal part turned into a cluster

The [original performance](../data/research/classical/free/sample-42.mp3) has a sudden burst near 2:03. At bar 69 the meter changed from 6/8 to 5/8. The shorter bar ends just before tick 60. At tick 48, the model strongly favored another attack at tick 60. The sampler had already chosen to write a note, so removing impossible positions left very little probability and concentrated it on the current tick.

In the [controlled replay](../data/research/classical/meter-probe.json), I left the 5/8 input and hidden state unchanged. With the actual 60-tick limit, the probability of adding another note at the same instant was 63.7%. With the earlier 72-tick support it fell to 0.013%. The wider limit is an analysis control. It would put the next attack outside the actual bar.

The optional `--meter-mass` sampler multiplies the odds of another note by the fraction of forward onset probability still inside the bar. At that state the probability of extending the chord drops to 6.2%. The [corrected generation](../data/research/classical/meter/sample-42.mp3) shares its first 1,861 score events with the original. It diverges during the piano part of bar 69. The vocal part then makes four attacks in the bar instead of 58, and the burst disappears. I designed the correction after hearing this failure. Its benefit on new pieces remains unmeasured.

`--part-limits` separately bounds the pitch range and number of simultaneous attacks for each instrument using untransposed training data. The [limits alone](../data/research/classical/limited/sample-42.mp3) removed the 20-note vocal attack but left a very dense piano passage. With meter correction, no proposed attack needed a redraw. The [meter-only rerun](../data/research/classical/meter-only/samples.json) exactly reproduced the corrected event stream on seed 42 and the original event streams on seeds 7, 73 and 101. Rare valid notes can exceed the observed training ranges. Both controls are opt-in and leave the checkpoint, training and held-out losses unchanged.

## What is in the corpus?

| Collection | Training | Validation | Test | Sounding notes |
|---|---:|---:|---:|---:|
| [OpenScore String Quartets](https://github.com/OpenScore/StringQuartets) | 587 | 33 | 28 | 2,250,852 |
| [OpenScore Lieder](https://github.com/OpenScore/Lieder) | 871 | 44 | 48 | 1,027,518 |
| [Hauptstimme orchestral scores](https://github.com/MarkGotham/Hauptstimme) | 79 | 4 | 4 | 884,094 |
| **Pieces and movements** | **1,537** | **81** | **80** | **4,162,464** |
| **Notes by split** | **3,732,560** | **227,273** | **202,631** | |
| **Score windows** | **1,859** | **108** | **97** | |

The publishers mark the score transcriptions CC0. We take only the full MusicXML scores from the listed repositories. The separate Hauptstimme melody files and researcher annotations are excluded. [Source revisions and archive hashes](../experiments/openscore.py) pin the inputs. The [manifest](../data/training/classical/manifest.jsonl) records the source path, score hash, movement bounds and conversion counts for each entry.

There are 165 composer labels, 241,036 bars and 571 groups of related music. A single quartet file often contains several movements. A song cycle can contribute several files. The collection leans toward European chamber music and art songs. Quartets account for 54% of all notes. There is little evidence here for how well a model will write solo piano, opera or other underrepresented repertoire.

## Which scores passed?

1. **Read the notation.** The [converter](../experiments/openscore.py) reads concert pitches, ties, multiple voices, pickups, meter changes, simple repeats and first and second endings. It uses 24 ticks per quarter note, 29 available meters, 48 note lengths and eight velocity levels. It keeps two violins separate even when their MIDI program and notes coincide.
2. **Check the musical content and the cost of encoding it.** At least 12 bars, 96 notes and two parts with 16 attacks in at least four bars each are required. The [screen](../experiments/classical_build.py) also checks silence, pitch range, chord sizes, time rounding, note collisions, ties, repetition and clipping. Every accepted score must survive encoding and exact decoding of the normalized rows.
3. **Keep related material together.** The [splitter](../experiments/classical_dataset.py) links movements, cycles, source files and shared qualifying eight-bar passages before dividing groups. The passage match preserves relative pitches and onset positions while ignoring instrumentation, doubling, duration, dynamics and key. It requires at least 32 distinct attacks spanning seven semitones. None of the 190,936 distinct fingerprints crossed a split. Composers can appear in more than one split. A varied or retimed arrangement can evade this check.
4. **Read each MIDI back.** The [independent audit](../experiments/classical_audit.py) checks meter changes, the player and the onset, pitch, duration and velocity of every note against the model input. It checks unique port and channel pairs. The 61 scores with more than 15 melodic parts use [MIDI port events](https://github.com/mido/mido/blob/main/docs/meta_message_types.rst#midi_port-0x21). Players that ignore ports can play those scores with incorrect instruments. The listening page renders separate parts.

The 1,754 source files produced 2,245 candidates. Screening excluded 545. Deduplication removed two more. The largest exclusion was 293 movements with more than 1% duplicate attacks at the same time and pitch within a part. Staff overlaps in a good piano score can trigger this rule. The [exclusion log](../data/training/classical/exclusions.jsonl) records the first failed condition for each candidate.

This is automated curation with listening spot checks. The converter skips grace and cue notes, limits sustained notes to eight quarter notes and simplifies dynamics. Some repeats and written directions are ambiguous. A correct round trip establishes fidelity to the normalized training data. It cannot certify every choice in the upstream transcription. MIDI previews play at 100 quarter notes per minute, with a synthesized sound for the singer and no lyrics or rubato.

## How the model learns

The [Score transformer](../src/score_model.py) uses eight Llama decoder layers, eight attention heads, width 512 and 29,264,363 parameters. It predicts a length and a list of parts. In each bar a player can play new notes or refer to its own identical earlier part up to 128 bars back. Each window contains at most 8,192 events and 256 bars. Of 1,698 pieces, 1,408 fit in a single window. Longer pieces are split at bar boundaries with continuation markers.

This grid preserves 252,838 note onsets that fall between sixteenth notes. Independent parts preserve 117,412 simultaneous unison attacks that would coincide if players sharing a patch were merged. The input archive is separate from the other pretraining datasets, and the evaluator verifies its digest against the selected weights.

The run uses a Colab L4, seed 37, eight windows per update, microbatches of four, peak learning rate 0.0003 and train-only transposition of up to four semitones. All 108 validation windows are evaluated every 250 steps. Model selection minimizes **bits per sounding note**, including header and reference costs, across all validation notes. Test works remain separate. Scores from the older mixed-genre runs use a different grid, vocabulary and repertoire and are unsuitable as a direct baseline.

[Run settings](../data/research/classical/score-v1/run.json) · [Loss chart](../data/research/classical/score-v1/loss.html) · [Loss CSV](../data/research/classical/score-v1/loss.csv) · [Selected weights](../data/research/classical/score-v1/best.pt)

### Can an extra loss help a theme return?

The [motif pretraining study](classical-motif-training.md) added a prediction at the beginning of each eligible bar. On the first 64 paired 48-bar generations, the new player returned to an earlier phrase in 10 pieces versus seven for the baseline. In a second experiment it did so in 10 versus 11. We kept the original player. The [blind listening page](../data/research/classical/motif-study.html) includes MIDI, recordings and a map of similar phrases.

## Reproduce the experiment

Use Python 3.12 with PyTorch, NumPy and the pinned packages in [requirements-colab.txt](../requirements-colab.txt). Run from the repository root with an authenticated Colab CLI. The first command downloads and verifies the pinned archives. Omit `--fetch` to reuse them. The training command uses a new output directory and requests a billable accelerator.

```bash
python -m experiments.classical_build --fetch --workers 5
python -m experiments.classical_dataset
python -m experiments.classical_dataset --midi
python -m experiments.classical_audit

run=data/research/classical/replica
python -m experiments.colab --view score --classical data/training/classical/classical.npz \
  --out "$run" --gpu L4 --fallback-gpu H100 --fallback-gpu A100 \
  --steps 3500 --micro 4 --effective 8 --width 512 --layers 8 \
  --lr 0.0003 --transpose 4 --full-every 250 --temporary-optimizer
python -m experiments.classical_evaluate --weights "$run/best.pt" \
  --out "$run/evaluation" --evaluate test --threads 4
python training_stats.py "$run"
python -m experiments.classical_evaluate --weights "$run/best.pt" \
  --out "$run/samples" --seeds 19 37 --length 48 --threads 3
```

Omit `--length` for model-chosen length. The output folder contains the raw event arrays, MIDI and a sampling log. The export shortens a held note when its own player strikes that key again. Raw arrays retain every predicted duration. A continuation or context limit denotes an unfinished sample.

For the optional listening page, use Node, FFmpeg and a General MIDI SoundFont. This run used the existing local `data/lakh-eval/muse.sf3` for synthesis only. The sound bank is never loaded during pretraining.

```bash
npm install --prefix data/research/classical/sound --ignore-scripts --no-audit \
  --no-fund --save-exact js-synthesizer@1.13.0
python -m experiments.classical_audio --seconds 50 "$run"/samples/*.mid
python -m experiments.classical_report --render-refs --run "$run" \
  --study "$run" --samples "$run/samples" --output "$run/study.html"
```

### Reproduce the musical checks

The [diagnostic script](../experiments/classical_diagnostics.py) compares unedited model predictions to openings of the same length from validation pieces. The model receives a length, no notes and no instrument list. Temperature is 0.95. Grouping the seeds in the same batches preserves the inference shapes. Use the first local checkpoint backup from step 1,000 for the early comparison. The Colab run replaces the local best weights when it finishes.

```bash
study=data/research/classical
for stage in early final
do
  weights="$study/early.pt"
  if [ "$stage" = final ]; then weights="$study/score-v1/best.pt"; fi
  python -m experiments.classical_evaluate --weights "$weights" --seeds 19 37 \
    --length 48 --out "$study/$stage"
  python -m experiments.classical_audio --seconds 180 "$study/$stage"/sample-*.mid
  python -m experiments.classical_evaluate --weights "$weights" --history \
    --out "$study/$stage/evaluation"
  python -m experiments.classical_evaluate --weights "$weights" --length 48 \
    --seeds 101 102 103 104 105 106 107 108 --out "$study/$stage-panel-48-1"
  python -m experiments.classical_evaluate --weights "$weights" --length 48 \
    --seeds 109 110 111 112 113 114 115 116 --out "$study/$stage-panel-48-2"
  python -m experiments.classical_evaluate --weights "$weights" --length 160 \
    --seeds 201 202 203 204 --out "$study/$stage-panel-160-1"
done
python -m experiments.classical_diagnostics --output "$study/final-diagnostics.json" \
  "$study"/early-panel-*-[12] "$study"/final-panel-*-[12]
```

Reproduce the unprompted examples and the targeted replay using the selected weights.

```bash
weights="$study/score-v1/best.pt"
python -m experiments.classical_evaluate --weights "$weights" --seeds 7 42 73 101 \
  --out "$study/free"
python -m experiments.classical_evaluate --weights "$weights" --seeds 7 42 73 101 \
  --meter-mass --out "$study/meter-only"
python -m experiments.classical_evaluate --weights "$weights" --seeds 7 42 73 101 \
  --part-limits --out "$study/limited"
python -m experiments.classical_meter_probe --weights "$weights" \
  --sample "$study/free/sample-42.npz" --out "$study/meter-probe.json"
python -m experiments.classical_evaluate --weights "$weights" --seeds 42 \
  --part-limits --meter-mass --out "$study/meter"
python -m experiments.classical_audio --seconds 55 "$study"/free/*.mid
python -m experiments.classical_audio --seconds 180 \
  "$study/free/sample-42.mid" "$study/meter/sample-42.mid" "$study/limited/sample-42.mid"
python -m experiments.classical_report --render-refs --diagnostics "$study/final-diagnostics.json" \
  --samples "$study/final" "$study/free" "$study/meter" "$study/early"
```

* **Scale fit** counts attacks in the closest diatonic pitch collection in each four-bar block. Chromatic music can have a lower fit by design.
* **Large leaps** exceed seven semitones between consecutive single-note attacks in one part. Chords or gaps above three quarter notes break the line.
* **Returns** count eligible eight-note runs whose rhythm and relative pitch sequence occurred in the same part at least eight bars earlier. Runs need at least four distinct pitches. The same matching rule over 16 notes checks overlap with any training part. Short fragments and common patterns can match by chance.
* **Attention** uses the [existing cache intervention](../experiments/score_history.py). It predicts bars 65–68 from validation works with at least 24 target notes and a further bar. Older keys and values are withheld from attention while the original positions, header, part references and bar summaries are retained. The comparison tests one path for accessing past music. It cannot establish that the model has planned a whole work.
