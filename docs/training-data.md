# More MIDI for whole-song pretraining

The [classical pretraining corpus](classical.md) is a separate dataset of 1,698 score transcriptions. It has its own vocabulary, work-level splits, MIDI export and checkpoint. The wider mixed-genre collections below are independent experiments.

[Corpus audit](quality/midi/README.md) · [Explore screening thresholds](quality/midi/explore.html) · [See six source examples](quality/midi/cases.html)

The [wide pack](../data/training/wide/summary.json) adds **62,292 multitrack scores** to 14,827 training songs in Lakh Clean. It contains 237,383,221 performed notes in 5,792,106 bars and 1,048,615,499 flat REMI tokens. The model still reads up to 8,192 compressed score events per window. Original validation and test partitions stay intact.

| Source | Files examined for music | Passed music checks | After overlap checks | Reserved | Added |
|---|---:|---:|---:|---:|---:|
| PDMX | 25,990 | 11,652 | 10,225 | 256 | 9,969 |
| Lakh Full | 178,561 | 120,878 | 52,579 | 256 | 52,323 |

The extra 512 reserved songs are available for later evaluation across sources. They were excluded from pretraining and the [150-song listening study](quality/README.md). The classifier performed poorly and was never used to delete or block a record. The original-corpus training runs can continue unchanged. The wide pack is ready for a separate, from-scratch comparison.

## Provenance and limits

- Phillip Long, Zachary Novack, Julian McAuley and Taylor Berg-Kirkpatrick provide [PDMX on Zenodo](https://zenodo.org/records/15571083) and describe the collection in the [PDMX paper](https://arxiv.org/abs/2409.10831). Of 254,077 metadata rows I excluded 31,221 with conflicting license metadata. I required a [CC0](https://creativecommons.org/publicdomain/zero/1.0/) or [Public Domain Mark](https://creativecommons.org/publicdomain/mark/1.0/) tag with matching URL, the authors' deduplicated and all-valid subsets, a MIDI export, no draft status, multiple tracks and minimum length. Metadata alone cannot establish the rights to each composition. A separate [CC0-tagged selection](../data/training/pdmx-cc0/summary.json) has 7,979 songs when screened independently. It overlaps the primary pack.
- Colin Raffel, *Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching* (2016). The [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) distributes its collection under CC BY 4.0 and notes the difficulty of attributing individual transcriptions. The archive passed the [MusPy SHA-256 check](https://muspy.readthedocs.io/en/stable/_modules/muspy/datasets/lmd.html). The actual archive contains 178,561 MIDI members, differing from the 176,581 on the collection page. Keep file identifiers and check any intended downstream use separately. No third-party recordings or source files were published.

## Screening

I checked for supported meters, complete scores of 24–256 bars fitting one 8,192-event window, two active pitched instruments, sufficient pitched attacks across the piece, and excessive effects or chord clusters. The [encoder](../experiments/extra_midi.py) records the first failed condition for each file.

Every original song contributes to one exclusion index without exposing evaluation scores or membership. I exclude exact token matches, transposition-invariant opening intervals, eligible eight-bar arrangements ignoring instrument and key, and selected 32-attack upper lines ignoring timing. I also screen new songs against earlier admissions, prioritizing PDMX.

For Lakh Full, I used the three published [CAugBERT and CLaMP lists](https://github.com/jech2/LMD_Deduplication/tree/c42fa1c3f881261b92c0cf0d58dba5b0e5955d26/lmd_filtering_list) from [On the De-duplication of the Lakh MIDI Dataset](https://arxiv.org/abs/2509.16662). I exclude raw Clean identifiers, query matches and connected groups that touch Clean or our exclusion index, then retain at most one qualifying member per remaining component. The largest blocked component has 11,014 IDs. Transitive similarity can discard distinct songs, and covers can evade matching. These numbers count screened files, not a proven number of distinct compositions.

## Classical music for whole-score pretraining

I would start with ensemble scores that preserve individual parts. The existing wide selection favors short pieces with multiple distinct General MIDI programs. This creates a selection bias against long movements and parts sharing one instrument sound.

### What we have

I joined the [PDMX metadata](https://zenodo.org/records/15571083) to the local screening ledger and wide manifest by MIDI path, then to the [encoder audit](quality/midi/README.md) by token digest. I counted a classical tag when `classical` appears in the hyphen-separated genre list. Of 64,586 tagged entries, 11,697 reached MIDI screening, 3,245 passed the music checks and 2,789 entered the training supplement. Those 2,789 account for **3,264,989 of 198,103,843 targets (1.65%)** across Clean plus the wide supplement. This measures a tagged subset. Another 5,154 selected PDMX songs lack genre metadata, and this calculation leaves Lakh unclassified.

| First screening failure among the 11,697 | Songs | What the original files showed |
|---|---:|---|
| At most one non-drum program | 6,307 | 6,245 had at least two different non-drum tracks with 16+ notes each. Of these, 4,756 had four or more and 2,611 had only supported meters. |
| Unsupported meter | 1,920 | 845 included cut time. In 377, 2/2 was the only unsupported meter. |

Two tracks count as different when their sorted lists of onset ticks and pitches differ. This is a conservative test of whether the notes are identical. Doubling, echoes and near-duplicates can still pass it. Of the 6,307 files, 2,622 used choir aahs (program 52) and 1,824 acoustic grand piano (program 0), using zero-based IDs. A program describes a sound. It does not identify a player.

I checked all 377 cut-time cases with the [existing MIDI screen](../experiments/extra_midi.py). They first failed the meter check. Replacing just 2/2 with 4/4 in memory let **327 pass the music checks** before overlap checks. Forty-three failed on length and seven on other conditions. The substitution preserves the bar length in ticks but changes the beat structure. Prefer explicit 2/2 support for training. No experiment added songs or changed the baseline.

### Which sources to try

| Source | What it offers | How I would use it |
|---|---|---|
| [OpenScore](https://fourscoreandmore.org/openscore/) | About 700 [string quartet movements](https://github.com/OpenScore/StringQuartets/) and 100 [orchestral movements](https://github.com/MarkGotham/hauptstimme), including all Beethoven and Brahms symphonies | First choice for tracing voices and studying long form. Preserve the MusicXML or MuseScore parts during conversion, including the two violins. The scores are CC0. The orchestral annotations have separate CC BY-SA terms. |
| [Mutopia](https://www.mutopiaproject.org/) | 2,124 pieces with MIDI and editable scores, including [Bach's double violin concerto](https://www.mutopiaproject.org/cgibin/piece-info.cgi?id=3) | Quick trial using the public-domain subset. Check rights per edition and verify how the MIDI export assigns instruments. |
| [SymphonyNet](https://symphonynet.github.io/) | The [paper, §6.1](https://arxiv.org/pdf/2205.05448) reports 46,359 multitrack MIDI files gathered from multiple sites, mostly symphonic | A candidate for scale. Verify file provenance, reuse terms, duplicates and instrument assignments before counting these as eligible. |
| [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) | 1,276 performances and 198.7 hours of expressive piano MIDI, CC BY-NC-SA 4.0 | Separate performance study. The current pipeline excludes single-program piano and does not model pedal controls. |

For a first experiment I would keep a stable part identifier separate from the instrument program, support cut time and allow multiple connected windows per movement. Split by composition before preparing windows. Check overlap with PDMX and Lakh across all partitions. Measure preserved parts, collapsed unisons and target counts before deciding how much material to mix into pretraining.

## Reproduction

Run from the repository root with the pretraining dependencies, the original REMI archive and its manifest. Each index can resume after interruption. Use a fresh output directory for each selection.

```sh
python -m experiments.fetch_extra pdmx lmd-full lmd-filters
python -m experiments.source_screen
python -m experiments.extra_midi pdmx --workers 2
python -m experiments.extra_midi lmd-full --workers 4
python -m experiments.more_music --sources pdmx lmd-full --reserve-per-source 256 --out data/training/wide
```

For Score add `--supplement data/training/wide/train.npz` to the [Colab CLI launcher](../experiments/colab.py). It verifies the local manifest and pack, sends only the training subset to the training directory, and checks its contents against the original corpus identity. The checkpoint stores both identities. Changing the supplement prevents an optimizer resume. The original cache stays unchanged.

[Selection counts and checksums](../data/training/wide/summary.json) · [File-level provenance](../data/training/wide/manifest.jsonl) · [Separate development set](../data/training/wide/reserved.jsonl)
