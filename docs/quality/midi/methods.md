# MIDI audit methods and reproducibility

[Findings](README.md) · [Threshold explorer](explore.html) · [Source checksums and counts](coverage.json)

## Scope

| Local source | MIDI files attempted | Event stream readable | In training | Unreadable in training |
|---|---:|---:|---:|---:|
| Lakh Clean | 17,256 | 17,026 | 14,827 | 6 |
| PDMX | 254,035 | 254,035 | 9,969 | 0 |
| Lakh Full | 178,561 | 175,557 | 52,323 | 13 |
| Total | 449,852 | 446,618 | 77,119 | 19 |

The archive population counts regular .mid and .midi members, including files that failed previous screening. Lakh collections overlap. The totals count files. The same composition may occur several times. PDMX archive totals include material outside the training license and metadata selection. Scanning does not change eligibility. Derived examples, ranking, replay and the model comparison use only selected training files. No generated music, evaluation prompts, repeated copies of the archives or earlier packs are added to the pool.

The training pool is the base training split plus the wide supplement. Every token stream is bound to the corresponding manifest row by its SHA-256 digest. The supplemental archive is also checked against the base archive checksum and its declared payload checksum. The selected training digests are unique. The base validation and test partitions and the 512 reserved supplemental songs do not enter any song-level review or experiment. The archive distributions include those files only as aggregate raw observations.

## Running it locally

The analysis used Python 3.12, NumPy 2.5.5, Symusic 0.6.0, MidiTok 3.0.6.post1 and PyTorch 2.15.0. The archive reader needs a C++17 compiler on macOS or Linux. Set `CXX` to a compiler path if the default `c++` is unavailable. All computation runs locally on existing data. The scanner reads archive entries in memory, and the optional model comparison uses CPU inference only.

Run from the repository root with the three source archives under `data/sources/`, the original `data/lakh.npz` and `data/manifest.json`, and the selected files in `data/training/wide/`. The report used the optional `data/research/quality/` measurements to cross-check note counts, bars and empty runs and to include the earlier musical features. Omit the `--quality` option without those files.

For the quickest pass, run the following command. It produces the distributions, review list, exposure tables and threshold explorer without any alternate encodings or model inference.

```sh
.venv/bin/python -m experiments.midi_audit scan --out data/research/quick-scan --docs data/research/quick-scan/report
```

To reproduce the full study, run the following commands instead.

```sh
.venv/bin/python -m experiments.midi_audit all --quality data/research/quality
.venv/bin/python -m experiments.midi_examples
.venv/bin/python -m experiments.midi_loss --weights data/research/score/best.pt
.venv/bin/python -m experiments.midi_program_loss --weights data/research/score/best.pt
```

The first command adds the alternate grids, duplicate comparisons and full bounded-choice replay. The second builds the six inspection charts from fixed example digests. The two final commands are optional. Both use the frozen Lakh Clean checkpoint. The first scores the matched sample, and the second breaks down the loss by row type for the rapid-switch comparison. Analysis outputs default to `data/research/midi-audit/` and shareable tables to `docs/quality/midi/`. Use fresh output directories to retain an earlier run.

On this machine, the longest parallel archive job took about 265 seconds and the full Score replay took about 304 seconds. Alternate encodings and checkpoint evaluation take additional time. The scanner streams compressed members and token arrays. Summary tables keep one measurement vector per file in memory. The three source checksums and manifest layout are specific to this project. A different archive needs its own source registration and selection manifest.

For a changed corpus or encoder, regenerate the measurements before rebuilding the report. Independent stages can be rerun separately.

```sh
.venv/bin/python -m experiments.midi_audit raw --workers 3
.venv/bin/python -m experiments.midi_audit scores --workers 5 --context 8192
.venv/bin/python -m experiments.midi_distributions --quality data/research/quality
.venv/bin/python -m experiments.midi_grid
.venv/bin/python -m experiments.midi_replay --sample 2048 --context 8192
.venv/bin/python -m experiments.midi_report
.venv/bin/python -m experiments.midi_conflicts
.venv/bin/python -m experiments.midi_choices --full
```

For a single archive, use `midi_audit raw --sources lmd-full`. To regenerate the aggregate report from all completed scans without replaying, use `midi_audit summarize --quality data/research/quality`. To inspect any training file, supply one or more digest prefixes from [review.csv](review.csv). The following command reproduces the source inspections in this report.

```sh
.venv/bin/python -m experiments.midi_cases a43547b3 409079b8 9ecd864a efc55a96 6caf6a3d a631b5c6 f3f1989d 1177caf5 cca5a61e 71c4b667 fa5d2627 c3a7dab4 45e02a19 1ad98151 2824ea52 185a633c 772e1e20
```

The [six illustrated examples](cases.html) show three whole-song matrices and three two-quarter-note excerpts. For each matrix the rows are ordinary programs after normalization and columns are bars. Each excerpt is retokenized on all three grids. For the delay example, the code chooses a pitch and time with at least three simultaneous tracks and maximum velocity spread. The identifiers are fixed case studies, so no prevalence is inferred from them.

The resulting local JSON files in `data/research/midi-audit/cases/` include track names, initial note events, velocity and pitch ranges, timing gaps, out-of-range keys, initial controller settings and program assignments. No listening labels were created for this audit.

## How to read the measurements

- [Raw scanner](../../../experiments/midi_scan.cpp) and [archive driver](../../../experiments/midi_raw.py) read delta times, running status, meta events, note-on/off pairs, controllers, pitch wheel events, channel assignments and program messages. Files are bounded at 4 MB, the same limit as the supplement importer. A malformed stream has a reason and missing values. It cannot inherit partial counts from a previous file. A successful parse establishes that the counted events were readable. Musical quality needs different evidence.
- Each track and channel starts on program zero. Channel 10 is percussion. Program families group adjacent blocks of eight zero-based GM programs. The raw counters follow Symusic's track-local program state. MIDI ports, custom sound banks, SysEx instrument definitions, cross-track controllers and synth-specific behavior can change playback. Format 2 sequences have independent timelines. The reader records use of running status after intervening meta or SysEx events. In training, 14 files used format 2 and 192 resumed status. Every readable training file's positive note-ons minus unmatched note-ons equaled its Symusic note count.
- An unmatched attack is a positive note-on without a matching release in its track, channel and pitch. Note-on at zero velocity counts as a release. The reader omits duration estimates for ambiguous same-key overlaps. A zero-volume attack means CC7 or CC11 was zero at attack. Pedal means CC64 at least 64. Pitch wheel means a value different from center. A later controller change may make a note audible. These counters describe MIDI state. Audible loudness also depends on the renderer.
- [Score replay](../../../experiments/midi_audit.py) starts from verified REMI IDs, then uses the actual compound packing, ordered normalization, track references and section splitting. It verifies every represented note count. Only entirely empty training windows are skipped. Counts describe the unaugmented, reference-enabled Score player at 8,192 rows and at most 256 bars per window. They exclude optimizer updates, artificial transformations and padding. Other conditioning modes can change the number of rows.
- Pitch filtering retains inclusive MIDI pitches 21–109 and drum keys 27–88. A key combines onset, program and pitch. All drums share a drum program. Original duplicate counts come from in-range Symusic events before resampling. Extra grid losses equal the normalized deletion count minus the original duplicates. The replay checked in every training file that the post-range count agreed with the cached REMI note count and that original duplicates could not outnumber all mergers.
- [Conflict analysis](../../../experiments/midi_conflicts.py) compares each removed note with its actual first retained representative in the quantized data. A conflict changes at least one of the velocity or duration bins. Distinct affected keys count each surviving note once, even when it displaced several events. The loudest-then-longest figure counts keys whose attributes would change if that policy replaced first-wins. Neither variant is assumed preferable.
- [Distributions](distributions.csv) use one observation per file, with linear quantile interpolation. The **n** column excludes missing and undefined rates. Counts of effects use programs 120–127. Ordinary pitched counts use 0–119. Tiny parts have fewer than 16 notes in the song. `tracks` counts Score track rows. `smf_tracks` counts raw file tracks. `direct` counts explicit note targets. `structure` counts all other prediction targets. `off_grid_share` measures distance greater than 1/32 of a quarter from a sixteenth grid only in files without non-quarter meter events. Raw duration flags likewise use quarter-note units.
- [Exposure](exposure.csv) sums a cohort's notes, targets and windows before dividing by totals for the entire training pool. Cohorts overlap. Top 1% uses 772 songs sorted by absolute event count with stable tie ordering. [Token counts](token_counts.csv) use the vocabulary's original values. Program −1 is percussion. Duration `0.1.4` means one step at four steps per beat. Shares are normalized within source and field.
- [The explorer](explore.html) stores only binned totals. Each lower bound is inclusive. Missing measurements never meet a threshold, and the denominator for exposure includes all training songs in the selected source. Bins can differ in width. Heights show counts with a two-pixel minimum for nonempty bins. Hovering or focusing gives the exact count. The slider does not change the review queue.

## How the review queue was built

The rules in [midi_report.py](../../../experiments/midi_report.py) are intended for prioritizing technical inspection. They are exploratory and deliberately focus on severe losses or unusual combinations. Every selected song appears once with every applicable reason. Import checks take priority over encoding checks. Thresholds on percentages include the specified boundary.

| Reason | Criterion |
|---|---|
| Unreadable events | Raw reader failed, even though Symusic could import the file |
| Unmatched attacks | At least 10% of positive note-ons have no release |
| Pitch loss | At least 10% of parsed notes fail the pitch limits |
| Zero volume | At least 25% of positive note-ons occur under zero volume or expression |
| Rapid patch spread | At least 64 played switches, at least 20 per 1,000 non-drum attacks, at least 32 crossing a family, and either 17+ ordinary pitched programs or 5+ tiny programs |
| Timing mergers | At least 20% of in-range notes are extra mergers from grid timing |
| Attribute conflicts | At least 20% of in-range notes were discarded with a velocity or duration conflict |
| Unsupported meter | At least one meter outside 1/4 through 6/4, 3/8, 6/8 and 12/8 |
| Long gap | At least 32 consecutive bars without attacks |
| No pitched notes | No remaining program 0–119 attacks |

## Grid experiments

The fast [onset scan](../../../experiments/midi_grid.py) groups in-range attacks by program and pitch, sorts by original tick, and measures adjacent distinct ticks that round together. A cluster of k distinct ticks costs exactly k−1 attacks. It counts original duplicates separately. It rounds to nearest with ties later. A new merged pair was separate at four steps. The scan omits time signatures needing different scales. A mismatch against the real baseline would be reported separately and excluded.

The [paired replay](../../../experiments/midi_replay.py) uses the 2,048 smallest SHA-256 training token digests as a deterministic, order-independent sample, plus the full high-merger cohort. It retokenizes the source file with actual REMI settings at 4, 8 and 12 steps, keeping the maximum duration at 12 beats. The offline encoder increases only the allowed sizes for position and duration. It checks every baseline digest, note count, target count, window count, explicit and copied count, conflict count, track count and bar count. The 2,000 paired song bootstrap resamples use seed 20261215. Each draw compares aggregate counts on the same resampled songs. Songs can share underlying compositions, so the intervals describe sampling variability under a song-level assumption.

## Selection rules at duplicate keys

[The policy comparison](../../../experiments/midi_choices.py) makes an in-memory copy of normalized rows, replacing only the velocity and duration of ordinary pitched attacks with another observed pair at the same key. All candidates use the same normalized onsets, programs and pitches. Overlap is evaluated in Score steps at the next attack of the same pitch and program, including across bar boundaries. The bounded policy can never increase the length of an existing overlap.

The study re-encodes all five variants on the 2,048-song sample and the 178 songs with conflicts affecting at least 20% of in-range notes, with five in both cohorts. In full mode the original baseline is already known for all other songs. Only scores changed by bounded selection need an additional encoding there. Cases without a change reuse their verified counts.

## Playback controls

The [playback experiment](../../../experiments/midi_playback.py) is optional and uses the listening study’s separate renderer environment. Use Python 3.12, NumPy 1.26.4 and Symusic 0.5.8 with FFmpeg and ffprobe on the path. It reads `data/lakh-eval/muse.sf3`, the existing audition receipts, MIDI and MP3 files, and the two-passage MIDI created by `midi_examples`. It verifies each input and the font against the saved hashes. After rendering, refresh the HTML in the main environment.

```sh
python -m experiments.midi_playback
.venv/bin/python -m experiments.midi_examples --render
```

The six isolated sweeps play one pitch at each of the eight MIDI velocity bins in a single render. The metric is stereo RMS level in the first third of a second. Pitched programs use key 64. Percussion uses key 38.

For each panel file the audit uses four-second windows at 20% and 75% of the saved duration, with the original short-file bounds. They are numerical tests on score excerpts. No listening judgments were assigned. Earlier full-song judgments remain unchanged. The test clips notes to a two-second lead-in and the measurement window, then repeats the excerpt ten seconds apart three times. Within each render, the first two copies use identical velocities. The last uses the opposite endpoint. This controls for normalization of a whole render. Playback order is reversed in a second render. The reported difference is level at 127 minus level at 15. The balanced estimate is the mean of the differences in the two orders. Missing values indicate no events or a level below −100 dBFS. The repeated identical copies differed by at most 0.023 dB. Four previously rated full songs were re-rendered for a separate MP3 consistency check.

The A/B MIDI contains the first eight quarter notes of `71c4b667` twice at 120 BPM. Both halves end any active notes at the excerpt boundary. The first uses prepared rows, the second the bounded duplicate choice. The note-on times, programs and pitches are checked after decoding. The first render uses the original study path. The second player builds a bank of isolated notes at velocity 95 from the same SoundFont. It keeps the measured sample envelope, mixes each event with linear gain v/127 and uses a shared peak scale for the pair. This is a sensitivity test. It omits velocity-dependent changes to the individual samples’ timbre. Absolute levels across the two MP3s are not comparable.

## Checks and reproducibility

The small MIDI fixtures and model tests run without the archives. The combined suite also needs the optional quality classifier dependencies, including scikit-learn.

```sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_midi_audit.py tests/test_quality_gbt.py tests/test_score.py tests/test_score_train.py
```

All 159 checks passed in that configuration. An earlier run using default threading had 30 failures in the existing exact-resume toy pretraining checks. The differences were small floating-point discrepancies. The trainer and its tolerances are unchanged. The compressed local measurement cache preserves all 139 arrays byte for byte and occupies about 26 MB on this corpus.

## Frozen-model experiment

[The comparison script](../../../experiments/midi_loss.py) scores complete normalized songs from the Lakh Full supplement under the unmodified Lakh Clean Score checkpoint. Its training command has no supplement. The checkpoint has 29,119,979 parameters, step 11,000, training seed 37 and SHA-256 `6e91f418da223e32c8e7b817881acb412b4f48245023619d77b1473d7dd0ba30`. Each study group draws up to 64 songs with seed 92617. The comparison pool excludes all review flags and files with 100+ program messages. The redundant-message comparison also requires zero played switches on both sides.

Matching uses the nearest available control by squared log note-count distance, squared log bar-count distance and squared drum-share distance, each divided by its squared tolerance. The larger note and bar counts must each be within 1.25 times the smaller, and drum share within ten percentage points. The actual maximum ratios were 1.167 and the largest drum-share gap was 9.96 points. Controls cannot repeat within a comparison. Songs may appear in multiple comparisons. Every selected case had a match.

The objective sums the five prediction-field losses in bits. Each pair compares bits per performed note and bits per prediction target. Reported differences are means of song-level case minus control differences. The 95% intervals use 4,000 paired resamples per group. These are exploratory, unadjusted intervals conditional on the selected cases and matches. Instrumentation, style and recording practices can still differ. High surprise can indicate rare but valuable music. Low surprise can arise from repeated or missing material. This study does not measure a causal effect on downstream generation.

To interpret the gap in bits per performed note, I calculate two quantities for each song. Let D be prediction targets per performed note, and C be bits per prediction target. The pair difference in their product DC equals the difference in D times the pair mean of C, plus the difference in C times the pair mean of D. The two averages over pairs appear as `bpn_from_density` and `bpn_from_cost`. They add to the reported gap before rounding. References and part headers change D, and the mix of row types affects C. The split describes an accounting identity. It cannot isolate the effect of an instrument switch.

### Which predictions cost more?

The rapid-switch comparison stood out in the first analysis. I followed it up with a [second pass](../../../experiments/midi_program_loss.py) on the same 42 pairs. This is a descriptive breakdown of that result. The second pass computes the negative log probability for each active field on every target row and reconstructs each of the five original field sums for each song as a consistency check. It uses the original checkpoint digest and checks the target count of every song.

In the [breakdown](program_loss.csv), each role's contribution is its total bits divided by **all prediction targets** in that song. These contributions add to bits per target. The share is the fraction of target rows with that field active. Shares across roles can sum above one because a single note row predicts several attributes. Bits per occurrence use only the rows where the field was active. Each figure is averaged over songs, omitting songs without that field only for the conditional average. Each interval resamples complete pairs. These exploratory intervals are unadjusted for selection and multiple comparisons.
