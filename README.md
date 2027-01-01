# Music Transformer

[Classical-only model and data](docs/classical.md) · [Listen and browse 1,698 scores](data/research/classical/study.html) · [Classical MIDI collection](data/training/classical/classical-midi.zip)

[Qwen3 and Llama on classical scores](docs/classical-qwen3.md) · [Compare continuations by ear](data/research/classical/qwen3-listen.html) · [Change a reference and hear the result](data/research/classical/qwen3-cue.html) · [Explore attention heads](data/research/classical/qwen3-maps.html) · [Paired loss curves](data/research/classical/qwen3-curves.html)

For classical pretraining, the [Qwen3 recipe](docs/classical-qwen3.md#reproduce-the-comparison) improved held-out note prediction by 9.8% with 29M parameters. [Listen to 13 seconds of the orchestra](data/research/classical/seed71/qwen3-panel-48-5/sample-339-excerpt.mp3) or [download the offline study and paired MIDI](data/research/classical/qwen3-study.zip).

[What we learned](docs/learnings.md) · [Score architecture](docs/score-architecture.md) · [Training curves and experiments](docs/experiments.html) · [Interactive activation study](docs/inside-the-transformer.html) · [Whole-song pretraining guide](docs/pretraining-research.md) · [Earlier results](docs/design-and-ml.md)

[Blind listening test](data/research/listen/blind.html) · [Five model samples with MIDI](data/research/listen/five-songs.zip) · [Training data augmentation](docs/data-augmentation.md) · [Compare the 16 pilots](docs/augmentation-results.html) · [Hear seven variations](data/research/listen/augmentation.html)

[Review 150 MIDI arrangements](docs/quality/review.html) · [Classifier results](docs/quality/README.md) · [Listening labels](docs/quality/labels.csv) · [New MIDI training data](docs/training-data.md)

## Whole-song pretraining with the Colab CLI

The Score model writes the length and instrument list, then generates each bar one instrument at a time. An instrument can write notes or bring back its own earlier part. With this lossless shorthand, 96.9% of training songs fit in 8,192 events after duplicate cleanup. An optional Outline model writes a plan for every bar before it plays the first note.

Use Python 3.12 locally with PyTorch and the versions in `requirements-colab.txt`. From the project root, start with the Lakh Clean cache at `data/lakh.npz` and an authenticated [Colab CLI](https://github.com/googlecolab/colab-cli). The commands below start a fresh training run and generate four listening samples from the best full validation checkpoint.

```bash
colab sessions
colab usage
python -m experiments.colab --view score --out data/research/my-score \
  --gpu A100 --steps 11000 --micro 4 --effective 8 --temporary-optimizer
python -m experiments.score_panel --weights data/research/my-score/best.pt \
  --out data/research/my-score/listening --panel listening --threads 2 --capture 2048
python -m experiments.score_playback --weights data/research/my-score/best.pt \
  data/research/my-score/listening/sample-*.mid
```

The launcher retries allocation, uploads a snapshot of the code and data, tracks losses, downloads resumable checkpoints during training and releases the VM on verified success. GPU time consumes Colab units. With `--temporary-optimizer` the local optimizer backup is removed after completion. The weights, loss curves, run settings and code archive remain. See [the experiment guide](docs/pretraining-research.md) for recovery, controlled comparisons and activation interventions.

## Earlier compound pretraining on Colab

The 28.7M-parameter model uses one main Transformer step per note. The nested decoder predicts position, instrument, pitch, velocity and duration in order. Bar and meter events keep silent measures explicit. Training uses 8,192 rows per window, distinct song-start and continuation markers, and EOS at actual endings. The main Llama decoder retains full causal attention. An additional attention layer reads summaries of completed bars, with learnable preferences for distances of 1, 2, 4, 8, 16 and 32 bars. See the [research notes](docs/song-structure.md).

Run from the repository root with a local Lakh Clean cache at `data/lakh.npz` and an authenticated Colab CLI. If you have the corpus on Drive from the REMI run, copy the existing `lakh-clean-v1/lakh.npz` into that location. The compound launcher uses an A100 and transfers the cache directly to a dedicated VM.

```bash
python3 colab_compound.py --out data/lakh-eval/compound-v1
```

The default schedule is 11,000 updates with four windows per update, BF16, and a 300-step warmup before cosine decay. The CLI retries unavailable allocations, checks the uploaded corpus hash, runs held-out evaluation on the best full-validation checkpoint, then generates the same four seeds at top-p 1.0 and 0.95. The local output folder contains the full-distribution samples, a `nucleus/` subfolder for 0.95, structural reports, loss.csv, loss.html, metrics.jsonl, best.pt and last.pt. Loss is total negative log likelihood including control events divided by the note count in bits. It has different units from the legacy REMI curve.

Keep the launcher alive for local backups every 1,000 updates. It stops the VM after verified downloads. If monitoring is interrupted, the detached job can keep running and using compute units. Reconnect with `python3 colab_compound.py --session SESSION_NAME --monitor --out data/lakh-eval/compound-v1`. If the VM is gone, use the same output directory with `--resume` to restore the most recent local backup on a new VM. To continue a completed schedule once, add `--resume --extend --steps 22000`. After a failure inspect the log and release the VM with `colab stop -s SESSION_NAME` when recovery is complete. A local or remote invocation of `python -m src.compound_train --data data/lakh.npz --out RUN_DIR` resumes a compatible checkpoint in that directory. Use `--no-form` on a fresh directory to train the ablation without bar memory.

## Original REMI baseline

Train a 27.5M-parameter Llama decoder on multi-instrument REMI events from your terminal. The Colab CLI launcher uses a dedicated GPU session, saves checkpoints to Google Drive and generates MIDI from the best validation checkpoint.

## Train with the Colab CLI

Install [Google's CLI](https://github.com/googlecolab/colab-cli) with `uv tool install google-colab-cli` if needed. The launcher uses the CLI 0.8.1 command set and Python 3.10+ locally. Run these commands from the repository root.

```bash
colab sessions
colab usage
python3 colab_train.py --prepare-only
python3 colab_train.py --gpu L4 --stop-at 25
```

Sign in with the account that has Colab benefits and approve the Drive mount when prompted. GPU sessions consume compute units. The preparation command builds the Lakh Clean cache once on a CPU VM. If you skip preparation, the first training session builds the cache on its own VM. The last command runs 25 updates of a 3,000-step pretraining schedule. Treat the first sample as a pipeline check.

Continue the same run, or generate a new sample after training.

```bash
python3 colab_train.py --gpu L4
python3 colab_train.py --sample-only --sample-seed 19 --new-tokens 1024
```

### Waiting for a machine

The launcher retries temporary allocation refusals every 60 seconds until the requested machine becomes available. The Colab CLI may also back off internally during a single attempt. Press Ctrl-C while waiting to cancel. Use `--max-attempts 10` to cap attempts or `--retry-seconds 0` to disable launcher retries.

```bash
python3 colab_train.py --gpu A100 --steps 30000 --retry-seconds 60
```

If an allocation times out or returns a gateway error, the launcher checks `colab sessions` before retrying. It stops on an uncertain assignment, an entitlement or authentication error, or a failure after allocation. Drive authorization may require your input once the VM is ready. If the mount takes more than 10 minutes, the launcher cancels it and requests VM shutdown.

The launcher streams logs and requests shutdown of its own VM on exit. Keep the terminal connected. If the launcher is killed or loses connectivity, check `colab sessions` and use `colab stop -s SESSION_NAME` for any leftover VM. Avoid concurrent jobs with the same run name.

### Long-context Lakh run

The 8,192-token experiment uses a separate run directory and four sequences per optimizer update. Start or resume it with the same command.

```bash
python3 colab_train.py --gpu A100 --run lakh-8192-v1 --steps 30000 --context 8192 --effective 4 --micro 4 --new-tokens 7168
```

This keeps the maximum positions per update at 32,768. For lower VRAM usage, set `--micro 2` or `--micro 1` while keeping `--effective 4`. In the Lakh training cache, non-final 8,192-token chunks span a median of 34 bars, compared with 8 bars at 2,048. This is a context coverage measurement. Musical quality needs separate evaluation.

### Pretraining corpus

The default run starts from random weights on the Clean MIDI subset of [Colin Raffel’s Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/). The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See Colin Raffel, *Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching*, PhD thesis, 2016.

The builder verifies the archive SHA-256, skips unparseable scores, keeps 16–100,000 notes and at least 64 REMI tokens per file, and removes identical token sequences. It keeps variants together using normalized artist and title, token hashes and matching opening pitch intervals for sufficiently varied sequences. This heuristic can miss covers or group songs with similar intros. A stable hash assigns approximately 93% of groups to training, 5% to validation and 2% to test. Test data is reserved for evaluating the selected checkpoint at the end of a Lakh run.

The local build retained 14,827 training files (332,819,855 tokens), 844 validation files and 273 test files. It excluded 225 files during parsing and filtering and 1,087 duplicate sequences. At the default 2,048-token context there are 181,139 training chunks. The default 3,000 updates visit 48,000 distinct chunks, about 26.5% of an epoch. With 16 chunks per update, the first epoch finishes during update 11,322.

The shared Drive folder `music-transformer/lakh-clean-v1` contains `lakh.npz`, `summary.json` and a song-level `manifest.json`. To prepare and inspect the same data locally, use `python src/music_corpus.py data --workers 4` and `python src/colab_music.py --out data/lakh-v1 --corpus-dir data --prepare-only`. Colab builds its own copy independently.

### Checkpoints and data

Run files live in **My Drive → music-transformer → lakh-v1**. The trainer checks each checkpoint archive before publishing it. It resumes automatically from `last.pt` and falls back to `previous.pt` if the latest file is missing or unreadable. If neither is usable and saved weights remain, the trainer stops to protect them. Restore a complete checkpoint or choose another `--run`. Older checkpoints migrate to the shuffled sampler at the saved update offset. The trainer retains earlier quick-validation weights in `legacy-best.pt`.

Every 250 updates and at a planned pause, the trainer saves progress and checks a fixed sample of 256 validation chunks. Every 2,500 updates and at completion it runs full validation instead. Adjust these intervals with `--save-every` and `--full-every`. Only full validation can select `best.pt`. Generation uses the latest resume weights until the first full validation. Reusing the same seed replaces `sample-7.mid`. An unexpected disconnect can lose work since the last save.

Use the same run name and settings to resume. Increasing `--steps` extends the cosine decay from the current learning rate after warmup. A completed schedule continues at its final learning rate. For example, to extend the default run to 30,000 total updates, run `python3 colab_train.py --gpu A100 --steps 30000`. Keep that total on subsequent resumes. Use a new run name for a shorter schedule, changed corpus or context. Use `--dataset snes` for a separate SNES-only run.

The cache does not detect edits inside an existing dataset directory. To use your own raw MIDI files, point the VM at a Drive folder.

```bash
python3 colab_train.py --run my-midi --gpu A100 --context 4096 --data /content/drive/MyDrive/midi
```

For custom MIDI, use `train/` and `validation/` subfolders for an explicit split. Otherwise the trainer holds out roughly 5% of files by content hash. It skips top-level `test/` and exact duplicates. Split related arrangements together to avoid leakage. For continuation, pass `--prompt /content/drive/MyDrive/example.mid` to sample from up to 256 prompt tokens.

### Loss curves

Drive stores raw training events in each run's `metrics.jsonl`. To reproduce the local chart, copy the logs from `lakh-v1` and `lakh-8192-v1` to `data/lakh-eval/stats/` as `lakh-v1.jsonl` and `lakh-8192-v1.jsonl`. Either file works alone. Run `python3 training_stats.py data/lakh-eval/stats` to export `loss.csv` and a self-contained `loss.html` in the same folder.

During an 8K run, add `--live logs/resume8.log --watch` to include the active terminal log and check for updates every 20 seconds. Reload the HTML to see new points. The export keeps the latest branch after a rollback and shows the mean of ten consecutive logged training losses separately from quick and full validation. Each training point represents one optimizer update. The original logs retain the complete history.

### Training details

The default uses 8 layers, 8 heads, width 512, 2,048 tokens, PyTorch SDPA, native BF16 where available and scaled FP16 on other CUDA GPUs. AdamW excludes normalization weights from decay. The learning rate peaks at 0.0003 after warmup. By default each update uses 16 chunks from deterministic shuffled epochs. The trainer groups similar lengths within an update, excludes padding from loss and weights accumulated gradients by the number of targets. On CUDA, a background worker prepares pinned batches for nonblocking transfers.

The trainer logs loss, learning rate, gradient norm before clipping, tokens per second, epoch progress, peak allocated GPU memory, validation perplexity and final Lakh test loss to `metrics.jsonl`. Metrics are append-only, so steps may recur after recovery. If GPU memory is tight, try `--micro 1` or `--gradient-checkpointing`. Use `--compile` to benchmark PyTorch compilation on longer runs. Both options are off by default.

For local testing with Python 3.12, install `torch>=2.6`, `pytest` and `-r requirements-colab.txt` in a fresh environment. Run `python -m pytest tests/test_colab_music.py tests/test_pretraining.py tests/test_colab_retry.py`. The standalone trainer also accepts `python src/colab_music.py --out data/local --data midi/snes --stop-at 2`.

## Legacy Lightning workflow

The original Hydra entry point uses separate dependencies and checkpoint formats. The Colab trainer starts from scratch and cannot resume Lightning checkpoints.

### Dataset

The model is trained on a combination of the Lakh MIDI Dataset and/or the MAESTRO dataset, providing a diverse collection of musical pieces for learning the structure and patterns in music.

### Features

- Utilizes the powerful LLAMA model from the Hugging Face Transformers library
- Trains the model using PyTorch Lightning for efficient and scalable training
- Employs Hydra for configuration management, making it easy to experiment with different settings
- Supports training on the Lakh MIDI Dataset and the MAESTRO dataset

### Installation

1. Clone the repository:

   ```
   git clone https://github.com/georgi/music-transformer.git
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

### Usage

1. Prepare your training data:

   ```
   python preprocess.py lmd
   python chunker.py
   ```

2. Train the Music Transformer model:

   ```
   python run.py
   ```

3. Generate new music pieces:
   TBD

4. Enjoy the generated music!

## Contributing

Contributions are welcome! If you find any issues or have suggestions for improvements, please open an issue or submit a pull request.

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgements

- [Hugging Face](https://huggingface.co/) for providing the powerful 🤗 Transformers library
- [LLaMA](https://arxiv.org/abs/2302.13971) for the underlying language model architecture
- [Pop Music Transformer](https://arxiv.org/abs/2002.00212)
- [Music Transformer](https://magenta.tensorflow.org/music-transformer)

### Measuring loops and phrase returns

Run `python song_structure.py path/to/samples/*.mid` with the local Lakh cache. The default outputs are `data/lakh-eval/structure/report.json` and `report.svg`. The first panel, when available, illustrates a phrase return from validation. Use 7,168-token generations for comparison with the fixed reference budget. The script drops the potentially incomplete last bar on both sides. Reference windows start at validation chunk boundaries and are matched within 20% of each sample's bar count. Windows can come from the same song.

The score is Jaccard similarity between sets of (position, program, pitch) events. A loop needs three or more consecutive cycles of one to four bars with at least 80% similarity for each corresponding bar. Loop share counts repeated bars after the first cycle. A candidate return needs two four-bar phrases at least eight bars apart averaging 65% similarity, with an intervening phrase below 35% similarity to the first. These are diagnostics. They can miss transposed themes and mistake a persistent backing part for a repeated arrangement.

To compare sampling settings, use `src.colab_music.generate` on the same device with the same seeds and `new_tokens=7168`. Use separate output folders with the same best.pt and tokenizer.json since the filenames depend on seed. The defaults are `top_p=0.95, top_k=50`. Use `top_p=1.0, top_k=0` to remove both cutoffs while retaining the REMI grammar and temperature.
