"""Single-GPU REMI training and sampling for the Colab CLI or local Python."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import torch
from miditok import REMI
from tqdm.auto import tqdm

SNES = "https://codeload.github.com/georgi/music-transformer/zip/a743fced14d43fb85c2f65801b8de1d569d31038"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


if __package__:
    from .music_corpus import LAKH_SHA, build, tokenizer
    from .pretraining import batch, chunks, model_for, sampling_state, train
else:
    from music_corpus import LAKH_SHA, build, tokenizer
    from pretraining import batch, chunks, model_for, sampling_state, train


__all__ = [
    "batch",
    "chunks",
    "generate",
    "load_lakh",
    "model_for",
    "prepare",
    "tokenizer",
    "train",
]


def ensure_lakh(folder):
    cache = folder / "lakh.npz"
    if not cache.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as work:
            build(Path(work))
            for name in ("summary.json", "manifest.json", "lakh.npz"):
                tmp = folder / (name + ".tmp")
                shutil.copyfile(Path(work) / name, tmp)
                tmp.replace(folder / name)
    print((folder / "summary.json").read_text())
    return cache


def load_lakh(cache, tok, *, include_test=False):
    songs = {}
    with np.load(cache, allow_pickle=False) as data:
        if (
            str(data["source"]) != LAKH_SHA
            or json.loads(str(data["vocab"])) != tok.vocab
        ):
            raise ValueError("Incompatible Lakh cache. Rebuild the corpus.")
        for part in (
            ("train", "validation", "test") if include_test else ("train", "validation")
        ):
            lengths = data[part + "_lengths"]
            values = data[part]
            tokens = torch.from_numpy(
                values.view(np.int16)
                if values.dtype == np.uint16
                else values.astype(np.int32)
            )
            songs[part] = tokens.split(lengths.tolist())
    return songs


def extract_midi(archive, folder):
    """Read only MIDI members, retaining train/validation directory names."""
    with ZipFile(archive) as z:
        for i, name in enumerate(z.namelist()):
            path = Path(name)
            if path.suffix.lower() not in {".mid", ".midi"}:
                continue
            split = next(
                (p for p in path.parts[:-1] if p in ("train", "validation", "test")),
                "other",
            )
            target = folder / split / f"{i}.mid"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
    return folder


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def prepare(root, tok, folder=None, *, source=None):
    """Cache encoded songs once per run. Use the original splits when available."""
    root.mkdir(exist_ok=True, parents=True)
    source = source or (SNES if folder is None else str(folder.resolve()))
    cache = root / "songs.pt"
    if cache.exists():
        data = torch.load(cache, map_location="cpu", weights_only=True)
        if data.get("source") != source:
            raise ValueError("Dataset changed. Choose a new run directory.")
        if data["vocab"] != tok.vocab:
            raise ValueError("Tokenizer changed. Choose a new run directory.")
        return data["songs"]
    if folder is None:
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "snes.zip"
            urlretrieve(SNES, archive)
            return prepare(root, tok, extract_midi(archive, Path(tmp)), source=source)
    files = sorted(
        p
        for p in folder.rglob("*")
        if p.suffix.lower() in {".mid", ".midi"} and p.is_file()
    )
    explicit = (folder / "validation").is_dir()
    songs = {"train": [], "validation": []}
    seen = set()
    skipped = 0
    for p in tqdm(files, desc="Encoding MIDI"):
        part = p.relative_to(folder).parts[0]
        if part == "test" or (explicit and part not in songs):
            continue
        digest = hashlib.sha256(p.read_bytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        if not explicit:
            part = "validation" if digest[0] < 13 else "train"
        try:
            ids = tok(p).ids
            if len(ids) < 8:
                raise ValueError("too few events")
        except (ValueError, RuntimeError, IndexError, OSError, OverflowError) as exc:
            skipped += 1
            if skipped <= 3:
                print(f"Skipping {p.name}: {exc}")
            continue
        songs[part].append(torch.tensor(ids, dtype=torch.int32))
    print(f"Skipped {skipped} unreadable or short files")
    if not all(songs.values()):
        raise ValueError(
            "Need MIDI in both splits. Provide train/ and validation/ folders."
        )
    tok.save(root / "tokenizer.json")
    save({"vocab": tok.vocab, "songs": songs, "source": source}, cache)
    return songs


@torch.inference_mode()
def generate(
    root,
    prompt=None,
    new_tokens=512,
    temperature=0.95,
    seed=7,
    device=DEVICE,
    *,
    top_p=0.95,
    top_k=50,
):
    """Continue a short MIDI prefix, restricting sampling to REMI event transitions."""
    tok = REMI(params=root / "tokenizer.json")
    state = sampling_state(root)
    spec = state["spec"]
    if tok.vocab != spec["vocab"]:
        raise ValueError("Wrong tokenizer for checkpoint")
    context = spec["context"]
    model = model_for(tok, context, spec["width"], spec["layers"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    ids = [tok["BOS_None"]]
    if prompt is not None:
        ids += tok(Path(prompt)).ids[: min(256, context // 3)]
    types = {}
    for name, i in tok.vocab.items():
        types.setdefault(name.split("_")[0], []).append(i)
    choices = {
        "BOS": types["Bar"],
        "Bar": types["TimeSig"],
        "TimeSig": types["Position"],
        "Position": types["Program"],
        "Pitch": types["Velocity"],
        "PitchDrum": types["Velocity"],
        "Velocity": types["Duration"],
        "Duration": types["Program"] + types["Position"] + types["Bar"],
    }

    def allowed(_, prefix):
        last = tok[int(prefix[-1])]
        if last.startswith("Program_"):
            return types["PitchDrum" if last == "Program_-1" else "Pitch"]
        return choices[last.split("_")[0]]

    torch.manual_seed(seed)
    result = model.generate(
        torch.tensor([ids], device=device),
        do_sample=True,
        max_new_tokens=min(new_tokens, context - len(ids)),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        prefix_allowed_tokens_fn=allowed,
        use_cache=True,
    )
    events = result[0, 1:].tolist()
    while events and not tok[events[-1]].startswith("Duration_"):
        events.pop()
    if not events:
        raise ValueError("Increase new_tokens to complete a note.")
    score = tok.decode(events)
    if not score.note_num():
        raise ValueError("No notes decoded. Try a different seed.")
    path = root / f"sample-{seed}.mid"
    score.dump_midi(path)
    print(f"Step {state['step']} | {score.note_num()} notes | {path}")
    return path


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=("lakh", "snes"), default="lakh")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument(
        "--data",
        type=Path,
        help="Custom MIDI directory overriding the built-in dataset",
    )
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument(
        "--stop-at",
        type=int,
        help="Pause early without changing the learning rate schedule",
    )
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument(
        "--effective",
        type=int,
        choices=[1, 2, 4, 8, 16, 32, 64],
        default=16,
        help="Number of sequences per optimizer update",
    )
    parser.add_argument("--micro", type=int)
    parser.add_argument("--full-every", type=int, default=2500)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--sample-seed", type=int, default=7)
    parser.add_argument("--new-tokens", type=int, default=512)
    args = parser.parse_args()
    lakh = args.dataset == "lakh" and args.data is None
    if args.prepare_only and (not lakh or args.sample_only):
        parser.error("--prepare-only requires Lakh pretraining")
    if not args.sample_only:
        if lakh:
            if (args.out / "songs.pt").exists():
                parser.error("Choose a fresh run directory for Lakh.")
            cache = ensure_lakh(args.corpus_dir or args.out.parent / "lakh-clean-v1")
            if args.prepare_only:
                return
        micro = 1
        if DEVICE == "cuda":
            gpu = torch.cuda.get_device_properties(0)
            print(gpu.name)
            micro = (
                8
                if gpu.total_memory >= 35 * 2**30
                else 4
                if gpu.total_memory >= 20 * 2**30
                else 2
            )
            while micro > 1 and micro * args.context > 16384:
                micro //= 2
        tok = tokenizer()
        if lakh:
            songs = load_lakh(
                cache,
                tok,
                include_test=(args.stop_at is None or args.stop_at >= args.steps),
            )
            args.out.mkdir(exist_ok=True, parents=True)
            if not (args.out / "tokenizer.json").exists():
                tok.save(args.out / "tokenizer.json")
        else:
            if any(args.out.glob("*.pt")) and not (args.out / "songs.pt").exists():
                parser.error("Choose a fresh run directory for this dataset.")
            songs = prepare(args.out, tok, args.data)
        print({name: len(split) for name, split in songs.items()})
        train(
            args.out,
            tok,
            songs,
            steps=args.steps,
            corpus="lakh-clean-v1" if lakh else None,
            stop_at=args.stop_at,
            save_every=args.save_every,
            full_every=args.full_every,
            compile_model=args.compile,
            gradient_checkpointing=args.gradient_checkpointing,
            context=args.context,
            effective=args.effective,
            micro=args.micro if args.micro is not None else min(micro, args.effective),
        )
    generate(args.out, args.prompt, args.new_tokens, seed=args.sample_seed)


if __name__ == "__main__":
    main()
