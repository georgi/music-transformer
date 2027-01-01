"""Rebuild the optimized batches from the paired classical runs' own source files.

Only use trusted, locally created training archives. Each one runs in a clean
directory with the original preprocessing code and the standalone classical data.
"""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def replay(corpus, seed):
    # This function runs in the extracted version of the training project.
    import torch

    from src import classical, compound_codec, pretraining, score_codec, score_train

    torch.set_num_threads(2)
    codec = score_codec.ScoreCodec(classical.vocabulary())
    cache = compound_codec.build_cache(corpus, "compound.npz")
    data, digest = score_train.load(
        cache, codec, 8192, splits=("train",), seed=seed, transpose=4
    )
    rows = data["train"]
    stream = rows.indices(seed, 0, 4)
    hasher = hashlib.sha256()
    counts = []
    events = 0
    for groups in pretraining.prefetched(
        rows, stream, 3500, 8, 4, score_codec.PAD, False
    ):
        count = 0
        for x, n in groups:
            a = x.numpy()
            hasher.update(struct.pack("<4Q", *a.shape, n))
            hasher.update(a.tobytes())
            count += int(a[..., score_codec.COUNT].sum())
            events += n
        counts.append(count)
    print(
        json.dumps(
            {
                "corpus": digest,
                "seed": seed,
                "batches": len(counts),
                "notes": sum(counts),
                "events": events,
                "sha256": hasher.hexdigest(),
                "counts": counts,
            }
        )
    )


def check(folder, seed, corpus):
    from experiments.colab import verify_source

    m = json.loads((folder / "run.json").read_text())
    command = m["command"]
    for field, v in {
        "seed": seed,
        "steps": 3500,
        "effective": 8,
        "micro": 4,
        "transpose": 4,
    }.items():
        if int(command[command.index("--" + field) + 1]) != v:
            raise ValueError(f"{field} in the recorded command differs from replay")
    archive = folder / f"code-{m['session']}.zip"
    verify_source(archive, m)
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(archive) as z:
            for name in m["sources"]:
                if not name.endswith(".py"):
                    continue
                target = Path(work) / name
                if not target.resolve().is_relative_to(Path(work).resolve()):
                    raise ValueError("Source path outside working directory")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
        script = Path(work) / "replay.py"
        script.write_bytes(Path(__file__).read_bytes())
        done = subprocess.run(
            [sys.executable, script, "--worker", corpus.resolve(), str(seed)],
            cwd=work,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
    data = json.loads(done.stdout.strip().splitlines()[-1])
    counts = data.pop("counts")
    if len(counts) != 3500 or data["corpus"] != m["corpus"]:
        raise ValueError("Replay has a different length or corpus")
    for row in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()):
        if "train_loss" in row and row["notes"] != counts[row["step"] - 1]:
            raise ValueError(
                f"Different note count for {folder} at update {row['step']}"
            )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research/classical"))
    parser.add_argument(
        "--corpus", type=Path, default=Path("data/training/classical/classical.npz")
    )
    args = parser.parse_args()
    results = {}
    for seed, root in [(37, args.root), (71, args.root / "seed71")]:
        for name in ("score-v1", "qwen3-v1"):
            data = check(root / name, seed, args.corpus)
            print(seed, name, data, flush=True)
            if results.setdefault(seed, data) != data:
                raise ValueError(
                    f"Backbones trained on different tensors for seed {seed}"
                )
    (args.root / "qwen3-batches.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        replay(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
