"""Small, matched pretraining experiments with one change at a time.

The selection is made on the host. A GPU sees only a subset of training
songs and clean validation songs. Every arm starts at the same seed-specific
initialization and trains for the same number of updates. Validation is on
the final update, even if an earlier checkpoint had a lower loss.
"""

import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.colab import sha

VERSION = 1
MODES = ["answers", "thin", "dynamics", "articulation"]
ARMS = {
    "original": (0, []),
    "transpose": (5, []),
    "answers": (0, ["answers"]),
    "thin": (0, ["thin"]),
    "dynamics": (0, ["dynamics"]),
    "articulation": (0, ["articulation"]),
    "mixed": (0, MODES),
    "mixed_key": (5, MODES),
}
DESIGN = {
    "seeds": [37, 83],
    "draw_seed": 126735,
    "train": 1536,
    "validation": 256,
    "train_args": {
        "width": 256,
        "layers": 4,
        "context": 8192,
        "steps": 1200,
        "lr": 0.0003,
        "effective": 8,
        "micro": 4,
        "full_every": 600,
        "save_every": 300,
    },
}


def jobs(design=DESIGN, names=None):
    if names is None:
        names = list(ARMS)
    if not names or names[0] != "original" or len(set(names)) != len(names):
        raise ValueError("Require one control followed by distinct treatments")
    return {
        f"{arm}-{seed}": {
            "arm": arm,
            "seed": seed,
            "transpose": ARMS[arm][0],
            "augment": ARMS[arm][1],
        }
        for seed in design["seeds"]
        for arm in names
    }


def select(cache, overlaps, target, design=DESIGN, names=None):
    """Package the selected songs. Do not copy or open the test split."""
    import numpy as np

    from src.compound_codec import VERSION as codec_version
    from src.music_corpus import LAKH_SHA

    rng = random.Random(design["draw_seed"])
    records = json.loads(overlaps.read_text())["8"]["records"]
    with np.load(cache, allow_pickle=False) as data:
        if str(data["source"]) != LAKH_SHA or int(data["version"]) != codec_version:
            raise ValueError("Need the original compound corpus")
        payload = {k: data[k] for k in ("vocab", "version", "source")}
        ids = {}
        for split in ("train", "validation"):
            lengths = data[split + "_lengths"]
            eligible = list(range(len(lengths)))
            if split == "validation":
                if set(records) != set(map(str, eligible)):
                    raise ValueError("Validation IDs disagree with the overlap audit")
                eligible = [i for i in eligible if not records[str(i)]["matches"]]
            selected = rng.sample(eligible, design[split])
            songs = np.split(data[split], lengths.cumsum()[:-1])
            payload[split] = np.concatenate([songs[i] for i in selected])
            payload[split + "_lengths"] = lengths[selected]
            ids[split] = selected
            del songs
        origin = str(data["source_sha256"])
    config = {
        "version": VERSION,
        "design": design,
        "jobs": jobs(design, names),
        "song_ids": ids,
        "source_corpus": origin,
        "overlap": sha(overlaps),
    }
    # Bind checkpoints to this subset. They cannot pass the full-data gate.
    digest = hashlib.sha256(json.dumps([origin, ids], sort_keys=True).encode())
    for name in ("train", "validation"):
        digest.update(payload[name + "_lengths"].tobytes())
        digest.update(payload[name].tobytes())
    config["corpus"] = digest.hexdigest()
    payload.update(source_sha256=config["corpus"], study=json.dumps(config))
    with target.open("xb") as f:
        np.savez_compressed(f, **payload)
    return config


def run_one(folder, cache, config, name, device):
    import numpy as np
    import torch

    from experiments.heldout import evaluate
    from src.pretraining import read_checkpoint
    from src.score_train import train

    job = config["jobs"][name]
    settings = config["design"]["train_args"]
    print("Pretraining", name, settings, flush=True)
    with TemporaryDirectory(dir=folder) as work:
        run = Path(work)
        train(
            run,
            cache,
            device=device,
            **settings,
            **{k: job[k] for k in ("seed", "transpose", "augment")},
        )
        saved = read_checkpoint(run / "last.pt")
        if (
            saved["step"] != settings["steps"]
            or saved["run"]["digest"] != config["corpus"]
        ):
            raise ValueError("Incomplete or mismatched pretraining arm")
        weights = run / "final.pt"
        torch.save(
            {k: saved[k] for k in ("spec", "run", "model", "vocab", "step")}, weights
        )
        with np.load(cache, allow_pickle=False) as data:
            val = np.split(data["validation"], data["validation_lengths"].cumsum()[:-1])
        result = evaluate(
            weights,
            (saved["vocab"], config["corpus"], val, []),
            device,
            micro=min(2, settings["micro"]),
            fp32=True,
        )
        result.update(
            name=name,
            job=job,
            run=saved["run"],
            spec=saved["spec"],
            ids=config["song_ids"]["validation"],
            split="validation",
        )
        (run / "validation.json").write_text(json.dumps(result, allow_nan=False))
        archive = folder / (name + ".zip")
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_STORED) as z:
            for file in ("final.pt", "metrics.jsonl", "validation.json"):
                z.write(run / file, file)
        print("Pilot result", name, sha(archive), result["all"]["bpn"], flush=True)
        return archive


def execute(cache, folder, device="cuda"):
    import numpy as np
    import torch

    torch.set_num_threads(2 if device == "cuda" else 1)
    with np.load(cache, allow_pickle=False) as data:
        config = json.loads(str(data["study"]))
        if config["version"] != VERSION or "test" in data.files:
            raise ValueError("Unexpected pilot inputs")
    folder.mkdir(exist_ok=True, parents=True)
    for name in config["jobs"]:
        run_one(folder, cache, config, name, device)
        if device == "cuda":
            torch.cuda.empty_cache()
    print("Pilots complete", len(config["jobs"]), flush=True)


def validate(config, name, archive, digest):
    """Verify every output before allowing the remote session to close."""
    if sha(archive) != digest:
        raise ValueError(f"Transfer mismatch for {name}")
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != ["final.pt", "metrics.jsonl", "validation.json"]:
            raise ValueError("Unexpected study artifact")
        result = json.loads(z.read("validation.json"))
        metrics = z.read("metrics.jsonl")
        with z.open("final.pt") as f:
            weights = hashlib.file_digest(f, "sha256").hexdigest()
    job = config["jobs"][name]
    args = config["design"]["train_args"]
    notes = result["per_song"]["notes"]
    logged = [json.loads(s) for s in metrics.splitlines()]
    run = result["run"]
    if (
        result["job"] != job
        or result["name"] != name
        or result["split"] != "validation"
        or result["ids"] != config["song_ids"]["validation"]
        or result["step"] != args["steps"]
        or result["weights_sha256"] != weights
        or run["digest"] != config["corpus"]
        or run["seed"] != job["seed"]
        or run["transpose"] != job["transpose"]
        or run.get("augment", []) != job["augment"]
        or any(run[k] != args[k] for k in ("steps", "micro", "effective", "lr"))
        or any(result["spec"][k] != args[k] for k in ("width", "layers", "context"))
        or len(notes) != len(result["ids"])
        or min(notes) < 1
        or result["all"]["notes"] != sum(notes)
        or not 0 < result["all"]["bpn"] < 100
        or logged[-1]["step"] != args["steps"]
        or not logged[-1]["full"]
        or logged[-1]["validation_notes"] != sum(notes)
    ):
        raise ValueError("Pilot result does not match the pretraining plan")
    return result, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("lakh.npz"))
    parser.add_argument("--out", type=Path, default=Path("pilots"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    execute(args.cache, args.out, args.device)


if __name__ == "__main__":
    main()
