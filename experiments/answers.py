"""Audit synthetic training variants before launching Score pretraining.

Inspect only the train member of the cache. Validate the re-encoded score by
decoding the first five columns and comparing the resulting performance with
the intended changes. The input archive is never modified.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src import score_codec as sc
from src.event_data import normalize
from src.score_augment import MODES, VERSION, Augment


def audit(cache, context=8192, seed=37, limit=None, check=True, modes=("answers",)):
    with np.load(cache, allow_pickle=False) as data:
        codec = sc.ScoreCodec(json.loads(str(data["vocab"])))
        transform = Augment(codec, modes)
        corpus = str(data["source_sha256"])
        songs = np.split(data["train"], data["train_lengths"].cumsum()[:-1])
    counts = Counter()
    choices = {}
    digest = hashlib.sha256()
    for i, song in enumerate(songs[:limit]):
        if i and i % 500 == 0:
            print(i, counts["edits"], counts["changed_tail"], flush=True)
        for block, section in codec.sections(song, context):
            n = int(block[:, sc.COUNT].sum())
            if not n:
                continue
            idx = counts["windows"]
            counts.update(windows=1, notes=n, targets=len(block) - 1)
            other, trace = transform.variant(block, section, context, seed + idx)
            if trace is None:
                continue
            choice = trace.get("answers", {})
            if check:
                edited, repeated = transform.edit(section, seed + idx)
                if repeated != trace:
                    raise ValueError("Non-deterministic augmentation")
                expected = normalize(edited, codec.vocab, "ordered")
                played = codec.decode(other[:, :5])
                np.testing.assert_array_equal(expected, played)
                np.testing.assert_array_equal(
                    codec._encode(
                        played, block[0, 0] == sc.CONT, block[-1, 0] == sc.MORE, True
                    )[0],
                    other,
                )
            counts.update(
                edits=1,
                eligible_notes=n,
                changed_tail=int(choice.get("changed_tail", False)),
                in_palette=int(choice.get("existing", False)),
                moved=choice.get("attacks", 0),
                extra_targets=len(other) - len(block),
            )
            for mode in trace:
                counts[mode] += 1
                if mode != "answers":
                    counts[mode + "_notes"] += trace[mode]["notes"]
            digest.update(idx.to_bytes(8, "little"))
            digest.update(other.astype("<i2", copy=False).tobytes())
            choices[str(idx)] = dict(song=i, **trace)
    return {
        "version": VERSION,
        "augment": transform.modes,
        "corpus": corpus,
        "context": context,
        "seed": seed,
        "checked": check,
        "sha256": digest.hexdigest(),
        "counts": dict(counts),
        "choices": choices,
    }


def main():
    root = Path("data/research")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=root / "compound.npz")
    p.add_argument("--augment", choices=MODES, nargs="+", default=("answers",))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--limit", type=int)
    p.add_argument("--quick", action="store_true", help="Skip decoder round trip")
    args = p.parse_args()
    result = audit(
        args.cache, args.context, args.seed, args.limit, not args.quick, args.augment
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(result["counts"], result["sha256"], flush=True)


if __name__ == "__main__":
    main()
