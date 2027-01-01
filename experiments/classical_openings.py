"""Generate and score paired 32-bar continuations of every suitable 16-bar opening."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.classical_build import codec
from experiments.classical_continue import prompt
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import load, songs
from experiments.classical_motif_probe import interval
from experiments.classical_trial import PLAYERS, ROOT
from experiments.openscore import sha
from experiments.score_panel import verify
from src import classical as cl
from src import score_codec as sc
from src.score_motif import MIN_LAG, RUN, expected_events, lines, matches, sequences
from src.score_sampling import Policy, ScoreSampler

GIVEN = 16
TOTAL = 48
ARMS = ("baseline", "qwen3")


def openings(c, *, ensemble_only=False):
    records = []
    for r, packed in songs(TARGET, c, "validation"):
        at = np.flatnonzero(packed[:, 0] == c.bar)
        if len(at) < TOTAL:
            continue
        opening = packed[: at[GIVEN]]
        if not (opening[:, 0] == c.note).any():
            continue
        prefix = prompt(opening, c, given=GIVEN, length=TOTAL)
        if ensemble_only:
            prefix = prefix[: np.flatnonzero(prefix[:, sc.KIND] == sc.BAR)[0] + 1]
        ref = packed[: at[TOTAL]] if len(at) > TOTAL else packed
        records.append((r, prefix, ref))
    return sorted(records, key=lambda item: item[0]["digest"])


def tag(prefix, meta, rec, seed):
    return {
        "piece": rec["digest"],
        "seed": seed,
        "prefix": hashlib.sha256(prefix.tobytes()).hexdigest(),
        "temperature": 0.95,
        "given": int((prefix[:, sc.KIND] == sc.BAR).sum()) - 1,
        "length": TOTAL,
        "weights": meta["weights"],
        "corpus": meta["corpus"],
    }


def read(path, info, c, prefix):
    with np.load(path, allow_pickle=False) as data:
        if json.loads(str(data["info"])) != info:
            raise ValueError(f"Another model or opening in {path}")
        raw = data["score"]
    if not np.array_equal(raw[: len(prefix)], prefix):
        raise ValueError("Altered opening")
    verify(raw, c)
    return raw


@torch.inference_mode()
def generate(root, player, *, ensemble_only=False):
    folder = root / ("ensemble-panel" if ensemble_only else "opening-panel") / player
    folder.mkdir(exist_ok=True, parents=True)
    model, c, meta = load(root / PLAYERS[player][1] / "best.pt", TARGET)
    for i, (r, prefix, _) in enumerate(openings(c, ensemble_only=ensemble_only)):
        seed = 5500 + i
        path = folder / f"{seed}.npz"
        info = tag(prefix, meta, r, seed)
        if not path.exists():
            sampler = ScoreSampler(
                model, c, seed, Policy(length=TOTAL, temperature=0.95)
            ).prime(prefix)
            raw = sampler.generate()
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, score=raw, info=json.dumps(info))
            read(temp, info, c, prefix)
            temp.replace(path)
        else:
            raw = read(path, info, c, prefix)
        print(player, i + 1, len(raw), int(raw[-1, 0]), flush=True)


def opening_matches(events, bars):
    """Return local note indices in each part, preferring a literal match when possible."""
    for part, line in zip(np.unique(events[:, 1]), lines(events, bars), strict=True):
        pos, pitch, dt, valid = line
        keys = defaultdict(list)
        for i, key in sequences((np.arange(len(pos)), pitch, dt, valid), RUN):
            if pos[i + RUN - 1] < GIVEN:
                keys[key].append(i)
            elif pos[i] >= GIVEN:
                eligible = [j for j in keys.get(key, []) if pos[i] - pos[j] >= MIN_LAG]
                if eligible:
                    source = next(
                        (j for j in reversed(eligible) if pitch[i] == pitch[j]),
                        eligible[-1],
                    )
                    yield int(part), source, i, int(pitch[i]) - int(pitch[source])


def statistics(packed, c):
    starts = np.flatnonzero(packed[:, 0] == c.bar)
    if not GIVEN < len(starts) <= TOTAL:
        raise ValueError("Bad length")
    bars = (packed[:, 0] == c.bar).cumsum()[packed[:, 0] == c.note] - 1
    events, _, _ = expected_events(packed, c)
    _, returns, transpositions, _ = matches(events, bars, len(starts))
    matched = set()
    shifted = False
    for part, _, _, change in opening_matches(events, bars):
        matched.add(part)
        shifted |= bool(change)
    signatures = [
        x.tobytes() if (x[:, 0] == c.note).any() else None
        for x in np.split(packed, starts[1:])
    ]
    exact = any(
        signatures[a : a + 4] == signatures[b : b + 4]
        for a in range(GIVEN - 3)
        if all(signatures[a : a + 4])
        for b in range(max(GIVEN, a + MIN_LAG), len(starts) - 3)
    )
    return {
        "bars": len(starts),
        "anywhere": int(returns.any()),
        "anywhere_shifted": int(transpositions.any()),
        "return": int(bool(matched)),
        "non_piano": int(any(cl.SLOTS[p][0] != 0 for p in matched)),
        "shifted": int(shifted),
        "four_bars": int(exact),
        "parts": [cl.SLOTS[p][1] for p in sorted(matched)],
    }


def compare(root, *, ensemble_only=False):
    c = codec()
    weights = {k: sha(root / PLAYERS[k][1] / "best.pt") for k in ARMS}
    corpus = sha(TARGET / "classical.npz")
    records = []
    folder = root / ("ensemble-panel" if ensemble_only else "opening-panel")
    for i, (r, prefix, original) in enumerate(openings(c, ensemble_only=ensemble_only)):
        seed = 5500 + i
        info = {
            "seed": seed,
            "piece": r["digest"],
            "group": r["group"],
            "source": r["source"],
            "written": statistics(original, c),
        }
        for k in ARMS:
            path = folder / k / f"{seed}.npz"
            desc = tag(prefix, {"weights": weights[k], "corpus": corpus}, r, seed)
            raw = read(path, desc, c, prefix)
            decoded = c.decode(raw, partial=True)
            at = np.flatnonzero(decoded[:, 0] == c.bar)[GIVEN]
            stop = np.flatnonzero(original[:, 0] == c.bar)[GIVEN]
            if not ensemble_only and not np.array_equal(decoded[:at], original[:stop]):
                raise ValueError("Different opening from the original")
            end = {sc.EOS: "complete", sc.MORE: "continuation"}.get(
                int(raw[-1, sc.KIND]), "limit"
            )
            info[k] = {
                **statistics(decoded, c),
                "end": end,
                "file": str(path.relative_to(root)),
                "sha256": sha(path),
            }
        records.append(info)
    groups = [r["group"] for r in records]
    results = {
        "weights": weights,
        "given": 0 if ensemble_only else GIVEN,
        "corpus": corpus,
        "n": len(records),
        "works": len(set(groups)),
        "pieces": records,
        "summary": {},
        "endings": {k: Counter(r[k]["end"] for r in records) for k in ARMS},
    }
    for field in (
        "return",
        "non_piano",
        "shifted",
        "four_bars",
        "anywhere",
        "anywhere_shifted",
    ):
        diff = [r["qwen3"][field] - r["baseline"][field] for r in records]
        results["summary"][field] = {
            k: sum(r[k][field] for r in records) for k in (*ARMS, "written")
        }
        results["summary"][field]["paired"] = interval(diff, groups)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--generate", choices=ARMS)
    parser.add_argument(
        "--ensemble-only",
        action="store_true",
        help="Give only the palette and first meter, with no notes",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.generate:
        generate(args.root, args.generate, ensemble_only=args.ensemble_only)
    else:
        results = compare(args.root, ensemble_only=args.ensemble_only)
        filename = (
            "qwen3-ensembles.json" if args.ensemble_only else "qwen3-openings.json"
        )
        (args.root / filename).write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
        print(results["n"], results["works"], results["summary"])
