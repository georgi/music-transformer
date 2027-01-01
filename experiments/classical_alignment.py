"""Try a causal reference disambiguation rule with frozen music players.

Only the reference label consumed by the model can change. All future targets,
including their original nearest-source labels, are scored without modification.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import load, songs
from experiments.classical_timing import paired_bits
from experiments.classical_trial import PLAYERS, ROOT
from src import score_codec as sc


class ReferenceHistory:
    """Track only received parts, grouped by instrument and original written row."""

    def __init__(self):
        self.parts = defaultdict(dict)
        self.sources = defaultdict(list)

    def consume(self, index, row):
        if row[sc.KIND] != sc.TRACK:
            return row
        program = int(row[sc.A])
        bar = int(row[sc.MEASURE])
        # Each root refers to one instrument, meter and exact normalized part.
        root = int(row[sc.LINK]) or index
        known = self.parts[program]
        earlier = self.sources[root]
        known[bar] = root
        earlier.append(bar)
        if len(earlier) == 1:
            return row
        if row[sc.B] - sc.NEW != bar - earlier[-2]:
            raise ValueError("Expected most-recent distance as the output label")
        if len(earlier) < 3 or earlier[-2] + 1 not in known:
            return row
        choices = [t for t in earlier[:-1] if bar - t <= sc.MAX_LAG and t + 1 in known]
        if len({known[t + 1] for t in choices}) < 2:
            return row

        def run(start):
            n = 1
            while start - n in known and known[start - n] == known.get(bar - n):
                n += 1
            return n

        # The candidates are chronological. max keeps the first in a tie.
        source = max(choices, key=run)
        if source == earlier[-2]:
            return row
        out = row.copy()
        out[sc.B] = sc.NEW + bar - source
        return out


def align(raw):
    history = ReferenceHistory()
    out = raw.copy()
    for i in np.flatnonzero(raw[:, sc.KIND] == sc.TRACK):
        out[i] = history.consume(int(i), raw[i])
    return out


@torch.inference_mode()
def score(root, name):
    folder = root / PLAYERS[name][1]
    model, c, meta = load(folder / "best.pt", TARGET)
    path = folder / "evaluation" / "validation-details.json"
    standard = json.loads(path.read_text())
    if any(standard[k] != v for k, v in meta.items()):
        raise ValueError("Different checkpoint or corpus")
    report = {**meta, "movements": {}}
    n = diff = 0
    for i, (piece, packed) in enumerate(songs(TARGET, c, "validation"), 1):
        key = piece["digest"]
        original = standard["movements"][key]
        changes = notes = 0
        total = 0.0
        for raw in c.windows(packed, model.context):
            modified = align(raw)
            if not np.array_equal(
                c.decode(raw, partial=True), c.decode(modified, partial=True)
            ):
                raise ValueError("Modified labels changed the written score")
            changes += int((modified[:, sc.B] != raw[:, sc.B]).sum())
            x = torch.as_tensor(modified, dtype=torch.long)[None, :-1]
            y = torch.as_tensor(raw, dtype=torch.long)[None, 1:]
            fields = list(model.losses(model.hidden(x), y))
            total += float(torch.stack(fields).double().sum() / math.log(2))
            notes += int(raw[:, sc.COUNT].sum())
        if notes != original["notes"] or not math.isfinite(total):
            raise ValueError("Inconsistent note count or loss")
        if not changes:
            if abs(total - original["bits"]) > max(1e-4, 2e-5 * notes):
                raise ValueError("Unmodified movement changed")
            total = original["bits"]
        n += notes
        diff += changes
        report["movements"][key] = {**original, "changes": changes, "bits": total}
        if i % 10 == 0:
            print(name, i, diff, flush=True)
    stats = paired_bits(standard, report)
    report.update(
        notes=n,
        changes=diff,
        changed_pieces=sum(bool(x["changes"]) for x in report["movements"].values()),
        paired=stats,
        baseline=sum(x["bits"] for x in standard["movements"].values()) / n,
        aligned=sum(x["bits"] for x in report["movements"].values()) / n,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--player", choices=("baseline", "qwen3"), default="qwen3")
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = score(args.root, args.player)
    dest = args.root / PLAYERS[args.player][1] / "evaluation" / "alignment.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "movements"})
