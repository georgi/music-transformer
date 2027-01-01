"""Count exact repeats with multiple legal musical continuations.

A reference names its most recent occurrence. Earlier copies can be followed by
different music. Only compare within the actual context and 128-bar lag limit.
Use the validation score solely for the answer at the following bar.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.classical_build import codec
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import load, songs
from experiments.classical_handoff import probabilities
from experiments.classical_motif_probe import interval
from experiments.classical_trial import PLAYERS, ROOT
from experiments.openscore import sha
from src import score_codec as sc
from src.score_sampling import ScoreState


def signatures(raw):
    """Root row identity tracks equal meter and exact notes even during replays."""
    starts = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)
    rows = [[] for _ in starts]
    for i in np.flatnonzero(raw[:, sc.KIND] == sc.TRACK):
        t = int(raw[i, sc.MEASURE]) - 1
        root = int(raw[i, sc.LINK]) or int(i)
        rows[t].append((int(raw[i, sc.A]), root, int(i)))
    return starts, rows


def count(raw, stats):
    starts, rows = signatures(raw)
    for view in ("full_bar", "first_part"):
        ids = [
            tuple((a, root) for a, root, _ in (r if view == "full_bar" else r[:1]))
            for r in rows
        ]
        following = list(zip(raw[starts, sc.A].tolist(), ids, strict=True))
        seen = defaultdict(list)
        s = stats[view]
        for i, k in enumerate(ids[:-1]):
            if not k:
                continue
            earlier = [t for t in seen[k] if t >= i - sc.MAX_LAG]
            seen[k].append(i)
            s["nonempty"] += 1
            if not earlier:
                continue
            s["repeat"] += 1
            if len(earlier) < 2:
                continue
            s["several"] += 1
            # To match the quartet, require all tracks under consideration to
            # encode the same distance. A bar can have more recent partial copies.
            lag = i - earlier[-1]
            if any(raw[j, sc.B] - sc.NEW != lag for _, _, j in rows[i][: len(k)]):
                continue
            s["aligned"] += 1
            outcomes = {following[t + 1] for t in earlier}
            if len(outcomes) < 2:
                continue
            s["fork"] += 1
            outcome = following[i + 1]
            label = (
                "recent"
                if outcome == following[earlier[-1] + 1]
                else ("older_only" if outcome in outcomes else "neither")
            )
            s[label] += 1
            if lag >= 8:
                s["distant"] += 1
                s["distant_" + label] += 1


def scan(c, split):
    stats = defaultdict(Counter)
    n = 0
    pieces = Counter()
    for r, packed in songs(TARGET, c, split):
        before = {k: v["fork"] for k, v in stats.items()}
        for raw in c.windows(packed, 8192):
            count(raw, stats)
        for k, v in stats.items():
            if v["fork"] > before.get(k, 0):
                pieces[k] += 1
        n += 1
    return {"movements": n, "movements_with_forks": pieces, **stats}


def example(raw):
    """First first-part fork with comparable successors and unambiguous labels.

    Eligibility uses the next meter and first instrument, never its notes, lag or
    identity of the correct branch. The oldest distinct alternative wins ties.
    """
    starts, tracks = signatures(raw)
    meters = raw[starts, sc.A]
    seen = defaultdict(list)
    for i, current in enumerate(tracks[:-1]):
        if not current:
            continue
        _, root, position = current[0]
        earlier = [t for t in seen[root] if t >= i - sc.MAX_LAG]
        seen[root].append(i)
        if len(earlier) < 2 or not tracks[i + 1]:
            continue
        near = earlier[-1]
        if i - near != raw[position, sc.B] - sc.NEW:
            continue
        instrument, _, target = tracks[i + 1][0]

        def successor(t, instrument=instrument, meter=meters[i + 1]):
            part = tracks[t + 1]
            if part and part[0][0] == instrument and meters[t + 1] == meter:
                return part[0][1]
            return None

        recent = successor(near)
        if recent is None:
            continue
        for far in earlier[:-1]:
            other = successor(far)
            if other is None or other == recent:
                continue
            return position, target, i - far, recent, other
    return None


def cases(c):
    for row, packed in songs(TARGET, c, "validation"):
        for index, raw in enumerate(c.windows(packed, 8192)):
            chosen = example(raw)
            if chosen is None:
                continue
            pos, target, lag, recent, other = chosen
            inputs = raw[:target]
            alternative = inputs.copy()
            alternative[pos, sc.B] = int(lag) + sc.NEW
            if not np.array_equal(
                c.decode(inputs, partial=True), c.decode(alternative, partial=True)
            ):
                raise ValueError("Lag intervention changed the music")
            state = ScoreState(c, continuation=inputs[0, sc.KIND] == sc.CONT)
            for event in inputs[1:].tolist():
                if state.push(*event[:5]) != event:
                    raise ValueError("Different sampler history")
            pg = int(raw[target, sc.A])
            choices = np.array(state.options_b(sc.TRACK, pg)) - sc.NEW
            by_root = {
                state.history[state.bar - l, pg, state.meter]: int(l)
                for l in choices
                if l
            }
            actual = int(raw[target, sc.B]) - sc.NEW
            if actual not in choices:
                raise ValueError("Invalid answer")
            info = {
                "group": row["group"],
                "window": index,
                "bar": state.bar,
                "recent_lag": int(inputs[pos, sc.B]) - sc.NEW,
                "alternative_lag": lag,
                "answer": actual,
                "recent": by_root[recent],
                "earlier": by_root[other],
            }
            yield (
                row["digest"],
                info,
                np.stack([inputs, alternative]),
                raw[target],
                choices,
            )
            break


@torch.inference_mode()
def probe(root):
    """One intervention per eligible movement. The cited roots are identical."""
    data = list(cases(codec()))
    if not data:
        raise ValueError("No compatible validation decisions")
    groups = [info["group"] for _, info, *_ in data]
    result = {"passages": len(groups), "works": len(set(groups)), "players": {}}
    for name in ("baseline", "qwen3"):
        model, _, meta = load(root / PLAYERS[name][1] / "best.pt", TARGET)
        pieces = {}
        for key, info, x, y, options in data:
            states = model.hidden(torch.as_tensor(x, dtype=torch.long))[:, -1:]
            target = torch.as_tensor(y, dtype=torch.long)[None, None].expand(2, -1, -1)
            dist = probabilities(model, states, target, options)
            pieces[key] = dict(info)
            for k in ("recent", "earlier", "answer"):
                pieces[key][k + "_prob"] = [d[str(info[k])] for d in dist]
        means = {}
        for k in ("recent", "earlier", "answer"):
            a, b = np.array([v[k + "_prob"] for v in pieces.values()]).T
            means[k] = {
                "original": float(a.mean()),
                "changed": float(b.mean()),
                "delta": interval(b - a, groups),
            }
        result["players"][name] = {**meta, "pieces": pieces, "means": means}
        print(name, len(pieces), means, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        torch.set_num_threads(2)
        result = probe(args.root)
        (args.root / "qwen3-alias-probe.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        raise SystemExit
    c = codec()
    result = {"corpus": sha(TARGET / "classical.npz")}
    for split in ["validation", "train"]:
        result[split] = scan(c, split)
        print(split, json.dumps(result[split]), flush=True)
    (args.root / "qwen3-aliases.json").write_text(json.dumps(result, indent=2) + "\n")
