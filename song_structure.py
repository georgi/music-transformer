"""Measure short loops and returns after contrast in REMI music."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def bars(tokens):
    """Match notes by metrical position, instrument and pitch, ignoring dynamics and length."""
    result = []
    for token in tokens:
        kind, value = token.split("_", 1)
        if kind == "Bar":
            result.append(set())
            position = program = None
        elif kind == "Position":
            position = value
        elif kind == "Program":
            program = value
        elif (
            kind in ("Pitch", "PitchDrum")
            and position is not None
            and program is not None
        ):
            result[-1].add((position, program, value))
    return result


def similarity(seq):
    scores = np.zeros((len(seq), len(seq)))
    for i, a in enumerate(seq):
        if not a:
            continue
        for j in range(i + 1):
            b = seq[j]
            shared = len(a & b)
            scores[i, j] = scores[j, i] = shared / (len(a) + len(b) - shared)
    return scores


def section_cycles(s, short):
    """Mark both repeated blocks in three adjacent similar phrases.

    Compare A to B, B to C and A to C. A few fill notes or a contrasting
    last bar need not break a long cycle. Already counted short loops never
    receive a second vote.
    """
    n = len(s)
    counted = np.zeros(n, bool)
    counted[list(short)] = True
    repeated = np.zeros(n, bool)
    peak = 0
    period = None
    for lag in range(5, min(32, n // 3) + 1):

        def windows(offset, width=lag):
            c = np.r_[0.0, s.diagonal(offset).cumsum()]
            return (c[width:] - c[:-width]) / width

        one = windows(lag)
        floor = np.minimum(np.minimum(one[:-lag], one[lag:]), windows(2 * lag))
        starts = np.flatnonzero(floor >= 0.8 - 1e-12)
        if not len(starts):
            continue
        edge = np.zeros(n + 1, int)
        edge[starts + lag] += 1
        edge[starts + 3 * lag] -= 1
        matched = (edge.cumsum()[:-1] > 0) & ~counted
        repeated |= matched
        if matched.sum() > peak:
            peak = int(matched.sum())
            period = lag
    return float(repeated.mean()), period


def analyze(seq):
    if not seq:
        raise ValueError("No complete bars")
    s = similarity(seq)
    longest = 0
    period = None
    repeated = set()
    for lag in range(1, 5):
        run = 0
        for i in range(lag, len(seq)):
            run = run + 1 if s[i, i - lag] >= 0.8 else 0
            if run >= 2 * lag:  # at least three cycles including original
                repeated.update(range(i - run + 1, i + 1))
                if run + lag > longest:
                    longest, period = run + lag, lag
    # Compare four-bar phrases at least eight bars apart. Require a contrasting
    # intervening phrase so a static vamp cannot count as a thematic return.
    returns = []
    for end in range(8, len(seq) - 3):
        for start in range(end - 8, -1, -1):
            if s[start : start + 4, end : end + 4].trace() < 4 * 0.65:
                continue
            if any(
                s[start : start + 4, j : j + 4].trace() < 4 * 0.35
                for j in range(start + 4, end - 3, 4)
            ):
                returns.append([start + 1, end + 1])
                break
    cycles, cycle_lag = section_cycles(s, repeated)
    return {
        "bars": len(seq),
        "loop_share": len(repeated) / len(seq),
        "section_cycles": cycles,
        "cycle_lag": cycle_lag,
        "longest_loop": longest,
        "period": period,
        "returns": returns,
        "pitches": len({p for bar in seq for _, inst, p in bar if inst != "-1"}),
    }


def reference(cache, context=8192, budget=7168):
    import torch

    from src.pretraining import chunks

    with np.load(cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        rev = {i: k for k, i in vocab.items()}
        songs = torch.from_numpy(data["validation"].astype(np.int32)).split(
            data["validation_lengths"].tolist()
        )
    windows = chunks(songs, vocab, context)
    rows = []
    example = None
    for idx, start, _ in windows.spans:
        segment = songs[idx][start : start + budget]
        if len(segment) < budget or segment[0] != vocab["Bar_None"]:
            continue
        seq = bars(rev[i] for i in segment.tolist())[:-1]
        if seq:
            rows.append(analyze(seq))
            if (
                example is None
                and 32 <= len(seq) <= 40
                and rows[-1]["returns"]
                and not rows[-1]["longest_loop"]
            ):
                example = (f"Validation · song {idx + 1}, token {start + 1}", seq)
    lengths = [int((song == vocab["Bar_None"]).sum()) for song in songs]
    return {
        "songs": len(songs),
        "median_song_bars": median(lengths),
        "fit_fraction": sum(len(x) <= context - 2 for x in songs) / len(songs),
        "chunks": len(windows),
        "windows": rows,
        "example": example,
    }


def plot(path, panels):
    from html import escape
    from math import ceil

    height = 164 + ceil(len(panels) / 3) * 366
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}">',
        '<rect width="100%" height="100%" fill="#f7f6f1"/>',
        '<g font-family="Helvetica,Arial,sans-serif" fill="#133b42">',
        '<text x="32" y="46" font-size="30" font-weight="bold">Where does the music repeat?</text>',
        '<text x="32" y="80" font-size="17">Both axes follow the bars in order. Darker squares mean more shared notes at the same positions.</text>',
        '<text x="32" y="105" font-size="17">Solid blocks suggest loops. Parallel diagonals away from the center show returning material.</text>',
    ]
    for i, (name, seq) in enumerate(panels):
        x, y = 32 + 350 * (i % 3), 164 + 366 * (i // 3)
        row = analyze(seq)
        subtitle = f"{len(seq)} bars   /   Longest loop {row['longest_loop']} bars"
        svg.append(
            f'<g transform="translate({x} {y})"><text font-size="18" font-weight="bold">{escape(name)}</text><text y="23" font-size="15">{subtitle}</text><svg y="37" width="292" height="292" viewBox="0 0 {len(seq)} {len(seq)}" shape-rendering="crispEdges"><rect width="100%" height="100%" fill="#e1e9e5"/>'
        )
        for a, line in enumerate(similarity(seq)):
            for b, val in enumerate(line):
                if val:
                    svg.append(
                        f'<rect x="{b}" y="{a}" width="1" height="1" fill="#00505c" opacity="{val:.2f}"><title>Bars {a + 1} and {b + 1} · {val:.0%}</title></rect>'
                    )
        svg.append("</svg></g>")
    path.write_text("".join(svg) + "</g></svg>")


def main():
    from src.music_corpus import tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("data/lakh.npz"))
    parser.add_argument(
        "--out", type=Path, default=Path("data/lakh-eval/structure/report.json")
    )
    args = parser.parse_args()
    ref = reference(args.cache)
    windows = ref.pop("windows")
    example = ref.pop("example")
    panels = [example] if example else []
    print(ref, len(windows))
    tok = tokenizer()
    samples = {}
    for path in args.midi:
        seq = bars(tok(path).tokens)[:-1]  # final bar can be cut at token budget
        row = analyze(seq)
        panels.append((f"{path.parent.name} · {path.stem}", seq))
        matched = [r for r in windows if 0.8 * len(seq) <= r["bars"] <= 1.2 * len(seq)]
        if matched:
            row.update(
                reference_count=len(matched),
                reference_loop_median=median(r["loop_share"] for r in matched),
                reference_loop_p90=float(
                    np.percentile([r["loop_share"] for r in matched], 90)
                ),
                reference_return_rate=sum(bool(r["returns"]) for r in matched)
                / len(matched),
            )
        samples[str(path)] = row
        print(path, row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(args.out.with_suffix(".svg"), panels)
    args.out.write_text(
        json.dumps(
            {"validation": ref, "windows": windows, "samples": samples}, indent=2
        )
    )


if __name__ == "__main__":
    main()
