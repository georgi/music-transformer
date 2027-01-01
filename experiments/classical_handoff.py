"""Audit the paired classical continuations and intervene at the quartet handoff.

All continuations must be finished first. Only the diagnostic sees the composer's
answer. The player gets the first instrument identity at a decision, just as in
the validation reference probe. No note played later can enter that decision.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.classical_ab import OPENINGS, PLAY, prefix_digest, read
from experiments.classical_build import codec
from experiments.classical_continue import GIVEN, LENGTH
from experiments.classical_dataset import TARGET
from experiments.classical_evaluate import load, songs
from experiments.classical_trial import PLAYERS, ROOT
from experiments.openscore import sha
from src import score_codec as sc
from src.score_sampling import ScoreState


def bars(packed, c):
    indices = np.flatnonzero(packed[:, 0] == c.bar)
    if len(indices) < LENGTH:
        raise ValueError("Incomplete continuation")
    return [
        chunk.astype("<i4").tobytes()
        for chunk in np.split(packed, indices)[1 : LENGTH + 1]
    ]


def repeats(sequence):
    return {
        str(i + 1): [j + 1 for j in range(GIVEN) if sequence[j] == sequence[i]]
        for i in range(GIVEN, LENGTH)
        if sequence[i] in sequence[:GIVEN]
    }


def agreement(a, b):
    if a[:GIVEN] != b[:GIVEN]:
        raise ValueError("Different opening")
    return [j + 1 for j in range(GIVEN, LENGTH) if a[j] == b[j]]


def handoff(raw, c):
    at = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[GIVEN]
    pair = raw[at + 1 : at + 3]
    if (
        len(pair) != 2
        or not (pair[:, sc.KIND] == sc.TRACK).all()
        or pair[0, sc.B] <= sc.NEW
    ):
        raise ValueError(
            "The quartet needs two consecutive tracks and a referenced first part"
        )
    state = ScoreState(c)
    for row in raw[1 : at + 1].tolist():
        state.push(*row[:5])
    if not np.array_equal(state.rows, raw[: at + 1]):
        raise ValueError("Mismatched prefix when replaying the sampler")
    possible = []
    for row in pair.tolist():
        allowed = state.options_b(sc.TRACK, row[sc.A])
        if row[sc.B] not in allowed or state.push(*row[:5]) != row:
            raise ValueError("Illegal continuation")
        possible.append(np.asarray(allowed) - sc.NEW)
    return raw[: at + 3], possible


def probabilities(model, state, target, allowed):
    # The next event kind and program are fixed. Score only the source choice.
    fields = model.logits(state, target)
    for _ in range(sc.B + 1):
        scores = next(fields)
    p = (scores[..., allowed].double() / 0.95).softmax(-1)
    return [
        {str(int(k)): float(v) for k, v in zip(allowed, row, strict=True)}
        for row in p[:, 0]
    ]


def relabel(raw, c, *, bar, source):
    """Name an older identical occurrence. Keep all links and sounding notes."""
    if not 0 < source < bar <= source + sc.MAX_LAG:
        raise ValueError("Invalid source bar")
    tracks = raw[:, sc.KIND] == sc.TRACK
    change = np.flatnonzero(tracks & (raw[:, sc.MEASURE] == bar))
    out = raw.copy()
    if not len(change):
        raise ValueError("No track to change")
    for i in change:
        previous = np.flatnonzero(
            tracks & (raw[:, sc.MEASURE] == source) & (raw[:, sc.A] == raw[i, sc.A])
        )
        if (
            len(previous) != 1
            or (raw[previous[0], sc.LINK] or previous[0]) != raw[i, sc.LINK]
        ):
            raise ValueError("The alternative must link to the same written part")
        out[i, sc.B] = sc.NEW + bar - source
    if not np.array_equal(c.decode(out, partial=True), c.decode(raw, partial=True)):
        raise ValueError("The alternative changed the decoded score")
    return out, change


@torch.inference_mode()
def alias_probe(model, raw, c):
    """Change bar 16's label, then separate its token path and summary path."""
    a, choices = handoff(raw, c)
    at = a[-3, sc.MEASURE] - 1
    # Choose the original source by following the *past* link only.
    i = np.flatnonzero((raw[:, sc.MEASURE] == at) & (raw[:, sc.KIND] == sc.TRACK))[0]
    source = int(raw[raw[i, sc.LINK], sc.MEASURE])
    other, indices = relabel(raw, c, bar=int(at), source=source)
    if np.array_equal(raw, other):
        raise ValueError("The handoff needs two distinct source labels")
    labels = raw[indices, sc.B] - sc.NEW
    one = raw.copy()
    one[indices[0]] = other[indices[0]]
    inputs = torch.as_tensor(
        np.stack([raw, one, other])[:, : len(a) - 2], dtype=torch.long
    )
    full = model.contextualize(inputs)
    # The completed-bar summary enters at the bar-17 meter. Hold that state
    # fixed in one swap, and all earlier track tokens fixed in the other.
    tokens = full[2].clone()
    tokens[-1] = full[0, -1]
    summary = full[0].clone()
    summary[-1] = full[2, -1]
    mixed = torch.cat((full, tokens[None], summary[None]))
    rows = inputs[[0, 1, 2, 2, 0]]
    states = model.decode_embeddings(mixed, rows).last_hidden_state
    target = torch.as_tensor(a[None, -2:-1], dtype=torch.long).expand(
        len(mixed), -1, -1
    )
    prob = probabilities(model, states[:, -1:], target, choices[0])
    return {
        "bar": int(at),
        "original_lags": labels.tolist(),
        "new_lag": int(at) - source,
        "probabilities": dict(
            zip(
                ("original", "first_only", "all", "tokens_only", "summary_only"),
                prob,
                strict=True,
            )
        ),
    }


@torch.inference_mode()
def intervene(model, sampled, actual, c):
    """Separate the lag embedding and the retrieved part vector at ONE token."""
    a, choices = handoff(sampled, c)
    b, other = handoff(actual, c)
    if (
        not np.array_equal(a[:-2], b[:-2])
        or not np.array_equal(a[-2:, sc.A], b[-2:, sc.A])
        or a[-2, sc.B] == b[-2, sc.B]
        or any(not np.array_equal(x, y) for x, y in zip(choices, other, strict=True))
    ):
        raise ValueError(
            "Need matched histories, instruments and actions with different first sources"
        )
    # Row -2 is the *only* changed input. We never include the second track
    # as input when computing its distribution.
    x = torch.as_tensor(np.stack([a, b]), dtype=torch.long)
    inputs = x[:, :-1]
    direct = model.embed(inputs)
    retrieved = model.parts(direct, inputs) - direct
    torch.testing.assert_close(direct[0, :-1], direct[1, :-1])
    torch.testing.assert_close(retrieved[0, :-1], retrieved[1, :-1])
    idx = [0, 1, 0, 1]
    mixed = direct[idx] + retrieved[[0, 0, 1, 1]]
    rows = inputs[idx]
    mixed = model.form(mixed, rows[..., sc.KIND])
    torch.testing.assert_close(mixed[[0, 3]], model.contextualize(inputs))
    states = model.decode_embeddings(mixed, rows).last_hidden_state
    first = probabilities(model, states[:, -2:-1], x[idx, -2:-1], choices[0])
    for case in first[1:]:
        np.testing.assert_allclose(
            list(first[0].values()), list(case.values()), atol=1e-6
        )
    second = probabilities(model, states[:, -1:], x[idx, -1:], choices[1])
    return {
        "lags": {
            key: (row[-2:, sc.B] - sc.NEW).tolist()
            for key, row in [("generated", a), ("score", b)]
        },
        "first": first[0],
        "alias": alias_probe(model, sampled, c),
        "second": dict(
            zip(("generated", "lag_only", "part_only", "score"), second, strict=True)
        ),
    }


def audit(root):
    c = codec()
    folder = root / "continuations"
    records = {k: read(folder / k / "samples.json") for k in PLAY}
    pieces = {
        k: {item["source"]: item for item in v["pieces"]} for k, v in records.items()
    }
    wanted = {x["digest"] for x in pieces[PLAY[0]].values()}
    original = {
        rec["digest"]: m
        for rec, m in songs(TARGET, c, "validation")
        if rec["digest"] in wanted
    }
    result = {}
    for key in PLAY:
        if (
            records[key]["corpus"] != sha(TARGET / "classical.npz")
            or records[key]["weights"] != sha(root / PLAYERS[key][1] / "best.pt")
            or records[key]["temperature"] != 0.95
        ):
            raise ValueError("Wrong listening checkpoint or corpus")
    for title in OPENINGS:
        item = pieces[PLAY[0]][title]
        human = original[item["digest"]]
        actual = bars(human, c)
        stats = {"digest": item["digest"], "composer_repeats": repeats(actual)}
        decoded = {}
        for k in PLAY:
            record = pieces[k][title]
            with np.load(folder / k / (title + ".npz"), allow_pickle=False) as data:
                raw = data["score"]
            if (
                record["digest"] != item["digest"]
                or record["prefix_sha256"] != prefix_digest(raw)
                or record["prefix_sha256"] != item["prefix_sha256"]
            ):
                raise ValueError("Wrong opening or prefix hash")
            decoded[k] = bars(c.decode(raw, partial=True), c)
            stats[k] = {
                "copies_of_opening": repeats(decoded[k]),
                "exact_score_bars": agreement(actual, decoded[k]),
            }
            if title == "StringQuartets":
                end = (
                    np.flatnonzero(human[:, 0] == c.bar)[LENGTH]
                    if len(np.flatnonzero(human[:, 0] == c.bar)) > LENGTH
                    else len(human)
                )
                (score,) = c.windows(human[:end])
                model, _, meta = load(root / PLAYERS[k][1] / "best.pt", TARGET)
                stats[k]["weights"] = meta["weights"]
                stats[k]["intervention"] = intervene(model, raw, score, c)
        stats["shared_bars"] = agreement(*decoded.values())
        result[title] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args.root)
    (args.root / "continuations" / "handoff.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for title, stats in result.items():
        print(title, stats["shared_bars"])
