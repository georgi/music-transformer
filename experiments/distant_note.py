"""Does a distant, partially repeated phrase steer the next written pitch?

Match a solo source onset to another occurrence of the very same pitch,
instrument, meter and beat at a similar distance. Only the source follows
the current part's run of attacks. Select trials without checking the next
pitch, the following notes or the model's response.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from experiments.colab import sha
from experiments.compare import read, write
from experiments.countdown import variants
from experiments.ensemble import predict
from experiments.metrics import bootstrap_delta
from experiments.score_panel import checkpoint
from src import score_codec as sc

VERSION = 1


def candidates(rows, minimum=3, distance=32, radius=8):
    """Track past *sounded* prefixes, including previously expanded replays.

    A source or control altered once must not also change a later replay.
    Query only the first pitch of an onset. A source must be monophonic at
    the given beat so either one-semitone edit is legal.
    """
    history, past = defaultdict(list), defaultdict(list)
    roots, latest, replayed = {}, {}, set()
    a = rows.tolist()
    for i, row in enumerate(a):
        if row[sc.KIND] == sc.BAR:
            meter = row[sc.A]
        if row[sc.KIND] != sc.TRACK or row[sc.A] == sc.DRUM:
            continue
        bar, program = row[sc.MEASURE], row[sc.A]
        if row[sc.B] != sc.NEW:
            root = row[sc.LINK]
            replayed.add(root)
            for signature in roots[root]:
                latest[signature] = bar
            continue
        roots[i] = []
        attacks = []
        for q in range(i + 1, len(a)):
            note = a[q]
            if note[sc.KIND] != sc.NOTE:
                break
            position, pitch = note[sc.A], note[sc.B]
            mate = (meter, program, position)
            prefix = tuple(attacks)
            attacks.append((position, pitch))
            if prefix and prefix[-1][0] == position:
                continue
            signature = (*mate, prefix)
            if (
                len(prefix) >= minimum
                and bar - latest.get(signature, -distance) >= distance
            ):
                for source in reversed(history[signature]):
                    r = a[source]
                    age = bar - r[sc.MEASURE]
                    if age < distance or r[sc.LINK] in replayed:
                        continue
                    alternatives = []
                    for j, other in reversed(past[*mate, r[sc.B]]):
                        age2 = bar - a[j][sc.MEASURE]
                        if age2 > age + radius:
                            break
                        if (
                            age2 >= distance
                            and abs(age - age2) <= radius
                            and len(other) == len(prefix)
                            and other != prefix
                            and a[j][sc.LINK] not in replayed
                        ):
                            alternatives.append((abs(age - age2), j, len(other)))
                    if alternatives:
                        _, control, size = min(alternatives)
                        yield {
                            "query": q,
                            "source": source,
                            "control": control,
                            "bar": bar,
                            "source_lag": age,
                            "control_lag": bar - a[control][sc.MEASURE],
                            "onset": position,
                            "instrument": program,
                            "source_pitch": r[sc.B],
                            "prefix": len(prefix),
                            "control_prefix": size,
                        }
                        break
            roots[i].append(signature)
            latest[signature] = bar
            if 1 < pitch < sc.PITCHES and not (
                q + 1 < len(a)
                and a[q + 1][sc.KIND] == sc.NOTE
                and a[q + 1][sc.A] == position
            ):
                history[signature].append(q)
                past[*mate, pitch].append((q, prefix))


def examples(cache, codec, overlap, context, count):
    """Balance which note is older and which way we move it in both halves."""
    if count < 8 or count % 8:
        raise ValueError("Use a positive multiple of eight songs")
    with np.load(cache, allow_pickle=False) as d:
        if codec.vocab != json.loads(str(d["vocab"])):
            raise ValueError("Vocabulary mismatch")
        songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
    excluded = {
        int(k) for k, v in read(overlap)["8"]["records"].items() if v["matches"]
    }
    found = 0
    for j in np.random.default_rng(41119).permutation(len(songs)):
        if j in excluded:
            continue
        rows = next(codec.windows(songs[j], context))
        older = bool(found % 2)
        options = [
            t for t in candidates(rows) if (t["source_lag"] > t["control_lag"]) == older
        ]
        if not options:
            continue
        choice = np.random.default_rng(9588 + j).integers(len(options))
        delta = 1 if found % 4 >= 2 else -1
        yield str(j), rows, options[choice], delta
        found += 1
        if found == count:
            return
    raise ValueError(f"Only {found} eligible songs")


def restore_token(model, cache, final, source):
    """Replace only the selected source's keys and values at the last query.

    All the more recent positions retain their *edited* states. In particular
    the last input embedding still includes the edited bar summaries. With no
    swap this must reproduce the real edited prediction.
    """
    past = DynamicCache()
    for i, layer in enumerate(cache.layers):

        def copy(v):
            x = v[1:, :, :-1]
            if source is not None:
                if not 0 <= source < x.shape[2]:
                    raise ValueError("Choose a cached source before the final query")
                x = x.clone()
                x[:, :, source] = v[:1, :, source]
            return x

        past.update(copy(layer.keys), copy(layer.values), i)
    return model.backbone(
        inputs_embeds=final[1:, None], past_key_values=past, use_cache=True
    ).last_hidden_state[:, -1]


@torch.inference_mode()
def measure(model, raw, trial, delta):
    if model.training or delta not in (-1, 1):
        raise ValueError("Use an evaluation checkpoint and a one-semitone shift")
    t = trial["query"]
    source, control = trial["source"], trial["control"]
    x = torch.tensor(raw[:t], dtype=torch.long, device=model.a_start.device)
    y = torch.tensor(raw[t], dtype=torch.long, device=x.device)
    pair = x[[source, control]][:, [sc.KIND, sc.PROGRAM, sc.A, sc.B]]
    if not torch.equal(pair[0], pair[1]) or int(pair[0, 3]) != trial["source_pitch"]:
        raise ValueError("Mismatched control pitch, program or onset")
    rows = x.repeat(2, 1, 1)
    rows[1, source, sc.B] += delta
    attention, restored = {}, []

    def record(layer, weights):
        for j, p in enumerate(weights[0, :, [source, control]].tolist()):
            attention[f"{layer + 1}.{j + 1}"] = p

    def inspect(cache, final):
        restored.append(restore_token(model, cache, final, None))
        restored.append(restore_token(model, cache, final, source))

    h, keys, error = variants(model, rows, record=record, final_cache=inspect)
    torch.testing.assert_close(h[1:2], restored[0], atol=2e-4, rtol=2e-4)
    error = max(error, float((h[1:2] - restored[0]).abs().max()))
    other = x[None].clone()
    other[0, control, sc.B] += delta
    alt = model.hidden(other)[:, -1]
    names = ["clean", "edited", *keys[2:], "token", "control"]
    probs = predict(model, torch.cat([h, restored[1], alt]), y)
    index = trial["source_pitch"] - 1
    measures = {
        "original": probs[:, index],
        "changed": probs[:, index + delta],
        "observed": probs[:, int(y[sc.B]) - 1],
        "tv": (probs - probs[:1]).abs().sum(1) / 2,
    }
    return {
        **trial,
        "delta": delta,
        "target": int(y[sc.B]),
        "rows_sha256": hashlib.sha256(raw[: t + 1].tobytes()).hexdigest(),
        "max_error": error,
        "attention": attention,
        "scores": {
            k: dict(zip(names, v.tolist(), strict=True)) for k, v in measures.items()
        },
    }


def series(trials, ids, key):
    return {i: {m: s[key] for m, s in trials[i]["scores"].items()} for i in ids}


def summarize(trials):
    ids = list(trials)
    if len(ids) < 2:
        raise ValueError("Need discovery and evaluation groups")
    discovery, held = ids[: len(ids) // 2], ids[len(ids) // 2 :]
    heads = trials[ids[0]]["attention"]
    recoveries = {
        h: float(
            np.mean(
                [
                    trials[i]["scores"]["original"][h]
                    - trials[i]["scores"]["original"]["edited"]
                    for i in discovery
                ]
            )
        )
        for h in heads
    }
    selected = max(recoveries, key=recoveries.get)
    base = series(trials, held, "edited")
    results = {}
    for mode in ("clean", "control", "edited", selected, "token"):
        vals = series(trials, held, mode)
        results[mode] = {
            m: {
                "mean": float(np.mean([v[m] for v in vals.values()])),
                "vs_edit": bootstrap_delta(base, vals, m),
            }
            for m in next(iter(vals.values()))
        }
    return {
        "discovery": len(discovery),
        "held": len(held),
        "recovered_on_discovery": recoveries,
        "selected": selected,
        "attention": np.mean(
            [trials[i]["attention"][selected] for i in held], axis=0
        ).tolist(),
        "matched": sum(trials[i]["source_pitch"] == trials[i]["target"] for i in held),
        "lags": {
            s: float(np.mean([trials[i][s + "_lag"] for i in held]))
            for s in ("source", "control")
        },
        "max_error": max(t["max_error"] for t in trials.values()),
        "predictions": results,
    }


def compare(original, treatment):
    a, b = original["songs"], treatment["songs"]
    if original["version"] != treatment["version"] or list(a) != list(b):
        raise ValueError("Different passages or discovery sets")
    fields = ("rows_sha256", "delta", "source", "control", "query")
    if any(a[i][k] != b[i][k] for i in a for k in fields):
        raise ValueError("Unmatched note interventions")
    held = list(a)[len(a) // 2 :]

    def effects(trials):
        return {
            i: {
                "original": trials[i]["scores"]["original"]["control"]
                - trials[i]["scores"]["original"]["edited"],
                "changed": trials[i]["scores"]["changed"]["edited"]
                - trials[i]["scores"]["changed"]["control"],
            }
            for i in held
        }

    left, right = effects(a), effects(b)
    return {key: bootstrap_delta(left, right, key) for key in ("original", "changed")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/research")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--cache", type=Path, default=root / "compound.npz")
    parser.add_argument(
        "--overlap", type=Path, default=root / "validation-overlap.json"
    )
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    digest = sha(args.weights)
    model, codec, run, step = checkpoint(args.weights)
    if (
        model.rotary != "token"
        or model.onsets
        or model.profile
        or model.outline
        or model.vertical
        or model.pointer
        or not run["references"]
        or sha(args.weights) != digest
    ):
        parser.error("Use a stable plain Score checkpoint with references")
    model.to(args.device)
    trials = {}
    for key, raw, t, delta in examples(
        args.cache, codec, args.overlap, model.context, args.count
    ):
        trials[key] = measure(model, raw, t, delta)
        if len(trials) % 8 == 0:
            print(len(trials), key, flush=True)
    stats = summarize(trials)
    report = {
        "version": VERSION,
        "step": step,
        "weights": digest,
        "device": args.device,
        "summary": stats,
        "songs": trials,
    }
    if args.against:
        old = read(args.against)
        report["baseline_sha256"] = old["weights"]
        report["paired"] = compare(old, report)
    write(args.out, report)
    print(stats["selected"], stats["attention"], stats["max_error"])
    for mode, data in stats["predictions"].items():
        print(mode, data["original"], data["changed"])


if __name__ == "__main__":
    main()
