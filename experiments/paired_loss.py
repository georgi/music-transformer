"""Paired, note-weighted confidence intervals over whole validation or test songs."""

import argparse
from pathlib import Path

import numpy as np

from experiments.compare import read, write


def models(report):
    return {**report["models"], **report.get("combined", {})}


def paired_bits(base, arm, notes, samples=5000, seed=10863):
    """Keep clusters intact and preserve the ratio of sums inside each replicate."""
    rng = np.random.default_rng(seed)
    bits = arm - base
    change = float(bits.sum() / notes.sum())
    draws = []
    for offset in range(0, samples, 128):
        i = rng.integers(len(notes), size=(min(samples - offset, 128), len(notes)))
        draws.extend(bits[i].sum(axis=1) / notes[i].sum(axis=1))
    low, high = map(float, np.quantile(draws, (0.025, 0.975)))
    return {"change": change, "low": low, "high": high}


def compare(left, control, right, candidate, *, draws=5000, seed=10863, audit=None):
    """Resample songs together. Normalize each bootstrap draw by its own note count."""
    for k in ("split", "corpus", "precision", "sample"):
        if left.get(k) != right.get(k):
            raise ValueError(f"Different {k} across likelihood reports")
    if set(left["excluded_song_ids"]) != set(right["excluded_song_ids"]):
        raise ValueError("Different overlap exclusions")
    a, b = models(left)[control], models(right)[candidate]
    if any(v.get("view") == "headers_only" for v in (a, b)):
        raise ValueError("Compare only complete models, including a player")
    x, y = a["per_song"], b["per_song"]
    notes = np.asarray(x["notes"], dtype=np.int64)
    if (
        not len(notes)
        or (notes <= 0).any()
        or not np.array_equal(notes, y["notes"])
        or draws < 1
    ):
        raise ValueError("The pair needs the same positive note counts for every song")
    ids = list(range(len(notes)))
    ls = left.get("song_ids", ids)
    if (
        len(set(ls)) != len(notes)
        or len(ls) != len(notes)
        or ls != right.get("song_ids", ids)
    ):
        raise ValueError("Different song order or identities")
    excluded = set(left["excluded_song_ids"])
    if not excluded.issubset(set(ls)):
        raise ValueError("Missing excluded song")
    values = {"overall": (np.array(x["bits"]), np.array(y["bits"]))}
    if "roles" in x and "roles" in y:
        for i, k in enumerate(("player", "arranger")):
            values[k] = (np.array(x["roles"])[:, i], np.array(y["roles"])[:, i])
    for k in sorted(x.get("decisions", {}).keys() & y.get("decisions", {}).keys()):
        l, r = (np.array(s["decisions"][k]) for s in (x, y))
        if np.array_equal(l[:, 1], r[:, 1]) and l[:, 1].sum():
            values[k] = (l[:, 0], r[:, 0])
    result = {
        "control": control,
        "candidate": candidate,
        "draws": draws,
        "seed": seed,
        "unit": "bits_per_sounding_note",
    }
    groups = {"all": ids, "no_exact_overlap": [i for i in ids if ls[i] not in excluded]}
    if audit is not None:
        possible = {m["song"] for m in audit["matches"]}
        if (
            audit["version"] != 1
            or audit["corpus"] != left["corpus"]
            or audit["split"] != left["split"]
            or audit["songs"] != len(ids)
            or left.get("sample") is not None
            or sorted(possible) != audit["potential_songs"]
            or not possible.issubset(set(ls))
        ):
            raise ValueError("Need a matching full-split augmentation audit")
        # A rest can change the fingerprint. Exclude every flagged song,
        # regardless of which variants the candidate used or their key range.
        omit = possible | excluded
        result["screened_out"] = sorted(omit)
        groups["no_augmented_overlap"] = [i for i in ids if ls[i] not in omit]
    for label, ix in groups.items():
        if not ix:
            raise ValueError("Empty strict comparison")
        total = notes[ix].sum()
        stats = {"songs": len(ix), "notes": int(total), "metrics": {}}
        for key, (old, new) in values.items():
            if (
                old.shape != notes.shape
                or new.shape != notes.shape
                or not np.isfinite(old + new).all()
            ):
                raise ValueError("Incomplete likelihood report")
            delta = new - old
            aa, bb = old[ix].sum() / total, new[ix].sum() / total
            if (
                key == "overall"
                and label != "no_augmented_overlap"
                and not np.allclose(
                    [aa, bb], [a[label]["bpn"], b[label]["bpn"]], rtol=1e-6
                )
            ):
                raise ValueError("Per-song costs disagree with the reported total")
            stats["metrics"][key] = {
                "control": float(aa),
                "candidate": float(bb),
                **paired_bits(old[ix], new[ix], notes[ix], draws, seed),
                "better_songs": int((delta[ix] < 0).sum()),
            }
        result[label] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--audit", type=Path, help="Full augmentation_overlap report")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    left = read(args.results)
    right = read(args.other) if args.other else left
    result = compare(
        left,
        args.control,
        right,
        args.candidate,
        audit=read(args.audit) if args.audit else None,
    )
    result.update(
        split=left["split"],
        corpus=left["corpus"],
        precision=left["precision"],
        sample=left.get("sample"),
    )
    write(args.out, result)
    group = "no_augmented_overlap" if args.audit else "no_exact_overlap"
    print(group, result[group]["songs"], "songs")
    for metric, vals in result[group]["metrics"].items():
        print(
            metric,
            *[
                round(vals[k], 6)
                for k in ("control", "candidate", "change", "low", "high")
            ],
        )


if __name__ == "__main__":
    main()
