"""One evaluation pass for unprompted generation panels on a common seed set.

The report keeps per-song outcomes and panel digests. Difference intervals
resample matched seeds with replacement, using the statistic being displayed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments import arrangement, form, metrics, texture
from src.compound_codec import model_rows
from src.event_data import normalize

MEDIANS = {
    "bars",
    "notes_per_bar",
    "programs",
    "rare_programs",
    "instruments_in_bar",
    "program_turnover",
    "semitone_pairs",
    "triad_fit",
    "harmonic_repeat",
    "longest_rest",
    "last_attack_hold",
    "last_attack_space",
    "last_density_ratio",
    "last_velocity_ratio",
    "middle_attack_hold",
    "middle_attack_space",
    "middle_density_ratio",
    "middle_velocity_ratio",
}
SUMMARY = (
    "eos",
    "bars",
    "notes_per_bar",
    "programs",
    "rare_programs",
    "instruments_in_bar",
    "program_turnover",
    "semitone_pairs",
    "triad_fit",
    "harmonic_repeat",
    "pitched_loop",
    "section_cycles",
    "return_32",
    "sustained_32",
    "sustained_64",
    "eligible_64",
    "active_64",
    "no_pitch_16",
    "drum_only_16",
    "chroma_same",
    "chroma_swap",
    "chroma_gain",
    "onset_same",
    "onset_swap",
    "onset_gain",
    "tail_loop",
    "middle_loop",
    "last_attack_hold",
    "last_attack_space",
    "last_density_ratio",
    "last_velocity_ratio",
    "middle_attack_hold",
    "middle_attack_space",
    "middle_density_ratio",
    "middle_velocity_ratio",
)


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2))
    tmp.replace(path)


def merge(panels):
    first = panels[0]["songs"]
    out = {k: {} for k in first}
    for panel in panels:
        if panel["songs"].keys() != first.keys():
            raise ValueError("Panel seeds differ between measures")
        for key, row in panel["songs"].items():
            for field in out[key].keys() & row.keys():
                if out[key][field] != row[field]:
                    raise ValueError(f"Different definitions for {field}")
            out[key].update(row)
    return metrics.analyze_panel(out.items())


def score(folder, vocab, *, save=True):
    cfg = read(folder / "panel.json")
    seeds = cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    is_score = cfg.get("architecture") in ("score", "arranged")
    for seed in seeds:
        path = folder / f"sample-{seed}"
        desc = read(path.with_suffix(".json"))
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
            raw = d["rows"]
        if (
            seed != desc["seed"]
            or hashlib.sha256(raw.tobytes()).hexdigest() != desc["rows_sha256"]
        ):
            raise ValueError(f"Sample digest mismatch at {path}")
        digest.update(raw.tobytes())
        if is_score:
            with np.load(path.with_suffix(".score.npz"), allow_pickle=False) as d:
                digest.update(d["score"].tobytes())
    panels = {
        "measures": metrics.analyze_panel(metrics.generated(folder, vocab)),
        "form": form.evaluate(folder, vocab),
        "texture": texture.evaluate(folder, texture.Grid(vocab)),
    }
    if is_score:
        panels["arrangement"] = arrangement.evaluate(folder, vocab)
    if save:
        for name, panel in panels.items():
            write(folder / (name + ".json"), panel)
    merged = merge(list(panels.values()))
    return dict(merged, manifest=cfg, panel_sha256=digest.hexdigest())


def difference(base, arm, metric, *, resamples=5000, seed=57134):
    if base.keys() != arm.keys():
        raise ValueError("Choose panels with the same seeds")
    if metric not in MEDIANS:
        return metrics.bootstrap_delta(
            base, arm, metric, resamples=resamples, seed=seed
        )
    data = np.array(
        [
            (base[k][metric], arm[k][metric])
            for k in sorted(base)
            if arm[k][metric] is not None and base[k][metric] is not None
        ],
        dtype=float,
    )
    if len(data) == 0:
        return None
    samples = np.random.default_rng(seed).integers(
        len(data), size=(resamples, len(data))
    )
    medians = np.median(data[samples], axis=1)
    lo, hi = np.quantile(medians[:, 1] - medians[:, 0], [0.025, 0.975])
    return {
        "n": len(data),
        "median_change": float(np.median(data[:, 1]) - np.median(data[:, 0])),
        "low": float(lo),
        "high": float(hi),
    }


def summarize(stats):
    return {
        f: stats[f]["median" if f in MEDIANS else "mean"] if f in stats else None
        for f in SUMMARY
    }


def compare(panels):
    first = next(iter(panels))
    base = panels[first]["songs"]
    output = {}
    for arm, panel in panels.items():
        if base.keys() != panel["songs"].keys():
            raise ValueError("Choose panels with the same seeds")
        if arm != first:
            output[arm] = {m: difference(base, panel["songs"], m) for m in SUMMARY}
    return {
        "control": first,
        "paired": output,
        "arms": panels,
        "summary": {k: summarize(p["stats"]) for k, p in panels.items()},
    }


def reference(cache, root, vocab):
    names = ["reference.json", "validation-form.json", "validation-texture.json"]
    if (
        not all((root / n).is_file() for n in names)
        or "no_pitch_16" not in read(root / names[0])["stats"]
        or "section_cycles" not in read(root / names[0])["stats"]
        or "tail_loop" not in read(root / names[2])["stats"]
        or "chroma_gain" not in read(root / names[2])["stats"]
    ):
        with np.load(cache, allow_pickle=False) as d:
            songs = np.split(d["validation"], d["validation_lengths"].cumsum()[:-1])
            grid = texture.Grid(vocab)
            write(
                root / names[0], metrics.analyze_panel(metrics.reference(cache, vocab))
            )
            write(
                root / names[1],
                metrics.analyze_panel(
                    (j, form.describe(song, vocab)) for j, song in enumerate(songs)
                ),
            )
            write(
                root / names[2],
                metrics.analyze_panel(
                    (
                        j,
                        grid.summarize(
                            normalize(x[model_rows(x, vocab)], vocab, "ordered")
                        ),
                    )
                    for j, x in enumerate(songs)
                ),
            )
    return merge([read(root / n) for n in names])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", nargs="+", type=Path, help="First directory is the sampling control"
    )
    parser.add_argument("--names", nargs="+")
    parser.add_argument(
        "--cache", type=Path, default=Path("data/research/compound.npz")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = args.names or [p.parent.name + "/" + p.name for p in args.folders]
    if len(set(names)) != len(args.folders) or len(names) != len(args.folders):
        parser.error("Use a different name for each folder")
    with np.load(args.cache, allow_pickle=False) as data:
        vocab = json.loads(str(data["vocab"]))
        corpus = str(data["source_sha256"])
    ref = reference(args.cache, args.cache.parent, vocab)
    panels = {
        name: score(folder, vocab)
        for name, folder in zip(names, args.folders, strict=True)
    }
    result = compare(panels)
    result["reference"] = summarize(ref["stats"])
    result["corpus"] = corpus
    result["median_fields"] = sorted(MEDIANS)
    write(args.out, result)
    for name, values in [
        ("Validation", result["reference"]),
        *result["summary"].items(),
    ]:
        print(
            name,
            " ".join(
                str(k) + "=" + format(v, ".3f")
                for k, v in values.items()
                if v is not None
                and k
                in {
                    "programs",
                    "eos",
                    "notes_per_bar",
                    "pitched_loop",
                    "sustained_32",
                    "sustained_64",
                }
            ),
        )


if __name__ == "__main__":
    main()
