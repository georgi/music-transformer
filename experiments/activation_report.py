"""Compile a self-contained, interactive report from measured model activations."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def group(paths):
    data = [read(p) for p in paths]
    layers = len(data[0]["activations"])
    activations = np.mean(
        [[a["cosine_adjacent"] for a in record["activations"]] for record in data], 0
    )

    def attention(key):
        return (
            np.mean([[a[key] for a in record["attention"]] for record in data], 0)
            .round(6)
            .tolist()
        )

    policies = [
        r["policy"]["1.0"].get("copy_32plus", r["policy"]["1.0"]["all"]) for r in data
    ]
    return {
        "layers": layers,
        "songs": len(data),
        "queries": sum(len(r["queries"]) for r in data),
        "cos": activations.round(6).tolist(),
        "matches": attention("same_prior_row"),
        "earlier": attention("prior_bars"),
        "recent": attention("recent16"),
        "p": round(float(np.mean([row["same_row"] for row in policies])), 6),
        "count": sum(row["n"] for row in policies),
    }


def trajectory(root):
    """Track one head across a run. Choose it on the discovery songs only."""
    probes = [read(p) for p in sorted(root.glob("probe-*.json"))]
    paths = sorted(root.glob("pitch-trace*.json"))
    if not probes or not paths:
        return None
    traces = {}
    for path in paths:
        trace = read(path)
        traces[trace["sha256"]] = trace
    last = next(
        (traces[p["sha256"]] for p in reversed(probes) if p["sha256"] in traces), None
    )
    if last is None:
        return None
    selected = last["summary"]["selected"]
    heldout = list(last["entries"])[last["summary"]["n"][0] :]
    series = []
    selection_step = None
    for p in probes:
        row = {
            "step": p["step"],
            "loss": p["full_validation"],
            "forced": p["summary"]["normal-0.95"]["forced"][-1],
            "new": p["late"]["0.95,1.0"]["expected"],
        }
        t = traces.get(p["sha256"])
        if t:
            if t is last:
                selection_step = p["step"]
            if list(t["entries"]) != list(last["entries"]) or any(
                t["entries"][k]["trial"] != last["entries"][k]["trial"] for k in heldout
            ):
                raise ValueError(
                    "Cannot compare different pitch probes across training"
                )
            rows = [t["entries"][k] for k in heldout]

            def mean(key, rows=rows):
                return float(np.mean([d["outputs"][key][0] for d in rows]))

            row.update(
                clean=mean("clean"),
                edited=mean("edited"),
                recovered=mean(selected + ":note_value"),
                attends=float(np.mean([d["attention"][selected][1] for d in rows])),
            )
        series.append(row)
    return {
        "selected": selected,
        "step": selection_step,
        "series": series,
        "n": len(heldout),
    }


def countdown_data(root):
    """Keep the discovery grid distinct from the held-back effect of one patch."""
    records = {}
    for path in sorted(root.glob("*/countdown*.json")):
        run = path.parent.name
        data = read(path)
        summary = data["summary"]
        keys = list(data["songs"])
        if summary["songs"] != len(keys) or len(keys) % 2:
            raise ValueError(f"Incomplete countdown panel in {path}")
        if len(keys) < 64:
            continue
        selected = summary["selected"]
        prefix = keys[: len(keys) // 2]
        held = keys[len(keys) // 2 :]
        tests = {}
        for loc in ("final", "interior"):
            result = summary["held_back"][loc]
            tests[loc] = {"estimate": result, "songs": []}
            for key in held:
                row = data["songs"][key][loc]
                tests[loc]["songs"].append(
                    {
                        "song": key,
                        "bar": row["bar"],
                        "duration": row["observed"],
                        "values": [round(row["hold"][k], 5) for k in result],
                    }
                )
            for idx, item in enumerate(result.values()):
                values = [s["values"][idx] for s in tests[loc]["songs"]]
                if abs(item["mean"] - np.mean(values)) > 1e-5:
                    raise ValueError(f"Incorrect held-back estimate in {path}")
        grid = summary["discovery"]
        if selected != max(grid, key=grid.get):
            raise ValueError(f"Selection differs from the discovery maximum in {path}")
        for k, expected in grid.items():
            rows = [data["songs"][s]["final"]["hold"] for s in prefix]
            actual = np.mean([r[k] - r["far"] for r in rows])
            if abs(expected - actual) > 1e-6:
                raise ValueError(f"Incorrect discovery contrast in {path}")
        key = (run, data["step"])
        records[key] = {
            "arm": run,
            "step": data["step"],
            "digest": data["weights"][:12],
            "n": len(held),
            "selected": selected,
            "grid": {k: round(v, 7) for k, v in grid.items()},
            "tests": tests,
        }
    return [records[k] for k in sorted(records)]


def ensemble_data(root):
    """Keep the held-back attention and probability changes paired by song."""
    records = {}
    for path in sorted(root.glob("*/ensemble*.json")):
        run = path.parent.name
        data = read(path)
        summary = data["summary"]
        keys = list(data["songs"])
        if summary["songs"] != len(keys) or len(keys) % 2:
            raise ValueError(f"Incomplete ensemble panel in {path}")
        if len(keys) < 128:
            continue
        half = len(keys) // 2
        discovery = [data["songs"][k] for k in keys[:half]]
        held = [data["songs"][k] for k in keys[half:]]
        grid = summary["discovery"]
        selected = summary["selected"]
        if selected != max(grid, key=grid.get):
            raise ValueError(f"Inconsistent head selection for {path}")
        for k, expected in grid.items():
            effects = [r["variation"]["edited"] - r["variation"][k] for r in discovery]
            if not np.isclose(np.mean(effects), expected):
                raise ValueError(f"Incorrect head contrast in {path}")
        for k, estimates in summary["held_back"].items():
            for name, estimate in estimates.items():
                if not np.isclose(
                    estimate["mean"], np.mean([r[name][k] for r in held])
                ):
                    raise ValueError(f"Incorrect held-back estimate in {path}")
        records[(run, data["step"])] = {
            "arm": run,
            "step": data["step"],
            "digest": data["weights"][:12],
            "n": half,
            "grid": grid,
            "selected": selected,
            "stats": summary["held_back"],
            "error": summary["max_error"],
            "attention": summary["attention"],
            "songs": [
                {
                    "song": k,
                    "bar": r["bar"],
                    "lag": r["separation"],
                    "delta": r["delta"],
                    "programs": [r["source_program"] - 2, r["target_program"] - 2],
                    "attention": r["attention"][selected],
                    "tv": [r["variation"][v] for v in ("control", "edited", selected)],
                    "p": [r["p_target"][v] for v in ("clean", "edited", selected)],
                }
                for k, r in zip(keys[half:], held)
            ],
        }
    return [records[k] for k in sorted(records)]


def pathway_data(root, name):
    """Recompute displayed means from individual trials before publishing."""
    records = {}
    if name not in ("guide", "visibility"):
        raise ValueError("Unknown intervention")
    for path in sorted(root.glob(f"*/{name}*.json")):
        if path.stem != name and not path.stem.removeprefix(name + "-").isdigit():
            continue
        run = path.parent.name
        data = read(path)
        summary, songs = data["summary"], data["songs"]
        size = len(songs)
        if size != summary["n" if name == "visibility" else "songs"] or not size:
            raise ValueError(f"Incomplete panel in {path}")
        if size < 32:
            continue
        if name == "visibility":
            keys = ("earlier", "compact", "written")
            for kind in keys:
                for field in ("tv", "drop", "p_target", "bits"):
                    mean = np.mean([r[kind][field] for r in songs.values()])
                    if not np.isclose(mean, summary[field][kind]):
                        raise ValueError(f"Visibility mismatch in {path}")
            details = [
                [int(k), r["bar"], r["inserted"], *[r[g]["tv"] for g in keys]]
                for k, r in songs.items()
            ]
        else:
            keys = ("original", "redirect", "new", "projection", "token")
            if "binding" in summary:
                keys += ("binding",)
            for kind in keys:
                for field in ("target", "other", "new", "margin"):
                    mean = np.mean(
                        [r["estimates"][kind][field] for r in songs.values()]
                    )
                    if not np.isclose(mean, summary[kind][field]):
                        raise ValueError(f"Guide mismatch in {path}")
            details = [
                [
                    int(k),
                    r["bar"],
                    r["plan_lag"],
                    r["lag"],
                    r["other"],
                    *[r["estimates"][g]["margin"] for g in keys],
                ]
                for k, r in songs.items()
            ]
        records[run, data["step"]] = {
            "arm": run,
            "step": data["step"],
            "n": size,
            "digest": data["weights"][:12],
            "summary": summary,
            "songs": details,
        }
    return [records[k] for k in sorted(records)]


def route_data(root):
    """Verify choice on the discovery set and recovery on the held-back set."""
    records = {}
    for path in sorted(root.glob("*/route*.json")):
        run = path.parent.name
        data = read(path)
        summary = data["summary"]
        keys = list(data["songs"])
        n = summary["discovery"]
        if n + summary["evaluation"] != len(keys):
            raise ValueError(f"Incomplete route study in {path}")
        if n < 32:
            continue
        grid = {
            k: v for k, v in summary["screen"].items() if "." in k or k.endswith(":mlp")
        }
        selected = summary["selected"]
        if grid[selected] != max(grid.values()):
            raise ValueError(f"Bad component selection in {path}")
        for component, score in grid.items():
            effects = [
                data["songs"][k]["margin"][component]
                - data["songs"][k]["margin"]["redirect"]
                for k in keys[:n]
            ]
            if not np.isclose(np.mean(effects), score):
                raise ValueError(f"Discovery score mismatch in {path}")
        test = summary["validation"]
        held = [data["songs"][k] for k in keys[n:]]
        for component, score in test.items():
            values = [s["margin"][component] for s in held]
            if not np.isclose(np.mean(values), score["mean"]):
                raise ValueError(f"Held-back score mismatch in {path}")
        records[run, data["step"]] = {
            "arm": run,
            "step": data["step"],
            "digest": data["weights"][:12],
            "selected": selected,
            "head": summary["head"],
            "mlp": summary["mlp"],
            "discovery": n,
            "test": test,
            "grid": grid,
            "songs": [
                [
                    int(k),
                    row["bar"],
                    row["plan_lag"],
                    row["other"],
                    *[row["margin"][key] for key in ("original", "redirect", selected)],
                ]
                for k, row in zip(keys[n:], held, strict=True)
            ],
        }
    return [records[k] for k in sorted(records)]


def rewrite_data(root):
    records = []
    for path in sorted(root.glob("*/rewrite*.json")):
        d = read(path)
        methods = list(d["summary"])
        for k in methods:
            for field, summary in d["summary"][k].items():
                values = [
                    r[k][field] for r in d["songs"].values() if r[k][field] is not None
                ]
                if len(values) != summary["n"] or (
                    values and not np.isclose(np.mean(values), summary["mean"])
                ):
                    raise ValueError(f"Replay mismatch in {path}")
        records.append(
            {
                "arm": path.parent.name,
                "step": d["step"],
                "n": len(d["songs"]),
                "excluded": len(d["skipped"]),
                "layer": d["layer"],
                "summary": d["summary"],
                "songs": [
                    [k, r["bar"], *[r[m]["match"] for m in methods[1:]]]
                    for k, r in d["songs"].items()
                ],
            }
        )
    return sorted(records, key=lambda x: (x["arm"], x["step"]))


def interval_data(root):
    results = []
    for path in sorted(root.glob("*/intervalhead*.json")):
        d = read(path)
        s = d["summary"]
        rows = list(d["songs"].values())
        if len(rows) != s["songs"] or sum(r["queries"] for r in rows) != s["queries"]:
            raise ValueError(f"Incomplete interval sample in {path}")
        for field in ("observed", "response", "gains"):
            for key, estimates in s[field].items():
                values = [r[field][key] for r in rows]
                if field == "gains":
                    for var, est in estimates.items():
                        if var == "bits_change":
                            raw = [
                                r["gains"][key]["bits"] - r["gains"]["1"]["bits"]
                                for r in rows
                            ]
                        else:
                            raw = [v[var] for v in values]
                        if not np.isclose(np.mean(raw), est["mean"]):
                            raise ValueError(f"Gain mismatch in {path}")
                elif not np.allclose(np.mean(values, axis=0), estimates["mean"]):
                    raise ValueError(f"Interval mismatch in {path}")
        results.append(
            {
                "arm": path.parent.name,
                "step": d["step"],
                "digest": d["weights"][:12],
                "summary": s,
            }
        )
    return sorted(results, key=lambda x: (x["arm"], x["step"]))


def channel_data(root):
    results = []
    for path in sorted(root.glob("*/channels*.json")):
        d = read(path)
        held = d["evaluation"]
        if d["discovery"].keys() & held.keys():
            raise ValueError(f"Channel panel overlap in {path}")
        ranking = d["ranked_zero_based"]
        if sorted(ranking) != list(range(d["channels"])) or np.any(
            np.diff(np.asarray(d["contribution"])[ranking]) > 0
        ):
            raise ValueError(f"Channel ranking mismatch in {path}")
        for key, stats in d["summary"].items():
            m = np.mean([r["margin"][key] for r in held.values()])
            diff = m - d["summary"]["redirect"]["mean"]
            if not (
                np.isclose(m, stats["mean"])
                and np.isclose(diff, stats["recovery"]["mean_change"])
            ):
                raise ValueError(f"Channel score mismatch in {path}")
        results.append(
            {
                "arm": path.parent.name,
                "step": d["step"],
                "digest": d["weights"][:12],
                "layer": d["layer"],
                "width": d["channels"],
                "n": len(held),
                "selection": len(d["discovery"]),
                "repeats": d["random_repeats"],
                "summary": d["summary"],
                "channels": [
                    [i, d["contribution"][i], d["amplitude"][i]] for i in ranking[:32]
                ],
            }
        )
    return sorted(results, key=lambda x: (x["arm"], x["step"]))


def rollout_data(root):
    results = []
    for path in sorted(root.glob("*/rollout*/result.json")):
        d = read(path)
        m = d["manifest"]
        tracks = d["songs"]
        if m != read(path.parent / "panel.json") or len(tracks) != m["count"]:
            raise ValueError(f"Rollout registration mismatch in {path}")
        if m.get("free_only"):
            # The replication estimates prompt return rates separately.
            # It has no notes-only or choices interventions to plot.
            continue
        summary = d["summary"]
        keys = [k for k in summary["recorded"] if "-" in k]
        fields = ("mass", "use", "far_mass", "opportunity")
        for mode, s in summary.items():
            if s["complete"] != sum(r[mode]["complete"] for r in tracks.values()):
                raise ValueError(f"Completion count mismatch in {path}")
            for window in ["all", *keys]:
                for field in fields:
                    metric = s[window][field]
                    pairs = [
                        (r["recorded"][window][field], r[mode][window][field])
                        for r in tracks.values()
                    ]
                    valid = [p for p in pairs if None not in p]
                    if not valid:
                        if (
                            metric["mean"] is not None
                            or metric["vs_recorded"] is not None
                        ):
                            raise ValueError(f"Missing comparisons in {path}")
                        continue
                    a, b = np.asarray(valid).T
                    delta = metric["vs_recorded"]
                    if (
                        len(b) != delta["n"]
                        or not np.isclose(b.mean(), metric["mean"])
                        or not np.isclose((b - a).mean(), delta["mean_change"])
                    ):
                        raise ValueError(f"Rollout comparison mismatch in {path}")
        controls = [
            label
            for key, label in [
                ("recorded_outline", "recorded outline"),
                ("recorded_profile", "recorded reuse target"),
                ("sample_profile", "sampled reuse target"),
            ]
            if m.get(key)
        ]
        if m["policy"].get("lag_pooling") == "aliases":
            controls.append("merge probabilities of identical parts")
        results.append(
            {
                "arm": path.parent.parent.name,
                "step": m["step"],
                "n": m["count"],
                "start": m["start"],
                "length": m["horizon"],
                "subtitle": " · ".join(controls),
                "digest": m["weights"][:12],
                "summary": {
                    mode: {
                        "complete": stats["complete"],
                        **{w: {f: stats[w][f] for f in fields} for w in ["all", *keys]},
                    }
                    for mode, stats in summary.items()
                },
                "windows": keys,
                "details": [
                    [int(sid), *[row[k]["all"]["mass"] for k in summary]]
                    for sid, row in tracks.items()
                ],
            }
        )
    return results


def paired_score(path):
    """Prefer the Score rerun on the same device as this candidate."""
    local = path.parent / "checks" / "score" / path.name
    default = path.parent.parent / "score" / path.name
    if not local.exists():
        return read(default)
    control = read(local)
    if default.exists():
        original = read(default)
        key = "sha256" if path.name == "distant-context.json" else "weights"
        if original[key] != control[key] or original["step"] != control["step"]:
            raise ValueError("The matched Score checkpoint changed")
    return control


def distance_data(root):
    results = []
    for path in sorted(root.glob("*/distant-context.json")):
        d = read(path)
        if d["version"] != 1:
            raise ValueError(f"Unknown history protocol in {path}")
        songs = d["songs"]
        summary = d["summary"]
        error = max(max(row["cache_error"].values()) for row in songs.values())
        if error > 0.002:
            raise ValueError(f"Poor replay agreement in {path}")
        for mode, result in summary.items():
            for name, estimate in result["delta"].items():
                pairs = [
                    (row["modes"]["full"][name], row["modes"][mode][name])
                    for row in songs.values()
                ]
                valid = [pair for pair in pairs if None not in pair]
                if not valid and estimate is None:
                    continue
                vals = np.array(valid)
                if (
                    not valid
                    or estimate is None
                    or len(valid) != estimate["n"]
                    or not np.isclose(np.mean(vals[:, 1]), result["mean"][name])
                    or not np.isclose(
                        np.mean(vals[:, 1] - vals[:, 0]), estimate["mean_change"]
                    )
                ):
                    raise ValueError(f"Context contrast mismatch in {path}")
        if "paired" in d:
            old = paired_score(path)
            if (
                old["sha256"] != d["baseline_sha256"]
                or old["songs"].keys() != songs.keys()
            ):
                raise ValueError(
                    "The score control for the capacity comparison changed"
                )
            for sid, row in songs.items():
                if row["rows_sha256"] != old["songs"][sid]["rows_sha256"]:
                    raise ValueError("Different passages in capacity comparison")
            for mode, metrics in d["paired"].items():
                for key, estimate in metrics.items():
                    base = old["summary"][mode]
                    here = summary[mode]
                    if estimate is None and here["delta"][key] is None:
                        continue

                    def value(part, mode=mode, key=key):
                        if mode == "full":
                            return part["mean"][key]
                        return part["delta"][key]["mean_change"]

                    if not np.isclose(
                        value(here) - value(base), estimate["mean_change"]
                    ):
                        raise ValueError(f"Unmatched capacity comparison in {path}")
        results.append(
            {
                "arm": path.parent.name,
                "step": d["step"],
                "subtitle": {"score": "29M", "scale": "66M"}.get(path.parent.name),
                "digest": d["sha256"][:12],
                "n": len(songs),
                "error": error,
                "summary": summary,
                "paired": d.get("paired"),
                "songs": [
                    [
                        int(sid),
                        *[
                            row["modes"][mode]["bpn"]
                            for mode in (
                                "full",
                                "no_direct",
                                "no_relay",
                                "attention_16",
                            )
                        ],
                    ]
                    for sid, row in songs.items()
                ],
            }
        )
    return sorted(results, key=lambda x: (x["arm"] != "score", x["step"]))


def note_path_data(path, record, held):
    p = path.with_name("note-path.json")
    if not p.exists():
        return None
    data = read(p)
    stats = data["summary"]
    if (
        data["version"] != 1
        or data["probe"] != hashlib.sha256(path.read_bytes()).hexdigest()
        or data["weights"] != record["weights"]
        or data["selected"] != record["summary"]["selected"]
        or held != list(data["songs"])
        or len(held) != stats["n"]
        or stats["max_error"] > 0.001
        or any(
            data["songs"][k]["rows_sha256"] != record["songs"][k]["rows_sha256"]
            for k in held
        )
    ):
        raise ValueError("Mismatched head-value experiment")
    for mode in ("restore", "insert"):
        for action, fields in stats[mode].items():
            for name, metric in fields.items():
                values = np.array(
                    [v[mode][action][name] for v in data["songs"].values()]
                )
                base = np.array(
                    [v[mode]["unchanged"][name] for v in data["songs"].values()]
                )
                if not np.isclose(values.mean(), metric["mean"]) or not np.isclose(
                    (values - base).mean(), metric["delta"]["mean_change"]
                ):
                    raise ValueError("Invalid change in a single key or value")
    return stats


def recall_data(root):
    results = []
    for path in sorted(root.glob("*/distant-note.json")):
        d = read(path)
        if d["version"] != 1:
            raise ValueError(f"Unknown distant-note protocol in {path}")
        stats = d["summary"]
        keys = list(d["songs"])
        trials = list(d["songs"].values())
        n = stats["discovery"]
        held = trials[n:]
        grid = stats["recovered_on_discovery"]
        selected = stats["selected"]
        if (
            n != len(held)
            or len(held) != stats["held"]
            or not held
            or selected != max(grid, key=grid.get)
            or stats["max_error"] > 0.001
        ):
            raise ValueError("Check distant-note split, selected head and replay")
        for sample in (trials[:n], held):
            if any(
                min(t["source_lag"], t["control_lag"]) < 32
                or abs(t["source_lag"] - t["control_lag"]) > 8
                or t["prefix"] < 3
                or t["prefix"] != t["control_prefix"]
                for t in sample
            ):
                raise ValueError("Unmatched distant notes")
            if (
                sum(t["delta"] for t in sample) != 0
                or 2 * sum(t["source_lag"] > t["control_lag"] for t in sample) != n
            ):
                raise ValueError("Unbalanced distant-note trials")
        for h, score in grid.items():
            deltas = [
                t["scores"]["original"][h] - t["scores"]["original"]["edited"]
                for t in trials[:n]
            ]
            if not np.isclose(np.mean(deltas), score):
                raise ValueError(f"Broken discovery patch in {path}")
        pred = stats["predictions"]
        actions = ["clean", "control", "edited", selected, "token"]
        for key in actions:
            for name, metric in pred[key].items():
                vals = [t["scores"][name] for t in held]
                avg = np.mean([v[key] for v in vals])
                dif = np.mean([v[key] - v["edited"] for v in vals])
                if not np.isclose(avg, metric["mean"]) or not np.isclose(
                    dif, metric["vs_edit"]["mean_change"]
                ):
                    raise ValueError(
                        "Held-back means do not reproduce the raw interventions"
                    )
        if "paired" in d:
            base = paired_score(path)
            if (
                d["baseline_sha256"] != base["weights"]
                or keys != list(base["songs"])
                or any(
                    base["songs"][i][k] != d["songs"][i][k]
                    for i in keys
                    for k in ("rows_sha256", "query", "source", "control", "delta")
                )
            ):
                raise ValueError("Unmatched distant-note capacity comparison")
            for key, sign in (("original", 1), ("changed", -1)):
                ref = base["summary"]["predictions"]["control"][key]["vs_edit"]
                delta = sign * (
                    pred["control"][key]["vs_edit"]["mean_change"] - ref["mean_change"]
                )
                if not np.isclose(d["paired"][key]["mean_change"], delta):
                    raise ValueError("Invalid matched note comparison")
        results.append(
            {
                "arm": path.parent.name,
                "step": d["step"],
                "subtitle": {"score": "29M", "scale": "66M"}.get(path.parent.name),
                "digest": d["weights"][:12],
                "error": stats["max_error"],
                "selected": selected,
                "grid": grid,
                "n": n,
                "predictions": pred,
                "attention": stats["attention"],
                "matched": stats["matched"],
                "lags": stats["lags"],
                "path": note_path_data(path, d, keys[n:]),
                "paired": d.get("paired"),
                "songs": [
                    [
                        int(i),
                        t["bar"],
                        t["source_lag"],
                        t["control_lag"],
                        t["prefix"],
                        t["delta"],
                        *[
                            [t["scores"][field][k] for k in actions]
                            for field in ("original", "changed", "observed", "tv")
                        ],
                    ]
                    for i, t in zip(keys[n:], held, strict=True)
                ],
            }
        )
    return sorted(results, key=lambda d: (d["arm"] != "score", d["step"]))


def entry_data(root):
    results = []
    for path in sorted(root.glob("*/entry.json")):
        d = read(path)
        if d["version"] != 1:
            raise ValueError("Unknown entrance experiment")
        raw = d["songs"]
        summary = d["summary"]
        pair = d.get("paired")
        rows = {}
        for group in ("gap", "all", "contrast"):
            subset = {
                k: v
                for k, v in raw.items()
                if v.get(group) and (group == "contrast" or v["ordinary"])
            }
            vals = [v[group] for v in subset.values()]
            if (
                len(vals) != summary[group]["songs"]
                or sum(r.get("n", 1) for r in vals) != summary[group]["events"]
            ):
                raise ValueError("Missing validation entrances")
            for k, v in summary[group].items():
                if k not in ("songs", "events", "interval") and not np.isclose(
                    v, np.mean([x[k] for x in vals])
                ):
                    raise ValueError("Forecast mean does not reproduce")
            if group == "contrast":
                rows[group] = [
                    [
                        int(k),
                        *(
                            d[group][field]
                            for field in (
                                "source",
                                "return",
                                "control",
                                "p_return",
                                "p_control",
                                "difference",
                            )
                        ),
                    ]
                    for k, d in subset.items()
                ]
            else:
                for s in subset.values():
                    mask = (
                        np.array(s["after_gap"])
                        if group == "gap"
                        else np.ones(len(s["bars"]), bool)
                    )
                    y, p = (
                        np.array(s["labels"])[mask],
                        np.array(s["probabilities"])[mask],
                    )
                    expected = [mask.sum(), y.mean(), p.mean(), ((p - y) ** 2).mean()]
                    if not np.allclose(
                        expected,
                        [s[group][f] for f in ("n", "observed", "predicted", "brier")],
                        atol=2e-7,
                        rtol=0,
                    ):
                        raise ValueError("Inconsistent observed entrance rates")
                rows[group] = [
                    [
                        int(k),
                        *(
                            d[group][field]
                            for field in (
                                "n",
                                "predicted",
                                "observed",
                                "brier",
                                "joint_bits",
                            )
                        ),
                    ]
                    for k, d in subset.items()
                ]
        for key in ("gap", "all"):
            delta = np.array([r[2] - r[3] for r in rows[key]])
            means = (
                np.random.default_rng(57134).choice(delta, (5000, len(delta))).mean(1)
            )
            lo, hi = np.quantile(means, [0.025, 0.975])
            summary[key]["interval"] = {
                "mean_change": float(delta.mean()),
                "low": float(lo),
                "high": float(hi),
            }
        if pair:
            baseline = paired_score(path)
            if (
                baseline["weights"] != d["baseline_sha256"]
                or raw.keys() != baseline["songs"].keys()
            ):
                raise ValueError("Different entrance forecast cohorts")
            for k, v in raw.items():
                old = baseline["songs"][k]
                if any(
                    old[t] != v[t]
                    for t in ("rows_sha256", "bars", "labels", "after_gap", "ordinary")
                ) or any(
                    old.get("contrast", {}).get(t) != v.get("contrast", {}).get(t)
                    for t in ("source", "return", "control", "y_return", "y_control")
                ):
                    raise ValueError("Mismatched history for an entrance")
            for group, metrics in pair.items():
                for field, c in metrics.items():
                    change = summary[group][field] - baseline["summary"][group][field]
                    if not np.isclose(change, c["mean_change"]):
                        raise ValueError("Incorrect paired forecast change")
        arm = path.parent.name
        results.append(
            {
                "arm": arm,
                "subtitle": {"score": "29M", "scale": "66M", "arranger": "6.6M"}.get(
                    arm
                ),
                "step": d["step"],
                "summary": summary,
                "rows": rows,
                "paired": pair,
                "digest": d["weights"][:12],
                "arranger": d["arranger"],
            }
        )
    return sorted(
        results,
        key=lambda d: (
            {"score": 0, "arranger": 1, "scale": 3}.get(d["arm"], 2),
            d["step"],
        ),
    )


def relay_data(root, *, drums=False):
    """Verify that the shown effects and selection belong to the same songs."""
    collection = []
    reference = None
    fields = ("lag", "alt", "new", "far") if drums else ("lag", "alt", "new")
    for arm, label in [
        ("score", "29M"),
        ("arranger", "headers only"),
        ("scale", "66M"),
    ]:
        path = root / arm / ("drum-cue.json" if drums else "part-cue.json")
        if not path.is_file():
            continue
        report = read(path)
        s = report["summary"]
        rows = report["songs"]
        selected = s["selected"]
        design = {k: (v["trial"], v["observed"]) for k, v in rows.items()}
        if reference is not None and reference != design:
            raise ValueError(f"Different cues in {path}")
        reference = design
        held = {k: r for k, r in rows.items() if r["trial"]["held"]}
        screen = {k: r for k, r in rows.items() if not r["trial"]["held"]}
        if (
            report["version"] != 1
            or report["arranger"] != (arm == "arranger")
            or ("observed_far" in s) != drums
            or (
                drums
                and sum(v["observed"] >= 8 for v in held.values()) != s["observed_far"]
            )
            or not len(screen) == len(held) == s["held"] == s["discovery"]
            or max(v["error"] for v in rows.values()) > 2e-4
            or sum(v["observed"] == v["trial"]["lag"] for v in held.values())
            != s["observed_lag"]
            or sum(v["observed"] == v["trial"]["alternative"] for v in held.values())
            != s["observed_alt"]
        ):
            raise ValueError(f"Invalid cue report at {path}")
        means = s["means"]
        changes = {}
        for key in s["screen"]:
            changes[key] = np.mean(
                [
                    r["choices"]["restore_" + key]["lag"]
                    - r["choices"]["redirect"]["lag"]
                    for r in screen.values()
                ]
            )
        if max(changes, key=changes.get) != selected:
            raise ValueError(f"Wrong block selected in {path}")
        for mode, measures in means.items():
            for f, target in measures.items():
                values = np.asarray([r["choices"][mode][f] for r in held.values()])
                if not np.isclose(values.mean(), target) or not np.all(
                    (0 <= values) & (values <= 1)
                ):
                    raise ValueError(f"Invalid probability in {path}")
        for key, a, b in [
            ("change", "original", "redirect"),
            ("lag", "original", "lag_only"),
            ("content", "original", "content_only"),
            ("restore", "redirect", "restore_" + selected),
            ("insert", "original", "insert_" + selected),
            ("bypass", "redirect", "bypass"),
        ]:
            for f in fields:
                effect = s["effects"][key][f]
                if effect["n"] != len(held) or not np.isclose(
                    means[b][f] - means[a][f], effect["mean_change"]
                ):
                    raise ValueError(f"Inconsistent effect in {path}")
        order = ["original", "redirect", "restore_" + selected]
        collection.append(
            {
                "arm": arm,
                "subtitle": label + (" · drums first" if drums else " · pitched pair"),
                "drums": drums,
                "step": report["step"],
                "digest": report["weights"][:12],
                "summary": s,
                "details": [
                    [
                        int(k),
                        t["bar"],
                        "Drums" if drums else t["leader"] - 2,
                        f"{len(t['palette'])} possible" if drums else t["follower"] - 2,
                        t["lag"],
                        t["alternative"],
                        r["observed"],
                        *[[r["choices"][m][f] for m in order] for f in fields],
                    ]
                    for k, r in held.items()
                    for t in (r["trial"],)
                ],
            }
        )
    return collection


def transfer_data(root):
    """Reconstruct paired effects of the same shift on new pieces."""
    collection = []
    design = None
    fields = ("requested", "to8", "to16", "opposite", "retrieve")
    shown = ("original", "random", "donor", "component", "remainder", "whole")
    for arm, label in (
        ("arranger", "headers only"),
        ("score", "29M"),
        ("scale", "66M"),
    ):
        path = root / arm / "lag-code.json"
        if not path.exists():
            continue
        report = read(path)
        s = report["summary"]
        rows = report["songs"]
        selection = {k: v["trial"] for k, v in rows.items()}
        donors = list(map(str, report["discovery"]))
        current = donors, selection
        if design is not None and current != design:
            raise ValueError(f"Different transfer songs at {path}")
        design = current
        if (
            report["version"] != 1
            or report["arranger"] != (arm == "arranger")
            or set(rows).intersection(donors)
            or not len(set(donors)) == len(donors) == len(rows) == s["n"]
            or max(r["error"] for r in rows.values()) > 2e-4
            or any(not {8, 16}.issubset(t["legal"]) for t in selection.values())
            or hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
            != report["offsets"]
        ):
            raise ValueError(f"Invalid transfer controls at {path}")
        ids = sorted(rows)
        for key, means in s["means"].items():
            values = np.asarray(
                [[rows[i]["choices"][key][f] for f in fields] for i in ids]
            )
            if (
                not np.allclose(values.mean(0), [means[k] for k in fields])
                or not np.all((0 <= values) & (values <= 1))
                or not np.allclose(values[:, 0], values[:, 1:3].mean(1))
                or np.any(values[:, 0] + values[:, 3] > values[:, 4] + 1e-5)
            ):
                raise ValueError(f"Invalid transfer probabilities at {path}")
        # Use the same song indices for every outcome. The primary metric
        # must reproduce the archived paired bootstrap against random.
        delta = np.asarray(
            [
                [
                    rows[i]["choices"]["donor"][f] - rows[i]["choices"]["random"][f]
                    for f in fields
                ]
                for i in ids
            ]
        )
        resampled = np.random.default_rng(57134).choice(len(ids), (5000, len(ids)))
        low, high = np.quantile(delta[resampled].mean(axis=1), [0.025, 0.975], axis=0)
        intervals = {
            f: {"mean_change": float(delta[:, j].mean()), "low": lo, "high": hi}
            for j, (f, lo, hi) in enumerate(zip(fields, low, high, strict=True))
        }
        if any(
            not np.isclose(s["vs_random"][k], v)
            for k, v in intervals["requested"].items()
        ):
            raise ValueError(f"Wrong transfer interval at {path}")
        collection.append(
            {
                "arm": arm,
                "subtitle": label,
                "step": report["step"],
                "digest": report["weights"][:12],
                "held": len(ids),
                "donors": len(donors),
                "means": s["means"],
                "intervals": intervals,
                "details": [
                    [
                        int(k),
                        t["bar"],
                        t["leader"] - 2,
                        t["follower"] - 2,
                        *[[rows[k]["choices"][m][f] for m in shown] for f in fields],
                    ]
                    for k, t in selection.items()
                ],
            }
        )
    return collection


def notation_data(root):
    """Keep the per-song activation swaps tied to the same original performances."""
    collection = []
    panel = None
    fields = ("reuse", "distant")
    keys = (
        "written",
        "lag",
        "pool",
        "lag+pool",
        "short",
        "lag+short",
        "pool+short",
        "lag+pool+short",
    )
    for arm, label in (
        ("score", "29M"),
        ("scale", "66M"),
        ("augmented", "29M dynamics"),
        ("expanded", "29M rewritten context"),
    ):
        folder = root / arm
        path = folder / "repeat-path.json"
        if not path.exists():
            continue
        prior = folder / "expansion.json"
        probe, data = read(prior), read(path)
        digest = hashlib.sha256(prior.read_bytes()).hexdigest()
        originals, rows = probe["trials"], data["trials"]
        tracks = {k: (v["digest"], v["first"]) for k, v in originals.items()}
        if (
            (panel is not None and panel != tracks)
            or data["probe"] != digest
            or data["weights"] != probe["weights"]
            or data["max_error"] > 1e-4
            or rows.keys() != tracks.keys()
            or len(rows) != 64
        ):
            raise ValueError(f"Different or incomplete repeat-sign probe at {path}")
        panel = tracks
        details = []
        statistics = {}
        for field in fields:
            s = data["summary"][field]
            matrix = np.array([[r[k][field] for k in keys] for r in rows.values()])
            means = matrix.mean(0)
            if (
                not np.all((matrix >= 0) & (matrix <= 1))
                or not np.allclose(means, [s["means"][k] for k in keys])
                or not np.isclose(
                    sum(e["mean_change"] for e in s["effects"].values()),
                    means[-1] - means[0],
                )
            ):
                raise ValueError(f"Incorrect probabilities or summary at {path}")
            statistics[field] = {"means": means.tolist(), "effects": s["effects"]}
        for k, record in rows.items():
            details.append(
                [
                    k,
                    tracks[k][1],
                    *[[round(record[m][f], 6) for m in keys] for f in fields],
                ]
            )
        heard = folder / "sounding-return.json"
        performed = None
        if heard.is_file():
            actual = read(heard)
            if actual["probe"] != digest or actual["trials"].keys() != tracks.keys():
                raise ValueError("Mismatched conditional draws")
            performed = actual["summary"]["attacks"]
        collection.append(
            {
                "arm": arm,
                "step": probe["step"],
                "subtitle": label,
                "statistics": statistics,
                "details": details,
                "performed": performed,
            }
        )
    return collection


def handoff_sounds(paths, report):
    folder = paths.parent / "answer-sounds"
    if not (folder / "trace.json").is_file():
        return None
    demo = read(folder / "trace.json")
    if (
        demo["version"] != 1
        or demo["paths"] != hashlib.sha256(paths.read_bytes()).hexdigest()
        or any(demo[k] != report[k] for k in ("head", "weights"))
        or not 0 <= demo["max_error"] <= 2e-4
        or not demo["held"]
        or any(len(demo[k]) != 16 for k in ("midi", "answer", "p_old", "p_new"))
        or any(type(n) is not int or not 0 <= n < 128 for n in demo["midi"])
        or any(not 0 <= x <= 1 for x in demo["p_old"] + demo["p_new"])
    ):
        raise ValueError("Mismatched guitar and sax illustration")
    clips = {}
    for label in sorted({"reference", *map(str, demo["midi"])}):
        clip = (folder / (label + ".mp3")).read_bytes()
        if hashlib.sha256(clip).hexdigest() != demo["audio"][label]:
            raise ValueError("Changed sax illustration")
        clips[label] = "data:audio/mpeg;base64," + base64.b64encode(clip).decode(
            "ascii"
        )
    return {
        "midi": demo["midi"],
        "b": demo["p_old"],
        "flat": demo["p_new"],
        "clips": clips,
    }


def handoff_paths(entry, report):
    """Validate all 16 last-query interventions before publishing any means."""
    path = entry.with_name("answer-paths.json")
    if not path.exists():
        return None
    data = read(path)
    fields = ["head_value", "other_values", "source_keys", "elsewhere"]
    if (
        data["version"] != 1
        or data["prior"] != hashlib.sha256(entry.read_bytes()).hexdigest()
        or any(data[k] != report[k] for k in ("head", "weights", "step"))
        or data["channels"] != fields
        or data["trials"].keys() != report["trials"].keys()
        or not 0 <= data["max_error"] <= 2e-4
    ):
        raise ValueError("Mismatched handoff paths")
    values = []
    for key, trial in data["trials"].items():
        old = report["trials"][key]["path"][-1]
        p = np.asarray(trial["probs"])
        if (
            p.shape != (16,)
            or not np.all((0 <= p) & (p <= 1))
            or not np.allclose(
                [p[0], p[15], p[1] - p[0]],
                [old["edited"], old["original"], old["gain"]],
                atol=2e-4,
                rtol=2e-4,
            )
        ):
            raise ValueError("Wrong note or single-value replay")
        values.append(p)
    avg = np.mean(values, axis=0)
    # Each predecessor set of size j occurs in j! * (3-j)! of the 24 orders.
    shares = []
    for i, name in enumerate(fields):
        diff = sum(
            (avg[k | 1 << i] - avg[k]) * (6, 2, 2, 6)[k.bit_count()] / 24
            for k in range(16)
            if not k & 1 << i
        )
        summary = data["summary"][name]
        if summary["n"] != len(values) or not np.isclose(
            diff, summary["mean_change"], atol=1e-8, rtol=0
        ):
            raise ValueError("Wrong handoff contribution")
        shares.append(float(diff))
    return {"p": avg.tolist(), "shares": shares, "demo": handoff_sounds(path, data)}


def handoff_follow(entry, report):
    """Keep the downstream effect tied to the exact earlier intervention."""
    path = entry.with_name("answer-follow.json")
    if not path.is_file():
        return None
    head_path = entry.with_name("answer-heads.json")
    heads, result = read(head_path), read(path)
    rows = result["trials"]
    selected = {k: v for k, v in rows.items() if v is not None}
    if (
        result["version"] != 1
        or heads["prior"] != hashlib.sha256(entry.read_bytes()).hexdigest()
        or result["prior"] != hashlib.sha256(head_path.read_bytes()).hexdigest()
        or heads["first"] != report["head"]
        or heads["weights"] != report["weights"]
        or any(result[k] != heads[k] for k in ("first", "second", "weights"))
        or rows.keys() != report["trials"].keys()
        or heads["trials"].keys() != rows.keys()
        or not selected
        or len(selected) != result["n"]
        or len(rows) != result["total"]
    ):
        raise ValueError("Mismatched sixth-attack intervention")
    for k, v in selected.items():
        source = heads["trials"][k]
        if not np.allclose(
            [v[name]["fifth"] for name in ("intact", "edited", "restored")],
            [source["intact"], source["edited"], source["edited"] + source["pair"]],
            rtol=2e-4,
            atol=2e-4,
        ):
            raise ValueError("Changed the fifth pitch intervention")
        for name in ("intact", "edited", "restored"):
            p = v[name]
            if not (
                0 <= p["both"] <= p["sixth"] <= 1
                and 0 <= p["both"] <= p["fifth"] <= 1
                and np.isclose(p["both"], p["fifth"] * p["given_original"])
                and (
                    name != "restored"
                    or p["given_original"] == v["edited"]["given_original"]
                )
            ):
                raise ValueError("Impossible joint probability at attack six")
    summary = result["summary"]
    for key in ("fifth", "sixth", "both"):
        for label in ("intact", "edited", "restored"):
            actual = np.mean([r[label][key] for r in selected.values()])
            if not np.isclose(actual, summary[label][key], atol=1e-8, rtol=0):
                raise ValueError("Wrong mean for the sixth attack")
        change = summary["restored_minus_edited"][key]
        if change["n"] != len(selected) or not np.isclose(
            change["mean_change"], summary["restored"][key] - summary["edited"][key]
        ):
            raise ValueError("Wrong recovery estimate at attack six")
    return {k: result[k] for k in ("n", "total", "first", "second", "summary")}


def handoff_data(root):
    """Keep note-by-note summaries linked to their selected head and cue edits."""
    collection = []
    participants = None
    fields = ("original", "edited", "drop", "gain", "key_gain", "attention")
    for arm, label in (
        ("score", "29M"),
        ("scale", "66M"),
        ("expanded", "29M rewritten context"),
        ("handoff", "29M melody handoffs"),
    ):
        folder = root / arm
        path = folder / "answer-entry.json"
        if not path.is_file():
            continue
        result = read(path)
        prior = folder / "distant-note.json"
        first = read(prior)
        if (
            result["version"] != 1
            or result["prior"] != hashlib.sha256(prior.read_bytes()).hexdigest()
            or result["head"] != first["summary"]["selected"]
            or result["weights"] != first["weights"]
            or result["step"] != first["step"]
            or not 0 <= result["max_error"] <= 2e-4
        ):
            raise ValueError("Handoff head or checkpoint changed")
        data, stats = result["trials"], result["summary"]
        keys = {k: (v["digest"], v["delta"]) for k, v in data.items()}
        if (
            not keys
            or participants is not None
            and keys != participants
            or stats["count"] != len(keys)
            or len(stats["means"]) != 5
            or any(len(v["path"]) != 5 for v in data.values())
        ):
            raise ValueError("Mismatched five-attack handoff panel")
        participants = keys
        for i, record in enumerate(stats["means"]):
            for f in fields:
                measured = np.mean([s["path"][i][f] for s in data.values()])
                if not np.isclose(record[f], measured, atol=1e-8, rtol=0):
                    raise ValueError("Wrong mean for the selected handoffs")
        extra = folder / "answer-middle.json"
        middle = None
        if extra.is_file():
            alt = read(extra)
            if (
                alt["prior"] != hashlib.sha256(path.read_bytes()).hexdigest()
                or alt["head"] != result["head"]
                or alt["weights"] != result["weights"]
                or alt["trials"].keys() != keys.keys()
                or not 0 <= alt["max_error"] <= 2e-4
                or any(
                    alt["trials"][k]["original"] != data[k]["path"][-1] for k in keys
                )
            ):
                raise ValueError("Mismatched cue edit")
            middle = alt["summary"]
            for f in fields:
                m = np.mean(
                    [
                        v[shift][f]
                        for v in alt["trials"].values()
                        for shift in ("down", "up")
                    ]
                )
                if not np.isclose(
                    m, middle[f]["altered"], atol=1e-8, rtol=0
                ) or not np.isclose(
                    stats["means"][-1][f], middle[f]["intact"], atol=1e-8, rtol=0
                ):
                    raise ValueError("Wrong mean for the middle notes")
        collection.append(
            {
                "arm": arm,
                "step": result["step"],
                "subtitle": label,
                "head": result["head"],
                "statistics": stats,
                "middle": middle,
                "paths": handoff_paths(path, result),
                "follow": handoff_follow(path, result),
                "examples": [
                    [k, v["path"][0]["lag"], *[round(t["drop"], 6) for t in v["path"]]]
                    for k, v in data.items()
                ],
            }
        )
    return collection


def compile_data(root):
    folder = root / "activation"
    result = {
        "countdown": countdown_data(root),
        "ensemble": ensemble_data(root),
        "visibility": pathway_data(root, "visibility"),
        "guide": pathway_data(root, "guide"),
        "route": route_data(root),
        "rewrite": rewrite_data(root),
        "interval": interval_data(root),
        "channels": channel_data(root),
        "rollout": rollout_data(root),
        "distance": distance_data(root),
        "recall": recall_data(root),
        "entry": entry_data(root),
        "relay": relay_data(root, drums=True) + relay_data(root),
        "transfer": transfer_data(root),
        "notation": notation_data(root),
        "handoff": handoff_data(root),
        "examples": {
            "validation": group(sorted(folder.glob("val_*.json"))),
            "frozen": group(sorted(folder.glob("frozen*.json"))),
            "loop": group([folder / "loop19.json"]),
            "varied": group(sorted(folder.glob("varied*.json"))),
        },
        "replay": min(
            read(p)["cached_cosine_min"]
            for p in folder.glob("*.json")
            if p.with_suffix(".npz").exists()
        ),
        "context": {
            k: {
                "value": round(r["mean"], 4),
                "interval": [round(r["total"][i], 4) for i in ("low", "high")],
            }
            for k, r in read(root / "v2/history.json")["stats"].items()
        },
    }
    old = read(folder / "duplicates.json")
    result["counts"] = old["counts"]
    result["policies"] = {}
    for mode in ("normal-1.0", "normal-0.95", "no_memory-1.0"):
        p = np.array([r[mode]["same_row"] for r in old["trials"].values()])
        result["policies"][mode] = {
            "mean": p.mean(0).round(6).tolist(),
            "forced": (p >= 0.999999).sum(0).tolist(),
        }
    result["ablate"] = {}
    for seed in [7, 19]:
        d = read(folder / f"ablate-frozen{seed}.json")
        result["ablate"][str(seed)] = {
            "baseline": d["baseline"]["same_row"],
            "matrix": np.array([a["same_row"] for a in d["ablations"]])
            .reshape(8, 8)
            .round(6)
            .tolist(),
        }
    patched = read(folder / "patch.json")
    selected = patched["selected"]
    data = patched["summary"]["confirmation"]
    result["patch"] = {
        "selected": selected,
        "baseline": data["corrupt"]["mean"][0],
        "clean": data["clean"]["mean"][0],
        "interval": [t[0] for t in data[selected]["interval"]],
        "matrix": [
            [round(data[f"{i}.{j}"]["mean"][0], 6) for j in range(1, 9)]
            for i in range(1, 9)
        ],
    }
    result["comparisons"] = {}
    result["training"] = {}
    result["chronological"] = read(folder / "recall.json")["summary"]
    if (folder / "joint-heads.json").is_file():
        result["joint"] = read(folder / "joint-heads.json")["summary"]
    pitch = read(folder / "pitch-patch.json")
    result["trace"] = {}
    for arm, label in [
        ("v2", "Original"),
        ("unique", "Deduplicated"),
        ("ordered", "Deduplicated and sorted"),
    ]:
        path = root / arm / "pitch-trace.json"
        if not path.exists():
            continue
        tracing = read(path)
        if arm == "v2":
            if list(tracing["entries"]) != list(pitch["entries"]):
                raise ValueError("Pitch intervention and trace panels differ")
            for idx, row in tracing["entries"].items():
                observed = pitch["entries"][idx]["data"]["source_changed_head_restored"]
                if abs(row["outputs"]["7.2:whole"][0] - observed["original"]) > 1e-4:
                    raise ValueError("Cached trace disagrees with full forward pass")
        result["trace"][label] = tracing["summary"]
    pitch_ids = {
        i: int(k.split("_")[1])
        for k, i in read(folder / "vocab.json").items()
        if k.startswith("Pitch_")
    }
    keys = ("original", "altered")
    result["pitch"] = {
        "mean": {
            mode: [pitch["summary"][mode][k]["mean"] for k in keys]
            for mode in next(iter(pitch["entries"].values()))["data"]
        },
        "songs": {},
    }
    for song, row in pitch["entries"].items():
        t = row["trial"]
        result["pitch"]["songs"][song] = {
            "pitch": pitch_ids[t["original_pitch"]],
            "other": pitch_ids[t["altered_pitch"]],
            "lag": t["distance"],
            "controlLag": t["control_distance"],
            "probabilities": {
                mode: [r[k] for k in keys] for mode, r in row["data"].items()
            },
        }
    for view in ("unique", "ordered"):
        series = trajectory(root / view)
        if series:
            result["training"][view] = series
        experiments = sorted((root / view).glob("probe-*.json"))
        if experiments:
            d = read(experiments[-1])
            if d["step"] != 22000:
                continue
            result["comparisons"][view] = {
                "step": d["step"],
                "p": d["summary"]["normal-1.0"]["mean"],
                "forced": d["summary"]["normal-0.95"]["forced"][-1],
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/inside-the-transformer.html")
    )
    args = parser.parse_args()
    data = compile_data(args.root)
    template = Path(__file__).with_name("activation_view.html").read_text()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        template.replace(
            "/*DATA*/null", json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        )
    )
    print(args.out, "| minimum replay cosine", data["replay"])


if __name__ == "__main__":
    main()
