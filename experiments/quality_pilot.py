"""Fit an interim review ranking with zero use of held-out judgments."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from experiments.quality_gbt import CONFIG, choose, oof, portable, save
from experiments.quality_infer import matrix, output, sha


def main(root, dest):
    keys = {
        r["uid"]: r
        for path in root.glob("*-key.json")
        for r in json.loads(path.read_text())["songs"]
        if r["split"] == "fit"
    }
    rows = []
    for line in (root / "labels.jsonl").read_text().splitlines():
        note = json.loads(line)
        if note["uid"] not in keys:
            continue
        r = keys.pop(note["uid"])
        assert r["midi_sha256"] == note["midi_sha256"] and note["audio_sha256"] == sha(
            root / "auditions" / (note["uid"] + ".mp3")
        )
        rows.append({**r, **note, "bad": int(note["verdict"] == "bad")})
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "fit.jsonl"
    with path.open("x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    names = sorted(rows[0]["features"])
    x = matrix(rows, names)
    y = np.array([r["bad"] for r in rows])
    assert len({r["group"] for r in rows}) == len(rows)
    p, k = oof(x, y)
    g = GradientBoostingClassifier(**CONFIG).fit(x, y)
    m = portable(g, names)
    m.update(
        status="partial pilot, ranking only, no assessment",
        review_cutoff=None,
        training_ids=[r["id"] for r in rows],
        features_sha256=sha(Path("experiments/arrangement_quality.py")),
        fit_sha256=sha(path),
        config=CONFIG,
    )
    save(dest / "gbt.json", m)
    replay = json.loads((dest / "gbt.json").read_text())
    np.testing.assert_allclose(
        output(replay, x), g.predict_proba(x)[:, 1], atol=2e-14, rtol=0.0
    )
    save(
        dest / "pilot.json",
        {
            "n": len(rows),
            "bad": int(y.sum()),
            "oof_folds": k,
            "scores": dict(zip([r["uid"] for r in rows], p.tolist(), strict=True)),
            "proposed_cutoff": choose(y, p),
        },
    )
    print(len(rows), int(y.sum()), "verified")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, default=Path("data/research/quality"))
    a.add_argument("--dest", type=Path, default=Path("docs/quality/pilot"))
    p = a.parse_args()
    main(p.root, p.dest)
