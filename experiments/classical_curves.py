"""Write a portable, paired loss chart from records collected by the Colab CLI."""

import argparse
import json
from pathlib import Path


def runs(path):
    logs = {}
    for title, run in [("Llama", "score-v1"), ("Qwen3", "qwen3-v1")]:
        folder = path / run
        source = folder / "metrics.jsonl"
        if not source.exists():
            source = folder / "compound.jsonl"
        if not source.exists():
            return None
        logs[title] = {
            r["step"]: r
            for r in map(json.loads, source.read_text().splitlines())
            if r.get("full")
        }
    common = sorted(logs["Llama"].keys() & logs["Qwen3"].keys())
    if not common:
        return None
    data = []
    for step in common:
        a, b = (rows[step] for rows in logs.values())
        if not a["validation_notes"] == b["validation_notes"] == 227273:
            raise ValueError(f"{path} has inconsistent validation data")
        data.append([step, a["validation_loss"], b["validation_loss"]])
    return data


def build(root):
    results = {s: v for s, v in [(37, runs(root)), (71, runs(root / "seed71"))] if v}
    if not results:
        raise ValueError("No matching validation checkpoints")
    page = Path(__file__).with_suffix(".html").read_text()
    (root / "qwen3-curves.html").write_text(
        page.replace("__DATA__", json.dumps(results))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/research/classical"))
    build(parser.parse_args().root)
