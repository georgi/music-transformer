"""Publish the measured quartet label intervention as a self-contained player."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from symusic import Score

from experiments.classical_ab import read
from experiments.classical_build import codec
from experiments.classical_handoff import bars
from experiments.classical_listen import locations
from experiments.classical_trial import ROOT
from experiments.openscore import sha
from src import score_codec as sc


def build(root):
    path = root / "continuations" / "relabel"
    meta = read(path / "result.json")
    pair = read(root / "continuations" / "handoff.json")["StringQuartets"]
    if (
        meta["weights"] != pair["qwen3"]["weights"]
        or meta["weights"] != sha(root / "qwen3-v1" / "best.pt")
        or meta["source"] != 2
        or len(meta["changed_rows"]) != 4
    ):
        raise ValueError("Different intervention or weights")
    c = codec()
    output = {}
    for player in ("baseline", "qwen3"):
        probe = pair[player]["intervention"]["alias"]
        if (probe["bar"], probe["original_lags"], probe["new_lag"]) != (
            16,
            [10] * 4,
            14,
        ):
            raise ValueError("This example requires a shared ten-bar jump")
        output[player] = {
            k: [v["14"], v["10"]] for k, v in probe["probabilities"].items()
        }
    prefix = None
    for name, lag in [("regular", 10), ("earliest", 14)]:
        with np.load(path / (name + ".npz"), allow_pickle=False) as data:
            raw = data["score"]
        start = np.flatnonzero(raw[:, sc.KIND] == sc.BAR)[16]
        if raw[start + 1, sc.KIND] != sc.TRACK or raw[start + 1, sc.B] != sc.NEW + lag:
            raise ValueError("The violin chose another source")
        if prefix is not None and not np.array_equal(prefix, raw[: start + 1]):
            raise ValueError("Mismatched openings")
        prefix = raw[: start + 1]
        packed = c.decode(raw, partial=True)
        signature = bars(packed, c)
        if not signature[1] == signature[5] == signature[15]:
            raise ValueError("The three source bars must be identical")
        timing, _ = locations(packed, c)
        if not np.allclose(timing[:25], np.arange(25) * 1.2):
            raise ValueError("Unexpected meter")
        music = Score(path / (name + ".mid")).to("second")
        output[name] = [
            [round(n.time, 3), round(n.duration, 3), n.pitch]
            for t in music.tracks
            for n in t.notes
            if n.time < 28.79
        ]
    output["audio"] = base64.b64encode((path / "quartet.mp3").read_bytes()).decode()
    template = Path(__file__).with_suffix(".html").read_text()
    (root / "qwen3-cue.html").write_text(
        template.replace(
            "__DEMO__", json.dumps(output, separators=(",", ":"), allow_nan=False)
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    build(parser.parse_args().root)
