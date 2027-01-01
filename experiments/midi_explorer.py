"""Small offline chart. Only aggregate bin totals go into the HTML."""

import json
from pathlib import Path

import numpy as np

from experiments.midi_audit import SOURCES

MESSAGES = [
    0,
    1,
    2,
    4,
    8,
    12,
    16,
    20,
    24,
    32,
    48,
    64,
    80,
    100,
    128,
    256,
    512,
    1000,
    2000,
    3000,
]
FRACTIONS = [
    0,
    0.001,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.75,
    0.90,
    1,
]
METRICS = {
    "program_events": (
        "Program messages",
        100,
        MESSAGES,
        "Includes setup, repeats, drum kits and messages followed by no note.",
    ),
    "played_changes": (
        "Played instrument switches",
        100,
        MESSAGES[:-2],
        "Changes between consecutive non-drum attacks in the same MIDI track and channel.",
    ),
    "programs": (
        "Pitched programs in Score",
        17,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 17, 20, 24, 32, 40, 48, 56],
        "Count of ordinary programs 0–119 still present after encoding. Drums and effects are separate.",
    ),
    "changes_per_1k": (
        "Switches per 1,000 non-drum attacks",
        20,
        MESSAGES[:-3],
        "Normalizes played switches by the size of the performance.",
    ),
    "oob_share": (
        "Notes outside pitch limits",
        0.10,
        FRACTIONS,
        "Share of parsed notes outside MIDI pitches 21–109 or drum keys 27–88. These disappear before Score.",
    ),
    "preexisting_share": (
        "Duplicate note keys at original ticks",
        0.25,
        FRACTIONS,
        "Share of in-range notes already sharing a tick, program and pitch. Includes doubled tracks.",
    ),
    "grid_share": (
        "Extra mergers from grid timing",
        0.20,
        FRACTIONS,
        "Distinct ticks merged by timing quantization, divided by all in-range notes. Excludes same-tick duplicates.",
    ),
    "conflict_share": (
        "Velocity or duration conflicts",
        0.20,
        FRACTIONS,
        "Share of in-range notes dropped with velocity or duration different from the first kept note.",
    ),
    "muted_share": (
        "Attacks under zero volume",
        0.25,
        FRACTIONS,
        "A track’s CC7 volume or CC11 expression was zero at note-on. Later swells may be intentional.",
    ),
    "unpaired_share": (
        "Attacks without releases",
        0.10,
        FRACTIONS,
        "Positive note-ons without a corresponding note-off in the same track and channel.",
    ),
    "empty_run": (
        "Longest run of bars without new notes",
        32,
        [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 4096],
        "Count of consecutive bars without attacks. A note can still be sounding.",
    ),
    "short_share": (
        "Shortest duration bin",
        0.75,
        FRACTIONS,
        "Share of performed notes assigned the minimum length of one grid step, including percussion.",
    ),
    "drum_share": (
        "Drum share",
        0.50,
        FRACTIONS,
        "Drum attacks as a share of all performed notes after Score normalization.",
    ),
    "reference_share": (
        "Notes copied by reference",
        0.75,
        FRACTIONS,
        "Share of performed notes carried by repeated parts. Repeated accompaniment is common.",
    ),
    "targets": (
        "Prediction targets per song",
        8000,
        [
            0,
            250,
            500,
            750,
            1000,
            1500,
            2000,
            2500,
            3000,
            3500,
            4000,
            5000,
            6000,
            7000,
            8000,
            8192,
            10000,
            15000,
            20000,
            30000,
        ],
        "Non-padding targets across nonempty windows, after reference compression. Includes headers and bar tokens.",
    ),
    "targets_per_note": (
        "Prediction targets per note",
        1.5,
        [
            0,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
            1.8,
            2,
        ],
        "Headers cost more per performed note in sparse music. References reduce this ratio.",
    ),
}


def bins(d, key, cuts, select):
    x = d[key]
    valid = select & np.isfinite(x)
    b = np.searchsorted(cuts, x[valid], side="right") - 1
    if np.any(b < 0):
        raise ValueError(f"{key} below first cut")
    weights = [
        np.ones(len(x)),
        d["notes"],
        d["targets"],
        d["played_changes"] == 0,
        d["grid_added"],
        d["conflicts"],
        np.isfinite(d["played_changes"]),
    ]
    totals = [int(v[select].sum()) for v in weights]
    hist = np.array(
        [np.bincount(b, weights=v[valid], minlength=len(cuts)) for v in weights],
        dtype=np.int64,
    )
    return {"totals": totals, "bins": hist.T.tolist()}


def build_explorer(d, dest, *, with_replay=True):
    result = []
    for key, (title, default, cuts, helptext) in METRICS.items():
        groups = {
            s: bins(
                d,
                key,
                cuts,
                d["source"] == s if s != "all" else np.ones(len(d[key]), bool),
            )
            for s in ("all", *SOURCES)
        }
        result.append(
            {
                "title": title,
                "index": cuts.index(default),
                "percent": cuts == FRACTIONS,
                "cuts": cuts,
                "help": helptext,
                "groups": groups,
            }
        )
    template = Path(__file__).with_suffix(".html").read_text()
    if (dest.parent / "cases.html").exists():
        template = template.replace(
            "<!-- CASE_LINK -->", '<a href="cases.html">Six examples</a>'
        )
    if not with_replay:
        template = template.replace(
            '<a href="replay.csv">Grid replay</a>',
            '<a href="programs.csv">Program counts</a>',
        )
    dest.write_text(
        template.replace(
            "__METRICS__", json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        )
    )
