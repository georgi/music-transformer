from copy import deepcopy

import pytest

from experiments.paired_loss import compare


def example():
    def result(a, b):
        return {
            "per_song": {"bits": [a, b], "notes": [2, 8]},
            "all": {"bpn": (a + b) / 10},
            "no_exact_overlap": {"bpn": b / 8},
        }

    return {
        "split": "validation",
        "precision": "fp32",
        "corpus": "small",
        "models": {"a": result(10, 12), "b": result(6, 14)},
        "excluded_song_ids": [0],
    }


def test_paired_uses_total_sounding_notes_and_whole_songs():
    report = example()
    r = compare(report, "a", report, "b", draws=500)
    overall = r["all"]["metrics"]["overall"]
    assert overall["change"] == pytest.approx(-0.2)
    assert overall["low"] == -2 and overall["high"] == 0.25
    strict = r["no_exact_overlap"]["metrics"]["overall"]
    assert strict["change"] == 0.25 and strict["better_songs"] == 0
    assert strict["low"] == strict["high"]


def test_augmentation_audit_is_additional_and_uses_song_ids():
    report = example()
    report["song_ids"] = [8, 2]
    report["excluded_song_ids"] = []
    for m in report["models"].values():
        m["no_exact_overlap"] = m["all"]
    audit = {
        "version": 1,
        "corpus": "small",
        "split": "validation",
        "songs": 2,
        "potential_songs": [2],
        "matches": [{"song": 2}],
    }
    data = compare(report, "a", report, "b", draws=10, audit=audit)
    assert data["no_exact_overlap"]["songs"] == 2
    assert data["screened_out"] == [2]
    assert data["no_augmented_overlap"]["metrics"]["overall"]["change"] == -2
    for change in ({"split": "test"}, {"corpus": "other"}, {"potential_songs": [8]}):
        with pytest.raises(ValueError, match="audit"):
            compare(report, "a", report, "b", draws=10, audit={**audit, **change})


@pytest.mark.parametrize(
    "change", ["mismatched", "reordered", "header", "different", "inconsistent"]
)
def test_reject_mismatched_comparisons(change):
    left = example()
    right = deepcopy(left)
    model = right["models"]["b"]
    if change == "mismatched":
        model["per_song"]["notes"][0] = 1
    if change == "reordered":
        right["song_ids"] = [1, 0]
    if change == "header":
        model["view"] = "headers_only"
    if change == "different":
        right["split"] = "test"
    if change == "inconsistent":
        model["all"]["bpn"] = 4
    with pytest.raises(ValueError):
        compare(left, "a", right, "b", draws=20)
