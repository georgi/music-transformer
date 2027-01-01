import pytest

from experiments.answer_screen import screened


def example(songs, pilot):
    examples = [{"id": f"{sid}-other", "song": sid} for sid in songs]
    manifest = {
        "examples": examples,
        "source": "src",
        "screen": "selection",
        "pilot_only": pilot,
    }

    def player(tag):
        trial = {
            "bits": 2 - tag,
            "forecast": 0.6,
            "recorded": 1,
            "brier": 0.16,
            "hit": 1,
        }
        return {
            "panel": "panel",
            "weights": str(tag),
            "against": "0" if tag else None,
            "trials": {x["id"]: dict(trial) for x in examples},
        }

    return manifest, "panel", player(0), player(1)


def test_full_answer_comparison_preserves_groups_and_excludes_possible_matches():
    audit = {
        "version": 1,
        "potential_songs": [1],
        "matches": [{"song": 1}],
        "split": "validation",
        "songs": 5,
        "corpus": "src",
    }
    main = example([0, 1, 2], False)
    held = example([3, 4], True)
    output = screened(main, held, audit)
    assert output["main"]["candidate"]["other"]["songs"] == 3
    assert output["main_screened"]["candidate"]["other"]["songs"] == 2
    pooled = output["both_screened"]["candidate"]["other"]
    assert pooled["songs"] == 4 and pooled["change_bits"]["change"] == -1
    with pytest.raises(ValueError, match="disjoint"):
        screened(main, example([2], True), audit)
    with pytest.raises(ValueError, match="validation"):
        screened(main, held, dict(audit, split="test"))
    held[3]["trials"]["3-other"]["recorded"] = 0
    with pytest.raises(ValueError, match="recorded"):
        screened(main, held, audit)
