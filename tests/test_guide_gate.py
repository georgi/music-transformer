import pytest

from experiments.guide_gate import action, compare


def estimate(p, q):
    return {"target": p, "other": q, "new": 1 - p - q}


def test_recover_shared_action_and_reject_other_changes():
    estimates = {"original": estimate(0.7, 0.1), "binding": estimate(0.2, 0.6)}
    assert action(estimates) == pytest.approx(0.5)
    estimates["binding"]["other"] += 0.05
    with pytest.raises(ValueError):
        action(estimates)


def test_compare_checks_labels_and_reproduces_accepted_mass():
    def report(enabled):
        data = {"step": 1, "weights": "toy", "songs": {}}
        for i, lag in enumerate((16, 0, 0, 16)):
            p = 0.7 if lag else 0.1
            row = {
                "observed": lag,
                "lag": 16,
                "plan_lag": 16,
                "program": 3,
                "estimates": {"original": estimate(0.2, 0.1)},
            }
            if enabled:
                row["estimates"] = {
                    "original": estimate(p + 0.1, 0.1),
                    "binding": estimate(0.1, p + 0.1),
                }
            data["songs"][str(i)] = row
        return data

    baseline, model = report(False), report(True)
    result = compare(baseline, model)["summary"]
    assert result["hits"] == 2
    assert result["action"]["auc"] == 1
    assert result["outline"]["auc"] == 0.5
    assert result["action"]["hit"] == pytest.approx(0.7)
    assert result["binding"]["brier"] == pytest.approx(0.04)
    echo = compare(baseline, model, control="binding", candidate="echo")
    assert echo["summary"]["brier_change"] == result["brier_change"]
    assert echo["summary"]["binding"] == result["outline"]
    assert echo["summary"]["echo"] == result["binding"]
    assert "outline" not in echo["songs"]["0"]
    with pytest.raises(ValueError, match="distinct"):
        compare(baseline, model, candidate="action")
    with pytest.raises(ValueError, match="Different intervention"):
        compare(baseline, dict(model, songs={}))
    model["songs"]["1"]["lag"] = 10
    with pytest.raises(ValueError, match="differs"):
        compare(baseline, model)
