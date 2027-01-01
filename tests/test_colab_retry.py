import subprocess
from unittest.mock import Mock, call

import pytest

import colab_train


def failure(message):
    return subprocess.CalledProcessError(1, ["colab", "new"], stderr=message)


REFUSED = "Allocation refused (precondition failed)"
TIMEOUT = "Allocation request for A100 timed out."


def test_waits_until_allocated(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(colab_train.time, "sleep", sleep)
    run = Mock(side_effect=[failure(REFUSED), failure(REFUSED), None])
    colab_train.allocate(run, "A100", 60, 0)
    assert (
        run.call_args_list == [call("new", "--gpu", "A100", stderr=subprocess.PIPE)] * 3
    )
    assert sleep.call_args_list == [call(60)] * 2


def test_ordered_gpu_fallback_after_confirmed_failures(monkeypatch):
    monkeypatch.setattr(colab_train.time, "sleep", Mock())
    monkeypatch.setattr(colab_train, "assignments", Mock(return_value=set()))
    run = Mock(side_effect=[failure(TIMEOUT), failure(REFUSED), failure(REFUSED), None])
    colab_train.allocate(run, "L4", 60, 4, alternatives=["A100", "H100"])
    assert [args.args[2] for args in run.call_args_list] == ["L4", "A100", "H100", "L4"]
    colab_train.assignments.assert_called_once_with()


@pytest.mark.parametrize(
    ("error", "delay", "limit", "calls"),
    [
        ("Backend rejected accelerator", 60, 0, 1),
        ("Authentication required", 60, 0, 1),
        (REFUSED, 0, 0, 1),
        (REFUSED, 60, 2, 2),
    ],
)
def test_retry_boundaries(monkeypatch, error, delay, limit, calls):
    monkeypatch.setattr(colab_train.time, "sleep", Mock())
    run = Mock(side_effect=failure(error))
    with pytest.raises(subprocess.CalledProcessError):
        colab_train.allocate(run, "A100", delay, limit)
    assert run.call_count == calls


@pytest.mark.parametrize("active", [True, False])
def test_timeout_checks_server(monkeypatch, active):
    monkeypatch.setattr(colab_train.time, "sleep", Mock())
    result = Mock(
        stdout="runtime found"
        if active
        else "[colab] No active sessions found on server.",
        stderr="",
    )
    monkeypatch.setattr(subprocess, "run", Mock(return_value=result))
    run = Mock(side_effect=[failure(TIMEOUT), None])
    if active:
        with pytest.raises(RuntimeError, match="uncertain"):
            colab_train.allocate(run, "L4", 60, 0)
        assert run.call_count == 1
    else:
        colab_train.allocate(run, "L4", 60, 0)
        assert run.call_count == 2


def test_long_run_forwarding(monkeypatch):
    import sys

    commands = []

    def run(args, **kwargs):
        if args[1] == "exec":
            commands.append(kwargs["input"])

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["colab_train.py", "--context", "8192", "--effective", "4", "--micro", "4"],
    )
    colab_train.launch()
    assert "'--context', '8192'" in commands[0]
    assert "'--effective', '4'" in commands[0]
    monkeypatch.setattr(
        sys, "argv", ["colab_train.py", "--effective", "4", "--micro", "8"]
    )
    with pytest.raises(SystemExit):
        colab_train.launch()
    assert len(commands) == 1


@pytest.mark.parametrize("new", ["", "[?] extra", "[second] extra", "[first] changed"])
def test_retry_with_parallel_run(monkeypatch, new):
    observed = "[first] original | Hardware: A100 | Variant: GPU"
    later = observed + ("\n" + new + " | Hardware: A100 | Variant: GPU" if new else "")
    monkeypatch.setattr(colab_train.time, "sleep", Mock())
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(side_effect=[Mock(stdout=x, stderr="") for x in (observed, later)]),
    )
    run = Mock(side_effect=[failure(TIMEOUT), None])
    if new:
        with pytest.raises(RuntimeError, match="uncertain"):
            colab_train.allocate(run, "A100", 60, 2, peers=("first",))
        assert run.call_count == 1
    else:
        colab_train.allocate(run, "A100", 60, 2, peers=("first",))
        assert run.call_count == 2
