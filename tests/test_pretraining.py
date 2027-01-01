"""Small CPU regressions for the Colab trainer."""

import json
from itertools import islice

import pytest
import torch

from src.music_corpus import tokenizer
from src.pretraining import (
    adamw,
    batch,
    chunks,
    model_for,
    precision,
    read_checkpoint,
    restore_optimizer,
    shuffled_indices,
    train,
)


@pytest.fixture
def case():
    tok = tokenizer()
    songs = {
        "train": [torch.arange(5, 5 + n) for n in (10, 26, 30, 12, 22, 18, 14)],
        "validation": [torch.arange(6, 23), torch.arange(5, 30)],
    }
    opts = {
        "width": 64,
        "layers": 1,
        "context": 32,
        "micro": 2,
        "effective": 4,
        "steps": 5,
        "save_every": 2,
        "device": "cpu",
    }
    return tok, songs, opts


def test_epochs_and_offsets():
    seq = list(islice(shuffled_indices(19, 42, 0), 57))
    for k in (0, 19, 38):
        assert sorted(seq[k : k + 19]) == list(range(19))
    for offset in (3, 19, 41):
        assert (
            list(islice(shuffled_indices(19, 42, offset), 57 - offset)) == seq[offset:]
        )


@pytest.mark.parametrize("damage", ["missing", "truncated", "intact"])
def test_resume_equivalent_to_uninterrupted(tmp_path, case, damage):
    tok, songs, opts = case
    a, b = tmp_path / "a", tmp_path / "b"
    train(a, tok, songs, **opts)
    train(b, tok, songs, stop_at=4, **opts)
    if damage == "missing":
        (b / "last.pt").unlink()
    if damage == "truncated":
        (b / "last.pt").write_bytes(b"interrupted")
    train(b, tok, songs, **opts)
    left, right = (read_checkpoint(p / "last.pt") for p in (a, b))
    assert left["history"] == right["history"]
    for k, v in left["model"].items():
        assert torch.equal(v, right["model"][k])
    assert read_checkpoint(b / "previous.pt")["step"] == 4


def test_protect_orphan_best_and_reject_data_change(tmp_path, case):
    tok, songs, opts = case
    train(tmp_path, tok, songs, stop_at=2, **opts)
    original = (tmp_path / "best.pt").read_bytes()
    songs["train"][0][0] = 42
    with pytest.raises(ValueError, match="dataset changed"):
        train(tmp_path, tok, songs, **opts)
    (tmp_path / "last.pt").unlink()
    with pytest.raises(RuntimeError, match="protected"):
        train(tmp_path, tok, songs, **opts)
    assert (tmp_path / "best.pt").read_bytes() == original


def test_quick_full_and_test(tmp_path, case):
    tok, songs, opts = case
    songs["validation"] = [torch.arange(5, 12)] * 257
    songs["test"] = [torch.arange(5, 19)]
    opts.update(
        steps=3, save_every=1, full_every=2, micro=4, gradient_checkpointing=True
    )
    train(tmp_path, tok, songs, stop_at=1, **opts)
    assert not (tmp_path / "best.pt").exists()
    train(tmp_path, tok, songs, **opts)
    events = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [e["validation_chunks"] for e in events if "validation_loss" in e] == [
        256,
        257,
        257,
    ]
    assert [e["step"] for e in events if "test_loss" in e] == [3]
    assert read_checkpoint(tmp_path / "best.pt")["step"] in (2, 3)
    assert {"grad_norm", "epoch", "tokens_per_second", "peak_vram_mb"} <= events[
        0
    ].keys()


@pytest.mark.parametrize("stop", [2, 5])
def test_extension_preserves_lr(tmp_path, case, stop):
    tok, songs, opts = case
    train(tmp_path, tok, songs, stop_at=stop, **opts)
    opts.update(steps=7)
    train(tmp_path, tok, songs, **opts)
    rates = [
        json.loads(line)["lr"]
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
        if '"lr"' in line
    ]
    assert rates == sorted(rates, reverse=True)
    assert rates[-1] == pytest.approx(3e-5)
    assert read_checkpoint(tmp_path / "last.pt")["step"] == 7


def test_precision_native_only(monkeypatch):
    def support(including_emulation=True):
        return including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", support)
    assert precision(True) == torch.float16
    assert precision(False) == torch.float32


def test_legacy_adamw_moments_and_decay(case):
    tok, songs, _ = case
    model = model_for(tok, 32, 64, 1)
    legacy = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model(**batch(songs["train"], 0, "cpu")).loss.backward()
    legacy.step()
    current = adamw(model, 3e-4, False)
    restore_optimizer(current, model, legacy.state_dict())
    for group in current.param_groups:
        for param in group["params"]:
            assert group["weight_decay"] == (0.1 if param.ndim >= 2 else 0)
            assert torch.equal(
                current.state[param]["exp_avg"], legacy.state[param]["exp_avg"]
            )


def test_lazy_chunks(case):
    tok, songs, _ = case
    rows = chunks(songs["train"], tok, 32)
    songs["train"][0][0] = 19
    assert rows[0][1].item() == 19


def test_recover_damaged_best(case, tmp_path):
    tok, songs, opts = case
    train(tmp_path, tok, songs, stop_at=2, **opts)
    (tmp_path / "best.pt").write_bytes(b"partial")
    train(tmp_path, tok, songs, **opts)
    assert (tmp_path / "damaged-best.pt").read_bytes() == b"partial"
    assert read_checkpoint(tmp_path / "best.pt")["full_loss"] > 0


def test_prefetch_and_padding_order(case, monkeypatch):
    from src.pretraining import prefetched

    tok, songs, _ = case
    rows = chunks(songs["train"], tok, 32)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)

    def collect(cuda):
        return [
            [(ids.tolist(), count) for ids, count in batch]
            for batch in prefetched(
                rows, shuffled_indices(len(rows), 42, 11), 5, 4, 2, 0, cuda
            )
        ]

    assert collect(True) == collect(False)
