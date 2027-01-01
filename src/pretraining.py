"""Single-device autoregressive pretraining, shared by local Python and Colab."""

import hashlib
import json
import math
import pickle
import random
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from zipfile import BadZipFile, ZipFile

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaConfig, LlamaForCausalLM


def model_for(tok, context, width=512, layers=8):
    config = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=width,
        intermediate_size=width * 3,
        num_hidden_layers=layers,
        num_attention_heads=width // 64,
        max_position_embeddings=context,
        pad_token_id=tok["PAD_None"],
        bos_token_id=tok["BOS_None"],
        eos_token_id=tok["EOS_None"],
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    return LlamaForCausalLM(config)


class Chunks:
    """Index the original song tensors. Materialize BOS/EOS only on access."""

    def __init__(self, songs, tok, context):
        self.songs = songs
        self.bos = tok["BOS_None"]
        self.eos = tok["EOS_None"]
        self.spans = []
        if context < 8:
            raise ValueError("Context must be at least eight tokens")
        for idx, song in enumerate(songs):
            bars = (song == tok["Bar_None"]).nonzero().flatten().tolist()
            start = 0
            while start < len(song):
                stop = min(start + context - 2, len(song))
                if stop < len(song):
                    k = bisect_right(bars, stop) - 1
                    if k >= 0 and bars[k] > start:
                        stop = bars[k]
                self.spans.append((idx, start, stop))
                start = stop
        if not self.spans:
            raise ValueError("Empty split")

    def __len__(self):
        return len(self.spans)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        idx, start, stop = self.spans[index]
        song = self.songs[idx]
        result = torch.empty(
            1 + stop - start + int(stop == len(song)), dtype=torch.long
        )
        result[0] = self.bos
        result[1 : 1 + stop - start] = song[start:stop]
        if stop == len(song):
            result[-1] = self.eos
        return result


def chunks(songs, tok, context):
    return Chunks(songs, tok, context)


def shuffled_indices(size, seed, offset):
    """Derive the next chunk from committed updates, independent of prefetch."""
    epoch, start = divmod(offset, size)
    while True:
        order = list(range(size))
        random.Random(seed + epoch).shuffle(order)
        yield from order[start:]
        epoch += 1
        start = 0


def inputs(padded, pad, device):
    ids = padded.to(device, dtype=torch.long, non_blocking=True)
    return {"input_ids": ids, "labels": ids.masked_fill(ids == pad, -100)}


def batch(rows, pad, device):
    return inputs(pad_sequence(rows, batch_first=True, padding_value=pad), pad, device)


def collate(rows, indices, micro, pad, pin, *, sidecar=None):
    """Keep optional supervision aligned through length sorting and microbatching."""
    sample = sorted(((i, rows[i]) for i in indices), key=lambda pair: len(pair[1]))
    groups = []
    for i in range(0, len(sample), micro):
        keys, group = zip(*sample[i : i + micro], strict=True)
        padded = pad_sequence(group, batch_first=True, padding_value=pad)
        item = (padded.pin_memory() if pin else padded, sum(len(x) - 1 for x in group))
        if sidecar is not None:
            labels = torch.stack([sidecar(key) for key in keys])
            item += (labels.pin_memory() if pin else labels,)
        groups.append(item)
    return groups


def prefetched(rows, indices, batches, effective, micro, pad, cuda, *, sidecar=None):
    # The worker prepares only one future update. No extra corpus copies or
    # sampler state are needed when resuming from the last successful step.
    def prepare():
        return collate(
            rows,
            [next(indices) for _ in range(effective)],
            micro,
            pad,
            cuda,
            sidecar=sidecar,
        )

    if not cuda:
        for _ in range(batches):
            yield prepare()
        return
    if batches <= 0:
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare)
        for i in range(batches):
            groups = future.result()
            if i + 1 < batches:
                future = pool.submit(prepare)
            yield groups


def adamw(model, lr, cuda):
    decay, no_decay = [], []
    for param in model.parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=cuda,
    )


def restore_optimizer(optimizer, model, state):
    groups = state["param_groups"]
    if len(groups) == 1:
        # The original trainer stored all parameters in model order.
        old_ids = {
            id(p): i
            for p, i in zip(model.parameters(), groups[0]["params"], strict=True)
        }
        groups = [
            {**groups[0], "params": [old_ids[id(p)] for p in g["params"]]}
            for g in optimizer.param_groups
        ]
    for saved, current in zip(groups, optimizer.param_groups, strict=True):
        saved.update(weight_decay=current["weight_decay"], fused=current["fused"])
    optimizer.load_state_dict({**state, "param_groups": groups})


def verify(path):
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt checkpoint {path}")


def read_checkpoint(path):
    verify(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(root, name, state, *, rotate=False):
    target = root / name
    tmp = target.with_suffix(".tmp")
    torch.save(state, tmp)
    verify(tmp)
    if rotate and target.exists():
        target.replace(root / "previous.pt")
    tmp.replace(target)


def sampling_state(root):
    if (root / "best.pt").exists():
        return read_checkpoint(root / "best.pt")
    state, _ = resume_state(root)
    if state is None:
        raise FileNotFoundError(f"No weights found in {root}")
    return state


def resume_state(root):
    for name in ("last.pt", "previous.pt"):
        path = root / name
        if not path.exists():
            continue
        try:
            state = read_checkpoint(path)
            required = {
                "spec",
                "model",
                "optimizer",
                "step",
                "scaler",
                "history",
                "best",
            }
            if not isinstance(state, dict) or not required.issubset(state):
                raise ValueError("Incomplete checkpoint")
        except (
            BadZipFile,
            RuntimeError,
            ValueError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            print(f"Skipping unreadable {name}: {exc}")
            continue
        print(f"Resuming {name} at step {state['step']}")
        return state, name == "last.pt"
    if any(
        (root / name).exists()
        for name in (
            "best.pt",
            "last.pt",
            "previous.pt",
            "legacy-best.pt",
            "damaged-best.pt",
        )
    ):
        raise RuntimeError(
            "No complete resume checkpoint. Existing run protected. Restore last.pt or use a new run."
        )
    return None, False


def rate_at(step, lr, schedule):
    warmup, start, peak, end = schedule
    if step <= warmup:
        return lr * step / warmup
    progress = (step - start) / max(1, end - start)
    floor = lr * 0.1
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def dataset_id(songs):
    digest = hashlib.sha256()
    for part in ("train", "validation"):
        digest.update(part.encode())
        for song in songs[part]:
            digest.update(len(song).to_bytes(8, "little"))
            digest.update(song.numpy())
    return digest.hexdigest()


def precision(cuda):
    if not cuda:
        return torch.float32
    return (
        torch.bfloat16
        if torch.cuda.is_bf16_supported(including_emulation=False)
        else torch.float16
    )


def train(
    root,
    tok,
    songs,
    *,
    context=2048,
    steps=3000,
    save_every=250,
    full_every=2500,
    micro=2,
    effective=16,
    lr=3e-4,
    width=512,
    layers=8,
    seed=42,
    device=None,
    stop_at=None,
    corpus=None,
    compile_model=False,
    gradient_checkpointing=False,
):
    if (
        min(micro, effective, steps, save_every, full_every) < 1
        or effective % micro
        or context < 8
    ):
        raise ValueError(
            "Use positive intervals and a microbatch dividing the effective batch."
        )
    if stop_at is not None and stop_at < 1:
        raise ValueError("stop_at must be positive")
    root.mkdir(exist_ok=True, parents=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    dtype = precision(cuda)
    torch.manual_seed(seed)
    spec = {
        "context": context,
        "width": width,
        "layers": layers,
        "vocab": tok.vocab,
        "steps": steps,
        "effective": effective,
        "lr": lr,
        "seed": seed,
    }
    if corpus:
        spec["corpus"] = corpus
    state, rotate = resume_state(root)
    fingerprint = dataset_id(songs)
    model = model_for(tok, context, width, layers).to(device)
    pad = tok["PAD_None"]
    optimizer = adamw(model, lr, cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    step = 0
    history = []
    warmup = max(1, min(500, steps // 10))
    schedule = (warmup, warmup, lr, steps)
    best = float("inf")
    if state:
        old = state["spec"]
        if (
            spec != {**old, "steps": steps}
            or steps < old["steps"]
            or state.get("dataset", fingerprint) != fingerprint
        ):
            raise ValueError(
                "Run settings or dataset changed. Only increasing --steps is supported."
            )
        model.load_state_dict(state["model"])
        restore_optimizer(optimizer, model, state["optimizer"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        step, history = state["step"], state["history"]
        warmup = max(1, min(500, old["steps"] // 10))
        schedule = state.get("schedule", (warmup, warmup, lr, old["steps"]))
        if steps > old["steps"]:
            warmup = schedule[0]
            start = max(warmup, step)
            schedule = (warmup, start, rate_at(start, lr, schedule), steps)
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
            if cuda and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
        else:
            print(
                "Migrating legacy sampler to shuffled epochs at the saved update offset."
            )
        del state
        if (root / "best.pt").exists():
            try:
                verify(root / "best.pt")
            except (BadZipFile, ValueError, EOFError):
                print("Damaged best.pt archived. Re-evaluating the recovered weights.")
                (root / "best.pt").replace(root / "damaged-best.pt")
        if (root / "best.pt").exists():
            saved = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
            if {**saved["spec"], "steps": steps} != spec or saved.get(
                "dataset", fingerprint
            ) != fingerprint:
                raise ValueError("Best checkpoint belongs to a different run")
            if "full_loss" in saved:
                best = saved["full_loss"]
            else:
                print("Keeping the original quick-validation best in legacy-best.pt")
                (root / "best.pt").replace(root / "legacy-best.pt")
            del saved
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    forward = torch.compile(model, dynamic=True) if compile_model else model
    rows = chunks(songs["train"], tok, context)
    val = chunks(songs["validation"], tok, context)
    quick = random.Random(seed).sample(range(len(val)), min(256, len(val)))
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters | {device} | {dtype} | "
        f"{len(rows)} training, {len(val)} validation chunks"
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def report(**metrics):
        entry = {"step": step, **metrics}
        print(json.dumps(entry), flush=True)
        with (root / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(entry) + "\n")

    def loss(padded):
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=cuda):
            return forward(**inputs(padded, pad, device), use_cache=False).loss

    @torch.no_grad()
    def evaluate(split, indices):
        model.eval()
        total = torch.zeros((), device=device, dtype=torch.float64)
        count = 0
        for i in range(0, len(indices), micro):
            group = indices[i : i + micro]
            padded, n = collate(split, group, micro, pad, cuda)[0]
            total += loss(padded).double() * n
            count += n
        model.train()
        score = total.item() / count
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite evaluation loss")
        return score

    if (root / "damaged-best.pt").exists() and not (root / "best.pt").exists() and step:
        best = evaluate(val, range(len(val)))
        save_checkpoint(
            root,
            "best.pt",
            {
                "model": model.state_dict(),
                "spec": spec,
                "step": step,
                "dataset": fingerprint,
                "full_loss": best,
            },
        )
    end = min(steps, stop_at or steps)
    indices = shuffled_indices(len(rows), seed, step * effective)
    started = time.monotonic()
    tokens = 0
    for groups in prefetched(rows, indices, end - step, effective, micro, pad, cuda):
        rate = rate_at(step + 1, lr, schedule)
        for param_group in optimizer.param_groups:
            param_group["lr"] = rate
        count = sum(n for _, n in groups)
        while True:
            optimizer.zero_grad(set_to_none=True)
            total = 0
            for padded, n in groups:
                weighted = loss(padded) * (n / count)
                scaler.scale(weighted).backward()
                total += weighted.detach()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
            )
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
            if scaler.get_scale() < 1e-6:
                raise FloatingPointError("Repeated FP16 overflow")
        step += 1
        tokens += count
        full = step % full_every == 0 or step == steps
        checkpoint = full or step % save_every == 0 or step == end
        if step == 1 or step % 25 == 0 or checkpoint:
            report(
                train_loss=total.item(),
                lr=rate,
                grad_norm=norm.item(),
                tokens_per_second=round(tokens / (time.monotonic() - started)),
                epoch=step * effective / len(rows),
                peak_vram_mb=torch.cuda.max_memory_allocated(device) // 2**20
                if cuda
                else 0,
            )
        if checkpoint:
            full = full or len(quick) == len(val)
            selected = range(len(val)) if full else quick
            score = evaluate(val, selected)
            history.append((step, total.item(), score))
            report(
                validation_loss=score,
                validation_chunks=len(selected),
                full=full,
                perplexity=math.exp(min(score, 700)),
            )
            base = {
                "model": model.state_dict(),
                "spec": spec,
                "step": step,
                "dataset": fingerprint,
            }
            if full and score < best:
                best = score
                save_checkpoint(root, "best.pt", {**base, "full_loss": score})
            save_checkpoint(
                root,
                "last.pt",
                {
                    **base,
                    "best": best,
                    "history": history,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "schedule": schedule,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
                },
                rotate=rotate,
            )
            rotate = True
            started = time.monotonic()
            tokens = 0
    # A completed legacy run or a lost best file has no comparable full score.
    if step == steps and not (root / "best.pt").exists():
        score = evaluate(val, range(len(val)))
        report(
            validation_loss=score,
            validation_chunks=len(val),
            full=True,
            perplexity=math.exp(min(score, 700)),
        )
        save_checkpoint(
            root,
            "best.pt",
            {
                "model": model.state_dict(),
                "spec": spec,
                "step": step,
                "dataset": fingerprint,
                "full_loss": score,
            },
        )
    if step == steps and "test" in songs:
        saved = read_checkpoint(root / "best.pt")
        model.load_state_dict(saved["model"])
        test = chunks(songs["test"], tok, context)
        report(
            test_loss=evaluate(test, range(len(test))),
            test_chunks=len(test),
            best_step=saved["step"],
        )
    return history
