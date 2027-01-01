"""Pretrain a compound model from a Lakh cache. All losses are bits per note."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import compound_codec as codec
    from . import pretraining as pt
    from .compound_model import CompoundModel
    from .event_data import normalized_songs
    from .music_corpus import LAKH_SHA, tokenizer
else:
    import compound_codec as codec
    import pretraining as pt
    from compound_model import CompoundModel
    from event_data import normalized_songs
    from music_corpus import LAKH_SHA, tokenizer


class Windows:
    def __init__(self, songs, vocab, context):
        self.songs = songs
        self.vocab = vocab
        self.spans = pt.chunks([s[:, 0] for s in songs], vocab, context).spans

    def __len__(self):
        return len(self.spans)

    def __getitem__(self, index):
        idx, start, stop = self.spans[index]
        song = self.songs[idx]
        v = self.vocab
        rows = torch.full(
            (1 + stop - start + int(stop == len(song)), 6),
            v["PAD_None"],
            dtype=torch.int16,
        )
        rows[0, 0] = len(v) if start else v["BOS_None"]
        rows[1 : 1 + stop - start] = song[start:stop]
        if stop == len(song):
            rows[-1, 0] = v["EOS_None"]
        return rows


def load(cache, vocab, context, *, view="original", include_test=True):
    with np.load(cache, allow_pickle=False) as data:
        if (
            str(data["source"]) != LAKH_SHA
            or json.loads(str(data["vocab"])) != vocab
            or int(data["version"]) != codec.VERSION
        ):
            raise ValueError("Incompatible compound corpus")
        result = {}
        for key in ("train", "validation", "test"):
            if key == "test" and not include_test:
                continue
            rows = data[key]
            mask = codec.model_rows(rows, vocab)
            lengths = np.add.reduceat(
                mask, data[key + "_lengths"].cumsum() - data[key + "_lengths"]
            )
            songs = tuple(
                torch.from_numpy(song)
                for song in normalized_songs(rows[mask], lengths, vocab, view)
            )
            result[key] = Windows(songs, vocab, context)
        return result, str(data["source_sha256"])


def train(
    root,
    cache,
    *,
    context=8192,
    steps=11000,
    effective=4,
    micro=4,
    full_every=1000,
    save_every=250,
    seed=37,
    lr=3e-4,
    width=512,
    layers=8,
    form=True,
    stop_at=None,
    extend=False,
    view="original",
    test_at_end=True,
    device="cuda",
):
    if min(steps, effective, micro, save_every, full_every) < 1 or effective % micro:
        raise ValueError("Use positive counts and micro dividing effective")
    cuda = torch.device(device).type == "cuda"
    if cuda and not torch.cuda.is_bf16_supported():
        raise ValueError("Compound training requires BF16 support on GPU")
    root.mkdir(exist_ok=True, parents=True)
    vocab = tokenizer().vocab
    splits, digest = load(cache, vocab, context, view=view, include_test=test_at_end)
    rows, val = splits["train"], splits["validation"]
    pad = vocab["PAD_None"]
    torch.manual_seed(seed)
    spec = {
        "vocab": vocab,
        "context": context,
        "width": width,
        "layers": layers,
        "form": form,
    }
    run = {
        "digest": digest,
        "seed": seed,
        "steps": steps,
        "effective": effective,
        "lr": lr,
        "codec": codec.VERSION,
    }
    if view != "original":
        run["view"] = view
    model = CompoundModel(**spec).to(device)
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters | {len(rows)} training, {len(val)} validation, {len(splits.get('test', ()))} test windows | {run}"
    )
    opt = pt.adamw(model, lr, cuda)
    step, best, history = 0, math.inf, []
    saved, rotate = pt.resume_state(root)
    if extend and not saved:
        raise ValueError("Extension needs a completed pretraining checkpoint")
    if saved:
        previous = saved["run"]
        if extend and steps > previous["steps"] and saved["step"] == previous["steps"]:
            if previous.get("restart"):
                raise ValueError("Only one extension is supported")
            run["restart"] = previous["steps"]
            expected = {**previous, "steps": steps, "restart": previous["steps"]}
        else:
            expected = previous
            if "restart" in previous:
                run["restart"] = previous["restart"]
        if saved["spec"] != spec or expected != run:
            raise ValueError(
                "Choose a new directory for changed training settings or data"
            )
        model.load_state_dict(saved["model"])
        pt.restore_optimizer(opt, model, saved["optimizer"])
        step, best, history = saved["step"], saved["best"], saved["history"]
        del saved
        if not (root / "best.pt").exists():
            best = math.inf

    def report(**fields):
        line = json.dumps({"step": step, **fields}, allow_nan=False)
        with (root / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def forward(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            return model(x.to(device, dtype=torch.long, non_blocking=True))

    @torch.no_grad()
    def evaluate(split, indices):
        model.eval()
        total = torch.zeros((), device=device, dtype=torch.float64)
        notes = torch.zeros((), device=device, dtype=torch.long)
        for i in range(0, len(indices), micro):
            x, _ = pt.collate(split, indices[i : i + micro], micro, pad, cuda)[0]
            loss, count = forward(x)
            total += loss.double()
            notes += count
        model.train()
        score = (total / notes).item() / math.log(2)
        if not math.isfinite(score):
            raise FloatingPointError("Invalid validation loss")
        return score

    quick = random.Random(seed).sample(range(len(val)), min(128, len(val)))
    indices = pt.shuffled_indices(len(rows), seed, step * effective)
    warmup = min(300, max(1, steps // 10))
    schedule = (warmup, warmup, lr, steps)
    end = min(steps, stop_at or steps)
    started = time.monotonic()
    seen = 0
    for groups in pt.prefetched(rows, indices, end - step, effective, micro, pad, cuda):
        if "restart" in run:
            start = run["restart"]
            ramp = min(200, max(1, (steps - start) // 10))
            peak = lr / 3
            if step < start + ramp:
                rate = lr * 0.1 + (peak - lr * 0.1) * (step + 1 - start) / ramp
            else:
                rate = pt.rate_at(step + 1, peak, (0, start + ramp, peak, steps))
        else:
            rate = pt.rate_at(step + 1, lr, schedule)
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        notes = sum(int((x[..., 0] == vocab["MASK_None"]).sum()) for x, _ in groups)
        if not notes:
            raise ValueError("Update has no notes")
        total = 0
        for x, _ in groups:
            nll, _ = forward(x)
            loss = nll / notes
            loss.backward()
            total += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        step += 1
        seen += sum(n for _, n in groups)
        full = step % full_every == 0 or step == steps
        checkpoint = full or step % save_every == 0 or step == end
        if step == 1 or step % 25 == 0 or checkpoint:
            report(
                train_loss=total.item() / math.log(2),
                lr=rate,
                grad_norm=norm.item(),
                epoch=step * effective / len(rows),
                tokens_per_second=round(seen / (time.monotonic() - started)),
                peak_vram_mb=torch.cuda.max_memory_allocated() // 2**20 if cuda else 0,
            )
        if checkpoint:
            full = full or len(quick) == len(val)
            selected = range(len(val)) if full else quick
            score = evaluate(val, selected)
            history.append((step, score, full))
            report(validation_loss=score, validation_chunks=len(selected), full=full)
            state = {
                "spec": spec,
                "run": run,
                "step": step,
                "model": model.state_dict(),
            }
            if full and score < best:
                best = score
                pt.save_checkpoint(root, "best.pt", {**state, "full_loss": best})
            pt.save_checkpoint(
                root,
                "last.pt",
                {
                    **state,
                    "optimizer": opt.state_dict(),
                    "scaler": {},
                    "history": history,
                    "best": best,
                },
                rotate=rotate,
            )
            rotate = True
            print(f"Saved step {step}", flush=True)
            started = time.monotonic()
            seen = 0
    if step == steps and test_at_end:
        saved = pt.read_checkpoint(root / "best.pt")
        model.load_state_dict(saved["model"])
        test = splits["test"]
        report(
            test_loss=evaluate(test, range(len(test))),
            test_chunks=len(test),
            best_step=saved["step"],
        )
    return history


@torch.inference_mode()
def generate(
    root,
    seeds,
    device,
    max_steps=8192,
    top_p=1.0,
    destination=None,
    max_simultaneous=32,
):
    destination = destination or root
    destination.mkdir(exist_ok=True, parents=True)
    state = pt.read_checkpoint(root / "best.pt")
    tok = tokenizer()
    assert tok.vocab == state["spec"]["vocab"]
    model = CompoundModel(**state["spec"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    for seed in seeds:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            events = model.generate(
                min(max_steps, state["spec"]["context"]),
                seed,
                top_p=top_p,
                max_simultaneous=max_simultaneous,
            )
        eos = events[-1][0] == tok["EOS_None"]
        ids = codec.decode(events[1 : len(events) - int(eos)], tok.vocab)
        score = tok.decode(ids.tolist())
        if not score.note_num():
            raise ValueError(f"No notes for seed {seed}")
        path = destination / f"sample-{seed}.mid"
        score.dump_midi(path)
        row = {
            "top_p": top_p,
            "max_simultaneous": max_simultaneous,
            "seed": seed,
            "events": len(events),
            "eos": bool(eos),
            "notes": score.note_num(),
        }
        path.with_suffix(".json").write_text(json.dumps(row))
        print(f"Generated {path.name} {row}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/lakh.npz"))
    parser.add_argument("--steps", type=int, default=11000)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--full-every", type=int, default=1000)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--legacy-sampling", action="store_true")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--no-form", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42, 123])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not args.sample_only:
        cache = codec.build_cache(args.data, args.out / "compound.npz")
        train(
            args.out,
            cache,
            steps=args.steps,
            micro=args.micro,
            full_every=args.full_every,
            form=not args.no_form,
            extend=args.extend,
            device=args.device,
        )
    limit = None if args.legacy_sampling else 32
    generate(args.out, args.seeds, args.device, max_simultaneous=limit)
    generate(
        args.out,
        args.seeds,
        args.device,
        top_p=0.95,
        destination=args.out / "nucleus",
        max_simultaneous=limit,
    )
    print("Compound run complete", flush=True)


if __name__ == "__main__":
    main()
