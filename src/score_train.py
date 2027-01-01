"""Pretrain an unconditional model of complete scores, including their plans.

Primary losses are summed over the predicted fields and divided by the number of
sounding notes, including notes recovered from track references. There is no
free prompt or supplied plan. Test data are not loaded by the training loop.
"""

import argparse
import hashlib
import json
import math
import random
import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from . import classical, compound_codec
from . import outline as ol
from . import pretraining as pt
from . import score_arranger as sa
from . import score_augment as aug
from . import score_binding as sb
from . import score_codec as sc
from . import score_echo as se
from . import score_expansion as ex
from . import score_forecast as sf
from . import score_motif as sm
from . import score_onsets as so
from . import score_pointer as sp
from . import score_profile as sr
from . import score_reprise as rp
from . import score_vertical as sv
from .music_corpus import LAKH_SHA, tokenizer
from .score_model import ScoreModel


class Windows:
    def __init__(
        self,
        blocks,
        transpose=0,
        *,
        skip_silence=False,
        vertical=False,
        arranger=False,
        augment=None,
        history=None,
        motif_codec=None,
    ):
        self.items = []
        self.variants = {}
        self.edits = {}
        digest = hashlib.sha256()
        self.order_lengths = []
        self.empty = 0
        self.bounds = []
        self.notes = 0
        self.events = 0
        self.copied = 0
        self.motif_labels = []
        if motif_codec is not None and (augment or history or vertical or arranger):
            raise ValueError("Motif labels require unmodified score windows")
        if not 0 <= transpose <= 12:
            raise ValueError("Invalid transposition range")
        if arranger and (transpose or vertical or augment):
            raise ValueError("The arranger omits all notes")
        if history and (transpose or vertical or augment or arranger):
            raise ValueError("History expansion needs the plain score player")
        for data in blocks:
            raw = data[0] if augment or motif_codec is not None else data
            n = int(raw[:, sc.COUNT].sum())
            if not n:
                self.empty += 1
                # Extreme MIDI gaps can span over 250 consecutive bars.
                # Preserve rests inside musical windows, omit training on
                # windows that have no instrument and no sounding note.
                if skip_silence:
                    continue
            self.notes += n
            if motif_codec is not None:
                self.motif_labels.append(sm.labels(data[1], motif_codec, raw))
            self.copied += n - int((raw[:, sc.KIND] == sc.NOTE).sum())
            self.order_lengths.append(len(raw))
            if arranger:
                raw = sa.headers(raw, counts=True)
            self.events += len(raw) - 1
            low = high = 0
            if transpose:
                melodic = (raw[:, sc.KIND] == sc.NOTE) & (raw[:, sc.PROGRAM] != sc.DRUM)
                pitches = raw[melodic, sc.B]
                if len(pitches):
                    low = max(-transpose, 1 - int(pitches.min()))
                    high = min(transpose, sc.PITCHES - int(pitches.max()))
            self.bounds.append((low, high))
            if augment or history:
                # Choose an alternative *after* windowing and dropping silent
                # windows, so the baseline's shuffle, crops and shifts hold.
                idx = len(self.items)
                if history:
                    context, seed = history
                    alt, trace = ex.variant(raw, context, seed + idx)
                    raw = np.column_stack((raw, np.zeros(len(raw), dtype=raw.dtype)))
                else:
                    transform, context, seed = augment
                    alt, trace = transform.variant(raw, data[1], context, seed + idx)
                if alt is not None:
                    digest.update(idx.to_bytes(8, "little"))
                    digest.update(alt.astype("<i2", copy=False).tobytes())
                    self.edits[idx] = trace
                    if vertical:
                        alt = np.column_stack((alt, sv.encode(alt)))
                    self.variants[idx] = torch.from_numpy(alt)
            if vertical:
                raw = np.column_stack((raw, sv.encode(raw)))
            self.items.append(torch.from_numpy(raw))
        if not self.notes:
            raise ValueError("No notes in split")
        self.variants_sha = digest.hexdigest()

    def __len__(self):
        return len(self.items)

    def motif_target(self, key):
        # A global pitch shift preserves relative intervals and attack spacings.
        return self.motif_labels[key[0] if isinstance(key, tuple) else key]

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self.items[key]
        i, shift = key[:2]
        x = self.variants[i] if len(key) == 3 and key[2] else self.items[i]
        if not shift:
            return x
        x = x.clone()
        melodic = (x[:, sc.KIND] == sc.NOTE) & (x[:, sc.PROGRAM] != sc.DRUM)
        x[melodic, sc.B] += shift
        chord = (x[:, sc.KIND] == ol.OUTLINE) & (x[:, sc.B] != ol.NO_TONE)
        x[chord, sc.B] = ol.transpose(x[chord, sc.B], shift)
        if x.size(-1) > sc.COLUMNS:
            x[:, sc.COLUMNS :] = sv.rotate(x[:, sc.COLUMNS :], shift)
        return x

    def indices(self, seed, offset, micro):
        """Deterministic shuffling in short length buckets, with random microbatch order."""
        epoch, skip = divmod(offset, len(self))
        while True:
            rng = random.Random(seed + epoch)
            order = list(range(len(self)))
            rng.shuffle(order)
            groups = []
            bucket = 32 * micro
            for i in range(0, len(order), bucket):
                selected = sorted(
                    order[i : i + bucket], key=self.order_lengths.__getitem__
                )
                subset = [
                    selected[j : j + micro] for j in range(0, len(selected), micro)
                ]
                rng.shuffle(subset)
                groups.extend(subset)
            # Sample transformations even for the skipped rows on resume.
            for j, i in enumerate(idx for group in groups for idx in group):
                lo, hi = self.bounds[i]
                shift = rng.randint(lo, hi) if lo < hi else 0
                if j >= skip:
                    # The next visit always gets the other version. No new
                    # random draws, even on a mid-epoch resume.
                    if i in self.variants and (epoch + i + seed) % 2:
                        yield i, shift, True
                    else:
                        yield i, shift
            skip = 0
            epoch += 1


def load(
    cache,
    codec,
    context,
    *,
    splits=("train", "validation"),
    references=True,
    transpose=0,
    vertical=False,
    arranger=False,
    augment=(),
    expand_history=False,
    seed=37,
    supplement=None,
    motif=False,
):
    augment = aug.canonical(augment)
    if augment and (not references or arranger):
        raise ValueError("Augmentations require a player with references")
    if expand_history and (
        not references or codec.profile or isinstance(codec, ol.OutlineCodec)
    ):
        raise ValueError("History expansion needs plain scores with references")
    if vertical:
        sv.verify_vocabulary(codec)
    is_classical = classical.MARKER in codec.vocab
    if motif and not is_classical:
        raise ValueError("Motif labels require classical scores")
    if is_classical and supplement is not None:
        raise ValueError("Classical pretraining cannot mix in a MIDI supplement")
    with np.load(cache, allow_pickle=False) as data:
        if (
            str(data["source"]) != (classical.SOURCE if is_classical else LAKH_SHA)
            or json.loads(str(data["vocab"])) != codec.vocab
            or int(data["version"]) != compound_codec.VERSION
        ):
            raise ValueError("Incompatible compound corpus")
        result = {}
        for part in splits:
            songs = np.split(data[part], data[part + "_lengths"].cumsum()[:-1])
            count = len(songs)
            additional = None
            if part == "train" and supplement is not None:
                from . import score_supplement as extra

                base = str(data["source_sha256"])
                meta, _ = extra.metadata(supplement, base, codec.vocab)
                additional = {**meta, "file_sha256": extra.checksum(supplement)}
                count += meta["songs"]
                print("Additional training songs", meta["sources"], flush=True)
                songs = chain(songs, extra.packed_songs(supplement, base, codec.vocab))
            synth = augment and part == "train"
            windows = codec.sections if synth or motif else codec.windows
            blocks = (
                block
                for song in songs
                for block in windows(song, context, references=references)
            )
            corpus = Windows(
                blocks,
                transpose=transpose if part == "train" else 0,
                skip_silence=part == "train",
                vertical=vertical,
                arranger=arranger,
                augment=(aug.Augment(codec, augment), context, seed) if synth else None,
                history=(context, seed) if expand_history and part == "train" else None,
                motif_codec=codec if motif else None,
            )
            if motif:
                codes = torch.stack(corpus.motif_labels)[..., 1]
                print(
                    f"{part} motifs | {int((codes == 2).sum())} returns | {int((codes > 0).sum())} eligible bars",
                    flush=True,
                )
            corpus.supplement = additional
            print(
                f"{part} | {count} songs | {len(corpus)} windows ({corpus.empty} silent in corpus) | "
                f"{corpus.notes} notes ({corpus.copied} referenced) | {corpus.events} targets",
                flush=True,
            )
            result[part] = corpus
            del songs, blocks
        return result, str(data["source_sha256"])


@torch.inference_mode()
def evaluate(model, split, micro, device, indices=None, *, motif_stats=None):
    """Sum held-out codelengths by field and normalize once, including all headers."""
    cuda = torch.device(device).type == "cuda"
    training = model.training
    model.eval()
    if indices is None:
        indices = range(len(split))
    order = sorted(indices, key=lambda i: len(split[i]))
    # MPS cannot accumulate float64. Transfer the five totals, never the logits.
    reduction_device = "cpu" if torch.device(device).type == "mps" else device
    losses = torch.zeros(5, device=reduction_device, dtype=torch.float64)
    if motif_stats is not None:
        bar_loss = torch.zeros((), device=reduction_device, dtype=torch.float64)
        expected = torch.zeros_like(bar_loss)
        eligible = positives = 0
    notes = 0
    for i in range(0, len(order), micro):
        x, _, *side = pt.collate(
            split,
            order[i : i + micro],
            micro,
            sc.PAD,
            cuda,
            sidecar=split.motif_target if motif_stats is not None else None,
        )[0]
        notes += int(x[..., sc.COUNT].sum())
        rows = x.to(device, dtype=torch.long, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            h = model.hidden(rows[:, :-1])
            fields = torch.stack(list(model.losses(h, rows[:, 1:])))
            losses += fields.to(reduction_device).double()
            if motif_stats is not None:
                target = side[0].to(device, non_blocking=True)
                cost, logits = model.motif.costs(h, target)
                bar_loss += cost.to(reduction_device).double()
                predicted = logits.sigmoid().masked_fill(target[..., 1] == 0, 0).sum()
                expected += predicted.to(reduction_device).double()
                eligible += int((side[0][..., 1] != 0).sum())
                positives += int((side[0][..., 1] == 2).sum())
    model.train(training)
    if motif_stats is not None:
        motif_stats.update(
            validation_motif_bars=eligible, validation_motif_returns=positives
        )
        if eligible:
            motif_stats.update(
                validation_motif_loss=bar_loss.item() / eligible / math.log(2),
                validation_motif_rate=expected.item() / eligible,
            )
    if not notes:
        raise ValueError("No notes to evaluate")
    bpn = (losses / notes / math.log(2)).tolist()
    if not math.isfinite(sum(bpn)):
        raise FloatingPointError("Invalid validation loss")
    return sum(bpn), bpn, notes


def train(
    root,
    cache,
    *,
    device="cuda",
    context=8192,
    steps=11000,
    effective=8,
    micro=4,
    order_batch=None,
    lr=3e-4,
    width=512,
    layers=8,
    seed=37,
    transpose=0,
    form=True,
    parts=True,
    references=True,
    outline=False,
    rotary="token",
    backbone="llama",
    vertical=False,
    pointer=False,
    binding=False,
    echo=False,
    profile=False,
    onsets=False,
    reprise=False,
    forecast=False,
    motif_weight=0.0,
    passage=False,
    augment=(),
    expand_history=False,
    arranger=False,
    supplement=None,
    full_every=1000,
    save_every=250,
    stop_at=None,
):
    cuda = torch.device(device).type == "cuda"
    if (
        min(steps, effective, micro, full_every, save_every) < 1
        or effective % micro
        or not lr > 0
    ):
        raise ValueError("Invalid training schedule")
    if cuda and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 required")
    if order_batch is not None and order_batch < 1:
        raise ValueError("The group size for sample ordering must be positive")
    if pointer and not references:
        raise ValueError("The part pointer requires references")
    if (forecast or passage) and (
        (forecast and passage)
        or not (references and parts and form)
        or arranger
        or outline
        or vertical
        or pointer
        or profile
        or onsets
        or augment
        or transpose
        or reprise
        or expand_history
        or rotary != "token"
    ):
        raise ValueError(
            "Forecasts and passage cues each require ordinary scores with references"
        )
    if binding and not (outline and references):
        raise ValueError("Binding requires an outline and references")
    if profile and not references:
        raise ValueError("Reuse profiles require references")
    if echo and not outline:
        raise ValueError("Editable sources require a generated outline")
    if expand_history and (
        pointer or onsets or reprise or not parts or not form or rotary != "token"
    ):
        raise ValueError("History expansion needs the plain score player")
    if reprise and (
        not references
        or arranger
        or outline
        or vertical
        or pointer
        or profile
        or onsets
        or augment
        or transpose
        or rotary != "token"
    ):
        raise ValueError("Reprises require ordinary scores with references")
    if arranger and (
        not references
        or transpose
        or outline
        or vertical
        or pointer
        or profile
        or onsets
        or rotary != "token"
    ):
        raise ValueError("Train the arranger on plain Score headers with references")
    if arranger:
        parts = False
    root.mkdir(exist_ok=True, parents=True)
    with np.load(cache, allow_pickle=False) as corpus:
        is_classical = str(corpus["source"]) == classical.SOURCE
    if motif_weight:
        if not is_classical or not (references and parts and form) or pointer:
            raise ValueError("Use motif prediction with the classical Score player")
        sm.config(motif_weight)
    if is_classical and (
        outline
        or vertical
        or profile
        or augment
        or rotary != "token"
        or forecast
        or passage
        or arranger
        or onsets
        or reprise
        or expand_history
    ):
        raise ValueError("Choose the plain Score player for the classical vocabulary")
    vocab = classical.vocabulary() if is_classical else tokenizer().vocab
    codec_type = ol.OutlineCodec if outline else sc.ScoreCodec
    if passage:
        codec_type = sb.PassageCodec
    codec = (rp.RepriseCodec if reprise else codec_type)(vocab, profile=profile)
    splits, digest = load(
        cache,
        codec,
        context,
        references=references,
        transpose=transpose,
        vertical=vertical,
        arranger=arranger,
        augment=augment,
        expand_history=expand_history,
        seed=seed,
        supplement=supplement,
        motif=bool(motif_weight),
    )
    rows, val = splits["train"], splits["validation"]
    spec = {
        "meters": len(codec.meters) - 1,
        "width": width,
        "layers": layers,
        "context": context,
        "parts": parts and references,
        "form": form,
    }
    run = {
        "architecture": "score",
        "codec": sc.VERSION,
        "digest": digest,
        "seed": seed,
        "steps": steps,
        "effective": effective,
        "micro": micro,
        "lr": lr,
        "transpose": transpose,
        "references": references,
    }
    if is_classical:
        spec["positions"] = classical.POSITIONS
        run["corpus"] = classical.SOURCE
    # Preserve the exact specification of existing Llama checkpoints.
    if backbone != "llama":
        spec["backbone"] = backbone
        run["backbone"] = backbone
    if supplement is not None:
        # "digest" names the unmodified corpus with its validation partition.
        # Both identities must match exactly for optimizer resume.
        run["supplement"] = rows.supplement
    if order_batch is not None:
        run["order_batch"] = order_batch
    if expand_history:
        if not rows.variants:
            raise ValueError("No training window could be expanded")
        run["expansion"] = ex.schedule_stats(
            rows, rows.indices(seed, 0, order_batch or micro), steps * effective
        )
    if augment:
        if not rows.variants:
            raise ValueError("No training window could be augmented")
        schedule = rows.indices(seed, 0, order_batch or micro)
        run.update(
            augmentation=aug.VERSION,
            augment=list(aug.canonical(augment)),
            **aug.schedule_stats(rows, schedule, steps * effective),
        )
    if arranger:
        run.update(architecture="arranger", arranger=sa.VERSION)
    if outline:
        spec["outline"] = True
        run["outline"] = ol.VERSION
    if rotary != "token":
        spec["rotary"] = rotary
        run["rotary"] = rotary
    if vertical:
        spec["vertical"] = True
        run["vertical"] = sv.VERSION
    if pointer:
        spec["pointer"] = True
        run["pointer"] = sp.VERSION
    if binding:
        spec["binding"] = True
        run["binding"] = sb.VERSION
    if passage:
        spec["passage"] = True
        run.update(binding=sb.VERSION, passage=sb.PASSAGE_VERSION)
    if profile:
        spec["profile"] = True
        run["profile"] = sr.VERSION
    if echo:
        spec["echo"] = True
        run["echo"] = se.VERSION
    if onsets:
        spec["onsets"] = True
        run["onsets"] = so.VERSION
    if reprise:
        spec["reprise"] = True
        run["reprise"] = rp.VERSION
    if forecast:
        spec["forecast"] = True
        run["forecast"] = sf.config()
    if motif_weight:
        spec["motif"] = True
        run["motif"] = sm.config(motif_weight)
    torch.manual_seed(seed)
    model = ScoreModel(**spec).to(device)
    if onsets:
        model.onsets.prior.copy_(so.train_prior(rows.items))
    print(
        f"{sum(p.numel() for p in model.parameters()):,} parameters | {spec} | {run}",
        flush=True,
    )
    opt = pt.adamw(model, lr, cuda)
    step, best, history = 0, math.inf, []
    previous, rotate = pt.resume_state(root)
    if previous:
        if (
            previous["spec"] != spec
            or previous["run"] != run
            or previous["vocab"] != vocab
        ):
            raise ValueError("Incompatible score checkpoint or corpus")
        model.load_state_dict(previous["model"])
        pt.restore_optimizer(opt, model, previous["optimizer"])
        step, best, history = previous["step"], previous["best"], previous["history"]
        del previous
        if not (root / "best.pt").exists():
            best = math.inf

    def report(**fields):
        line = json.dumps({"step": step, **fields}, allow_nan=False)
        with (root / "metrics.jsonl").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    quick = random.Random(seed).sample(range(len(val)), min(128, len(val)))
    warmup = min(300, max(1, steps // 10))
    schedule = (warmup, warmup, lr, steps)
    # Preserve the sequence of examples when a larger model needs smaller
    # microbatches. Only collation and gradient accumulation use physical size.
    stream = rows.indices(seed, step * effective, order_batch or micro)
    end = min(steps, stop_at or steps)
    started = time.monotonic()
    seen = 0
    for groups in pt.prefetched(
        rows,
        stream,
        end - step,
        effective,
        micro,
        sc.PAD,
        cuda,
        sidecar=rows.motif_target if motif_weight else None,
    ):
        rate = pt.rate_at(step + 1, lr, schedule)
        for group in opt.param_groups:
            group["lr"] = rate
        opt.zero_grad(set_to_none=True)
        notes = sum(int(group[0][..., sc.COUNT].sum()) for group in groups)
        if not notes:
            raise ValueError("Training batch contains only rests")
        total = 0
        extra = 0
        if motif_weight:
            # Both denominators span the entire optimizer update. A short
            # microbatch (or one with no eligible bars) gets no extra weight.
            eligible = sum(int((group[2][..., 1] > 0).sum()) for group in groups)
        for x, n, *side in groups:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                batch = x.to(device, dtype=torch.long, non_blocking=True)
                if expand_history:
                    nll = ex.loss(model, batch)
                elif forecast:
                    hidden = model.hidden(batch[:, :-1])
                    nll = sum(model.losses(hidden, batch[:, 1:]))
                    aux = model.forecast(hidden, batch)
                elif motif_weight:
                    hidden = model.hidden(batch[:, :-1])
                    nll = sum(model.losses(hidden, batch[:, 1:]))
                    targets = side[0].to(device, non_blocking=True)
                    cost, _ = model.motif.costs(hidden, targets)
                    aux = motif_weight * cost / max(eligible, 1)
                else:
                    nll, _ = model(batch)
            loss = (nll + aux) / notes if forecast else nll / notes
            if motif_weight:
                loss = loss + aux
            loss.backward()
            if forecast or motif_weight:
                # The reported primary curve must remain comparable with Score.
                extra += aux.detach() / notes if forecast else aux.detach()
                total += nll.detach() / notes
            else:
                total += loss.detach()
            seen += n
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        step += 1
        full = step % full_every == 0 or step == steps
        save = full or step % save_every == 0 or step == end
        if step == 1 or step % 25 == 0 or save:
            report(
                train_loss=total.item() / math.log(2),
                **(
                    {
                        "forecast_loss": extra.item() / math.log(2),
                        "objective": (total + extra).item() / math.log(2),
                    }
                    if forecast
                    else {}
                ),
                **(
                    {
                        "motif_bars": eligible,
                        "motif_loss": extra.item() / motif_weight / math.log(2),
                        "objective": (total + extra).item() / math.log(2),
                    }
                    if motif_weight
                    else {}
                ),
                lr=rate,
                grad_norm=norm.item(),
                notes=notes,
                epoch=step * effective / len(rows),
                tokens_per_second=round(seen / (time.monotonic() - started)),
                peak_vram_mb=torch.cuda.max_memory_allocated() // 2**20 if cuda else 0,
            )
        if save:
            full = full or len(quick) == len(val)
            selected = range(len(val)) if full else quick
            diagnostics = {}
            score, fields, count = evaluate(
                model,
                val,
                micro,
                device,
                selected,
                motif_stats=diagnostics if motif_weight else None,
            )
            history.append((step, score, full))
            report(
                validation_loss=score,
                validation_chunks=len(selected),
                validation_notes=count,
                validation_fields=fields,
                full=full,
                **diagnostics,
            )
            state = {
                "spec": spec,
                "run": run,
                "vocab": vocab,
                "model": model.state_dict(),
                "step": step,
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
                    "best": best,
                    "history": history,
                },
                rotate=rotate,
            )
            rotate = True
            print(f"Saved step {step}", flush=True)
            started = time.monotonic()
            seen = 0
    if step == steps:
        saved = pt.read_checkpoint(root / "best.pt")
        print(
            f"Experiment complete {steps} | best {saved['step']} | full validation {saved['full_loss']:.6f}",
            flush=True,
        )
    return history


@torch.inference_mode()
def held_out_classical(root, cache, device, micro):
    """Run only after pretraining, on the validation-selected model."""
    path = root / "best.pt"
    saved = pt.read_checkpoint(path)
    if saved["run"].get("corpus") != classical.SOURCE:
        raise ValueError("This check requires a classical player")
    model = ScoreModel(**saved["spec"])
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    splits, digest = load(
        cache,
        sc.ScoreCodec(saved["vocab"]),
        model.context,
        splits=("test",),
        references=saved["run"]["references"],
        motif=model.motif is not None,
    )
    if digest != saved["run"]["digest"]:
        raise ValueError("Wrong corpus for held-out evaluation")
    stats = {}
    loss, fields, count = evaluate(
        model,
        splits["test"],
        micro,
        device,
        motif_stats=stats if model.motif is not None else None,
    )
    with path.open("rb") as f:
        weights = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            weights.update(chunk)
    return {
        "step": saved["step"],
        "weights": weights.hexdigest(),
        "corpus": digest,
        "bits_per_note": loss,
        "fields": fields,
        "notes": count,
        "windows": len(splits["test"]),
        **{name.removeprefix("validation_"): v for name, v in stats.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("compound"))
    parser.add_argument(
        "--classical-test",
        action="store_true",
        help="Evaluate the selected classical checkpoint after the full run",
    )
    parser.add_argument("--data", type=Path, default=Path("lakh.npz"))
    parser.add_argument(
        "--supplement",
        type=Path,
        help="Screened training-only REMI pack from experiments.more_music",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--steps", type=int, default=11000)
    parser.add_argument("--full-every", type=int, default=1000)
    parser.add_argument("--effective", type=int, default=8)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument(
        "--order-batch",
        type=int,
        help="Group size for reproducible length bucketing (defaults to --micro)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--backbone", choices=("llama", "qwen3"), default="llama")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--transpose", type=int, default=0)
    parser.add_argument(
        "--motif-weight",
        type=float,
        default=0.0,
        help="Classical only. Weight of return-onset BCE per eligible bar.",
    )
    parser.add_argument(
        "--augment",
        choices=aug.MODES,
        nargs="+",
        default=(),
        help="Transform alternate visits to eligible training windows",
    )
    parser.add_argument("--outline", action="store_true")
    parser.add_argument("--vertical", action="store_true")
    parser.add_argument("--pointer", action="store_true")
    parser.add_argument("--binding", action="store_true")
    parser.add_argument(
        "--passage",
        action="store_true",
        help="Predict a source for the next four bars from the current meter",
    )
    parser.add_argument("--echo", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--onsets", action="store_true")
    parser.add_argument("--reprise", action="store_true")
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="Add future bar prediction losses only during training",
    )
    parser.add_argument(
        "--expand-history",
        action="store_true",
        help="Spell out selected earlier parts on alternate visits, preserving targets",
    )
    parser.add_argument(
        "--arranger", action="store_true", help="Pretrain on structural decisions only"
    )
    parser.add_argument(
        "--rotary", choices=("token", "clock", "pitch"), default="token"
    )
    parser.add_argument("--form", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--references", action=argparse.BooleanOptionalAction, default=True
    )
    args = vars(parser.parse_args())
    check = args.pop("classical_test")
    root = args.pop("out")
    device = args["device"]
    print(
        f"Torch {torch.__version__} | {torch.cuda.get_device_name(0) if device == 'cuda' else device}",
        flush=True,
    )
    cache = compound_codec.build_cache(args.pop("data"), root / "compound.npz")
    train(root, cache, **args)
    if check:
        result = held_out_classical(root, cache, device, args["micro"])
        print(json.dumps({"classical_test": result}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
