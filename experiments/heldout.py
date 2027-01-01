"""Score selected checkpoints song by song, with an independent overlap audit.

The default evaluates validation only. The final CLI job explicitly requests
the test split after checkpoint selection. Loss includes headers, all control
decisions, and references. The denominator counts the expanded notes.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.colab import sha
from experiments.overlap import compare, query, training_index
from src import compound_codec
from src import outline as ol
from src import score_arranger as sa
from src import score_binding as sb
from src import score_codec as sc
from src import score_echo as se
from src import score_forecast as sf
from src import score_onsets as so
from src import score_pointer as sp
from src import score_profile as sr
from src import score_reprise as rp
from src import score_vertical as sv
from src.compound_model import CompoundModel
from src.compound_train import Windows
from src.event_data import normalize
from src.music_corpus import LAKH_SHA
from src.pretraining import read_checkpoint
from src.score_model import ScoreModel


def heldout_songs(cache, split, index):
    if split not in ("validation", "test"):
        raise ValueError("Choose validation or test")
    train, lengths, vocab = training_index(cache, index)
    with np.load(cache, allow_pickle=False) as data:
        if (
            str(data["source"]) != LAKH_SHA
            or int(data["version"]) != compound_codec.VERSION
        ):
            raise ValueError("Incompatible corpus")
        digest = str(data["source_sha256"])
        songs = np.split(data[split], data[split + "_lengths"].cumsum()[:-1])
    windows = query(enumerate(songs), vocab, 8)
    overlap = compare(train, lengths, {split: windows}, 8)[split]
    excluded = [i for i, v in overlap["records"].items() if v["matches"]]
    return vocab, digest, songs, excluded


def reference_rows(songs, vocab, context, view):
    body = [
        torch.from_numpy(normalize(x[compound_codec.model_rows(x, vocab)], vocab, view))
        for x in songs
    ]
    windows = Windows(body, vocab, context)
    return [(span[0], windows[i]) for i, span in enumerate(windows.spans)]


def score_rows(
    songs,
    vocab,
    context,
    references,
    *,
    outline=False,
    profile=False,
    reprise=False,
    passage=False,
):
    codec_type = ol.OutlineCodec if outline else sc.ScoreCodec
    if passage:
        codec_type = sb.PassageCodec
    codec = (rp.RepriseCodec if reprise else codec_type)(vocab, profile=profile)
    return [
        (i, torch.from_numpy(w))
        for i, x in enumerate(songs)
        for w in codec.windows(x, context, references=references)
    ]


def event_roles(scores, kind):
    """Split the event into a binary stopping decision and a header identity."""
    note = scores[..., sc.NOTE].float()
    other = scores.float().clone()
    other[..., sc.NOTE] = -torch.inf
    gate = torch.stack((torch.logsumexp(other, -1), note), dim=-1)
    binary = F.cross_entropy(
        gate.flatten(0, 1),
        (kind == sc.NOTE).long().masked_fill(kind == sc.PAD, -1).flatten(),
        ignore_index=-1,
        reduction="none",
    )
    choice = F.cross_entropy(
        other.flatten(0, 1),
        kind.masked_fill(kind == sc.NOTE, sc.PAD).flatten(),
        ignore_index=sc.PAD,
        reduction="none",
    )
    return binary.view_as(kind), choice.view_as(kind)


def pitch_and_reuse(targets, bits, *, passage=False):
    """Split the overloaded B field into musically different decisions."""
    kind, b, pg = (targets[..., i] for i in (sc.KIND, sc.B, sc.PROGRAM))
    note = kind == sc.NOTE
    track = kind == sc.TRACK
    drum = pg == sc.DRUM
    masks = {
        "pitch": note & ~drum,
        "drum": note & drum,
        "new_part": track & ~drum & (b == sc.NEW),
        "recent_part": track & ~drum & (b > sc.NEW) & (b < sc.NEW + 8),
        "distant_part": track & ~drum & (b >= sc.NEW + 8),
        "drum_part": track & drum,
        "harmony": kind == ol.OUTLINE,
        "profile": (kind == sc.PLAN) & (b != 0),
    }
    if passage:
        masks["passage"] = (kind == sc.BAR) & (b != 0)
    active = torch.stack(tuple(masks.values()), dim=1)
    return tuple(masks), torch.stack(
        ((active * bits[:, None]).sum(-1), active.sum(-1)), -1
    )


def field_nll(model, x, score, *, by_event=False, by_role=False):
    if by_role and not (by_event and score):
        raise ValueError("Role accounting requires a score with event costs")
    targets = x[:, 1:]
    inputs = x[:, :-1]
    if score:
        hidden = model.hidden(inputs)
        logits = (
            model.outputs(hidden, targets)
            if getattr(model, "onsets", None)
            else ((y, None) for y in model.logits(hidden, targets))
        )
        notes = targets[..., sc.COUNT].sum(-1)
    else:
        emb = model._embed(inputs)
        if model.form:
            emb = model.form(emb, inputs[..., 0])
        hidden = model.backbone(inputs_embeds=emb, use_cache=False).last_hidden_state
        raw = (model.event_head(hidden), *model._note_logits(hidden, targets))
        logits = ((y, None) for y in raw)
        notes = (targets[..., 0] == model.note).sum(-1)
    values = []
    events = (
        torch.zeros_like(targets[..., 0], dtype=torch.float32) if by_event else None
    )
    for i, (y, extra) in enumerate(logits):
        if score:
            truth = targets[..., i] if i == 0 else targets[..., i] - 1
            ignore = 0 if i == 0 else -1
        else:
            truth = model.labels[i, targets[..., i]]
            ignore = -100
        losses = F.cross_entropy(
            y.flatten(0, 1), truth.flatten(), ignore_index=ignore, reduction="none"
        )
        if extra is not None:
            losses = losses + extra.flatten()
        values.append(losses.view_as(truth).sum(-1))
        if by_role:
            if not i:
                written = truth == sc.NOTE
                player, arranger = event_roles(y, truth)
            else:
                player += losses.view_as(truth) * written
                arranger += losses.view_as(truth) * ~written
                if i == sc.B:
                    decisions = pitch_and_reuse(
                        targets,
                        losses.view_as(truth) / math.log(2),
                        passage=getattr(model, "passage", False),
                    )
        if by_event:
            events += losses.view_as(truth)
    bits = torch.stack(values, dim=-1) / math.log(2)
    if by_role:
        roles = torch.stack([player.sum(-1), arranger.sum(-1)], -1) / math.log(2)
        return bits, notes, events / math.log(2), roles, decisions
    if by_event:
        return bits, notes, events / math.log(2)
    return bits, notes


def event_cost(target, losses):
    """Partition loss without treating repeated notes as free observations."""
    kind = target[..., sc.KIND]
    track = kind == sc.TRACK
    copied = target[..., sc.B] > sc.NEW
    categories = {
        "plan": (kind == sc.PLAN) | (kind == sc.DECLARE),
        "outline": kind == ol.OUTLINE,
        "meter": kind == sc.BAR,
        "start_part": track & ~copied,
        "reference": track & copied,
        "note": kind == sc.NOTE,
        "end": (kind == sc.EOS) | (kind == sc.MORE),
    }
    return tuple(categories), torch.stack(
        [(losses * v).sum(-1) for v in categories.values()], dim=-1
    )


def aggregate(fields, notes, selected):
    idx = np.asarray(selected, dtype=int)
    count = int(notes[idx].sum())
    if not count:
        raise ValueError("No notes for this cohort")
    totals = fields[idx].sum(0) / count
    return {
        "songs": len(idx),
        "notes": count,
        "bpn": float(totals.sum()),
        "fields": totals.tolist(),
    }


@torch.inference_mode()
def measure(
    model, blocks, n_songs, *, score, excluded, device="cpu", micro=2, fp32=False
):
    if micro < 1:
        raise ValueError("Use a positive evaluation batch size")
    model.to(device).eval()
    cuda = torch.device(device).type == "cuda"
    blocks = sorted(blocks, key=lambda t: len(t[1]))
    fields = np.zeros((n_songs, 5 if score else 6))
    kinds = decisions = None
    roles = np.zeros((n_songs, 2)) if score else None
    counts = np.zeros(n_songs, dtype=np.int64)
    for start in range(0, len(blocks), micro):
        part = blocks[start : start + micro]
        x = pad_sequence([w for _, w in part], batch_first=True, padding_value=0)
        x = x.to(device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and not fp32):
            if score:
                losses, notes, events, terms, (choices, decision) = field_nll(
                    model, x, score, by_event=True, by_role=True
                )
                if decisions is None:
                    decisions = np.zeros((n_songs, len(choices), 2))
                for (i, _), v in zip(part, decision.cpu().numpy(), strict=True):
                    decisions[i] += v
                for (i, _), v in zip(part, terms.cpu().numpy(), strict=True):
                    roles[i] += v
                labels, breakdown = event_cost(x[:, 1:], events)
                if kinds is None:
                    kinds = np.zeros((n_songs, len(labels)))
                for (i, _), v in zip(part, breakdown.cpu().numpy(), strict=True):
                    kinds[i] += v
            else:
                losses, notes = field_nll(model, x, score)
        for (i, _), fields_i, n in zip(
            part, losses.cpu().numpy(), notes.cpu().tolist()
        ):
            fields[i] += fields_i
            counts[i] += n
        if start % 100 == 0:
            print(
                "Scored",
                min(start + micro, len(blocks)),
                "of",
                len(blocks),
                "windows",
                flush=True,
            )
    if (counts <= 0).any() or not np.isfinite(fields).all():
        raise ValueError("Invalid held-out accounting")
    strict = sorted(set(range(n_songs)) - set(excluded))
    result = {
        "all": aggregate(fields, counts, range(n_songs)),
        "no_exact_overlap": aggregate(fields, counts, strict),
        "excluded": aggregate(fields, counts, excluded) if excluded else None,
        "per_song": {"bits": fields.sum(1).tolist(), "notes": counts.tolist()},
    }
    if kinds is not None:
        np.testing.assert_allclose(kinds.sum(1), fields.sum(1), rtol=2e-5, atol=1e-4)
        np.testing.assert_allclose(roles.sum(1), fields.sum(1), rtol=2e-5, atol=1e-4)
        np.testing.assert_allclose(
            decisions[:, :, 0].sum(1), fields[:, sc.B], rtol=2e-5, atol=1e-4
        )
        result["per_song"]["roles"] = roles.tolist()
        result["per_song"]["decisions"] = {
            name: decisions[:, k].tolist() for k, name in enumerate(choices)
        }
        for key, ids in (
            ("all", range(n_songs)),
            ("no_exact_overlap", strict),
            ("excluded", excluded),
        ):
            if ids:
                result[key]["decisions"] = {
                    name: {
                        "n": int(n),
                        "bits_each": float(total / n),
                        "bpn": float(total / counts[list(ids)].sum()),
                    }
                    for name, (total, n) in zip(
                        choices, decisions[list(ids)].sum(0), strict=True
                    )
                    if n
                }
                cost = aggregate(kinds, counts, ids)
                result[key]["by_event"] = dict(zip(labels, cost["fields"], strict=True))
                result[key]["by_role"] = dict(
                    zip(
                        ("player", "arranger"),
                        aggregate(roles, counts, ids)["fields"],
                        strict=True,
                    )
                )
    return result


def evaluate(path, material, device, *, micro=2, clean_baseline=False, fp32=False):
    vocab, digest, songs, excluded = material
    weights = sha(path)
    state = read_checkpoint(path)
    run = state["run"]
    arranger = run.get("architecture") == "arranger"
    score = run.get("architecture") == "score" or arranger
    if (
        run["digest"] != digest
        or (state["vocab"] if score else state["spec"]["vocab"]) != vocab
    ):
        raise ValueError("The checkpoint and held-out data do not match")
    if score:
        if run["codec"] != sc.VERSION:
            raise ValueError("Score representation changed")
        model = ScoreModel(**state["spec"])
        if run.get("outline") != (ol.VERSION if model.outline else None):
            raise ValueError("Incompatible outline representation")
        if run.get("pointer") != (sp.VERSION if model.pointer else None):
            raise ValueError("Incompatible part pointer")
        if run.get("binding") != (sb.VERSION if model.binding else None):
            raise ValueError("Incompatible outline binding")
        if run.get("echo") != (se.VERSION if model.echo else None):
            raise ValueError("Incompatible editable source mechanism")
        if run.get("profile") != (sr.VERSION if model.profile else None):
            raise ValueError("Incompatible reuse profile")
        if run.get("onsets") != (so.VERSION if model.onsets else None):
            raise ValueError("Incompatible onset counts")
        if run.get("reprise") != (rp.VERSION if model.reprise else None):
            raise ValueError("Incompatible reprise representation")
        if run.get("forecast") != (sf.config() if model.forecast else None):
            raise ValueError("Incompatible bar forecasts")
        if run.get("passage") != (sb.PASSAGE_VERSION if model.passage else None):
            raise ValueError("Incompatible passage cues")
        if run.get("vertical") != (sv.VERSION if model.vertical else None):
            raise ValueError("Incompatible vertical pitch context")
        blocks = score_rows(
            songs,
            vocab,
            model.context,
            run["references"],
            outline=bool(model.outline),
            profile=bool(model.profile),
            reprise=bool(model.reprise),
            passage=model.passage,
        )
        names = [
            "event",
            "plan_program_or_position",
            "lag_or_pitch",
            "velocity",
            "duration",
        ]
        view = "score"
        if arranger:
            if run.get("arranger") != sa.VERSION or model.parts:
                raise ValueError("Incompatible arrangement checkpoint")
            blocks = [
                (i, torch.from_numpy(sa.headers(x.numpy(), counts=True)))
                for i, x in blocks
            ]
            view = "headers_only"
        if model.outline:
            names = [
                "event",
                "program_position_or_bar_lag",
                "part_lag_pitch_or_harmony",
                "velocity_or_instruments",
                "duration_or_density",
            ]
            view = "outline"
        if model.profile:
            names[2] += "_or_profile"
        if model.passage:
            names[2] += "_or_passage"
        if model.onsets:
            names[1] += "_and_onset_size"
        if model.reprise:
            names[3] += "_or_reprise"
    else:
        model = CompoundModel(**state["spec"])
        view = run.get("view", "original")
        if clean_baseline and view == "original":
            view = "unique"
        blocks = reference_rows(songs, vocab, model.context, view)
        names = ["event", "position", "program", "pitch", "velocity", "duration"]
    model.load_state_dict(state["model"])
    res = measure(
        model,
        blocks,
        len(songs),
        score=score,
        excluded=excluded,
        device=device,
        micro=micro,
        fp32=fp32,
    )
    res.update(
        weights_sha256=weights,
        context=model.context,
        view=view,
        fields=names,
        step=state["step"],
        training_run=run,
    )
    print(
        "Selected",
        state["step"],
        view,
        res["all"]["bpn"],
        res["no_exact_overlap"]["bpn"],
        flush=True,
    )
    return res


def combine_roles(models, excluded):
    """Join independently normalized structural and written decisions song by song."""
    output = {}
    for planner, a in models.items():
        if a["view"] != "headers_only":
            continue
        for player, p in models.items():
            run = p["training_run"]
            if (
                p["view"] != "score"
                or not run["references"]
                or run.get("profile")
                or run.get("passage")
                or run.get("outline")
                or a["context"] != p["context"]
            ):
                continue
            x, y = a["per_song"], p["per_song"]
            if x["notes"] != y["notes"] or a["training_run"]["digest"] != run["digest"]:
                raise ValueError("Incompatible player and arranger examples")
            counts = np.asarray(y["notes"])
            bits = np.stack(
                (np.asarray(y["roles"])[:, 0], np.asarray(x["roles"])[:, 1]), axis=-1
            )
            ids = range(len(counts))
            strict = sorted(set(ids) - set(excluded))
            key = f"{planner}+{player}"
            output[key] = {
                "arranger": planner,
                "player": player,
                "fields": ["player", "arranger"],
                "all": aggregate(bits, counts, ids),
                "no_exact_overlap": aggregate(bits, counts, strict),
                "excluded": aggregate(bits, counts, excluded) if excluded else None,
                "per_song": {"bits": bits.sum(1).tolist(), "notes": counts.tolist()},
            }
    return output


def validation_subset(material, limit, seed=8672):
    """Select whole songs without exact eight-bar overlap, before any scoring."""
    vocab, digest, songs, excluded = material
    available = sorted(set(range(len(songs))) - set(excluded))
    if not 0 < limit <= len(available):
        raise ValueError("Invalid size for the validation subset")
    chosen = np.random.default_rng(seed).permutation(available)[:limit].tolist()
    return (vocab, digest, [songs[i] for i in chosen], []), chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--data", type=Path, default=Path("data/lakh.npz"))
    parser.add_argument("--work", type=Path, default=Path("data/research"))
    parser.add_argument("--clean-baseline", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--micro", type=int, default=2)
    parser.add_argument(
        "--fp32", action="store_true", help="Disable bf16 autocast on the GPU"
    )
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--sample",
        type=int,
        help="Development only. Take a fixed subset of nonoverlapping validation songs",
    )
    args = parser.parse_args()
    if len(args.names) != len(args.weights) or len(set(args.names)) != len(args.names):
        parser.error("Provide one unique name per checkpoint")
    if args.sample is not None and args.split != "validation":
        parser.error("Subsampling is only available for validation")
    torch.set_num_threads(args.threads)
    args.work.mkdir(exist_ok=True, parents=True)
    cache = compound_codec.build_cache(args.data, args.work / "compound.npz")
    items = heldout_songs(cache, args.split, args.work / "train-fingerprints.npz")
    ids = list(range(len(items[2])))
    if args.sample is not None:
        items, ids = validation_subset(items, args.sample)
    output = {
        "split": args.split,
        "corpus": items[1],
        "excluded_song_ids": items[3],
        "song_ids": ids,
        "sample": args.sample,
        "precision": "bf16" if args.device == "cuda" and not args.fp32 else "fp32",
        "models": {},
    }
    print(
        args.split,
        len(items[2]),
        "songs, excluding",
        len(items[3]),
        "with an exact eligible eight-bar passage",
        flush=True,
    )
    for name, p in zip(args.names, args.weights):
        output["models"][name] = evaluate(
            p,
            items,
            args.device,
            micro=args.micro,
            clean_baseline=args.clean_baseline,
            fp32=args.fp32,
        )
    combined = combine_roles(output["models"], items[3])
    if combined:
        output["combined"] = combined
        for k, r in combined.items():
            print("Combined", k, r["all"]["bpn"], r["no_exact_overlap"]["bpn"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False))
    print("Evaluation complete", args.split, len(args.names), flush=True)


if __name__ == "__main__":
    main()
