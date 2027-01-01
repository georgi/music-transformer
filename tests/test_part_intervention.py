import numpy as np
import pytest
import torch

from experiments.part_intervention import candidates, change_vectors, measure
from src import outline as ol
from src import score_codec as sc
from src.music_corpus import tokenizer
from src.score_model import ScoreModel


@pytest.mark.parametrize("rotary", ["token", "clock"])
@pytest.mark.parametrize("pointer", [True, False])
@pytest.mark.parametrize("binding", [True, False])
def test_guide_repointing_comparison_resolves_aliases_and_splits_paths(
    rotary, pointer, binding
):
    from experiments.guide_intervention import candidates as choices
    from experiments.guide_intervention import measure as redirect
    from experiments.guide_trace import measure as patch
    from src.score_sampling import ScoreState

    v = tokenizer().vocab
    c = ol.OutlineCodec(v)
    bar = [[v[name]] + [0] * 5 for name in ("Bar_None", "TimeSig_4/4")]
    events = []
    for i in range(1, 18):
        events.extend(bar)
        if i in (1, 2, 9, 17):
            events.append(
                [
                    v[name]
                    for name in (
                        "MASK_None",
                        "Position_0",
                        "Program_0",
                        "Pitch_60" if i != 2 else "Pitch_64",
                        "Velocity_63",
                        "Duration_0.2.4",
                    )
                ]
            )
    (raw,) = c.windows(np.array(events, dtype=np.int16))
    last = np.flatnonzero(raw[:, sc.KIND] == ol.OUTLINE)[-1]
    raw[last, sc.A] = sc.NEW + 16
    (trial,) = choices(raw)
    assert trial["lag"] == 8 and trial["other"] == 15
    x = torch.tensor(raw, dtype=torch.long)
    q, pg = trial["query"], trial["program"]
    state = ScoreState(c)
    for r in raw[1:q].tolist():
        state.push(*r[:5])
    assert [sc.NEW + lag for lag in trial["legal"]] == state.options_b(sc.TRACK, pg)
    model = ScoreModel(
        len(c.meters) - 1,
        128,
        32,
        1,
        outline=True,
        rotary=rotary,
        pointer=pointer,
        binding=binding,
    ).eval()
    result = redirect(model, raw, trial)
    patched = patch(model, raw, trial)
    assert patched["max_error"] < 1e-5
    for k in ("original", "redirect"):
        assert patched["margin"][k] == pytest.approx(
            result["estimates"][k]["margin"], abs=1e-6
        )
    if not pointer and not binding:
        assert patched["margin"]["hidden"] == pytest.approx(
            patched["margin"]["original"], abs=1e-6
        )
    for condition, lag in (("original", 16), ("redirect", 15), ("new", 0)):
        x[last, sc.A] = sc.NEW + lag
        h = model.hidden(x[None, :q])
        logits = list(model.logits(h, x[None, 1 : q + 1]))[sc.B][0, -1]
        p = logits[trial["legal"]].softmax(0).detach().numpy()
        observed = result["estimates"][condition]
        np.testing.assert_allclose(
            [observed["new"], observed["target"], observed["other"]], p, atol=1e-6
        )
    with torch.no_grad():
        model.outline.mix[-1].weight.zero_()
        if binding:
            i = int(model.a_start[ol.OUTLINE])
            model.backbone.embed_tokens.weight[i + 1 : i + sc.MAX_LAG + 2].zero_()
    null = redirect(model, raw, trial)["estimates"]
    assert null["projection"]["margin"] == pytest.approx(
        null["original"]["margin"], abs=1e-6
    )
    if binding:
        assert null["token"]["margin"] == pytest.approx(
            null["original"]["margin"], abs=1e-6
        )
        assert null["binding"]["margin"] == pytest.approx(
            null["redirect"]["margin"], abs=1e-6
        )
        assert null["binding"]["margin"] < null["original"]["margin"]
    else:
        assert null["token"]["margin"] == pytest.approx(
            null["redirect"]["margin"], abs=1e-6
        )


@pytest.mark.parametrize("outline", [False, True])
@pytest.mark.parametrize("rotary", ["token", "pitch"])
@pytest.mark.parametrize("vertical", [True, False])
def test_patch_changes_only_one_retrieved_vector(outline, rotary, vertical):
    from experiments import part_visibility as visibility
    from experiments.score_panel import verify

    v = tokenizer().vocab
    codec = (ol.OutlineCodec if outline else sc.ScoreCodec)(v)
    bar = [v["Bar_None"]] + [0] * 5
    meter = [v["TimeSig_4/4"]] + [0] * 5

    def note(pg, pitch):
        return [
            v[name]
            for name in (
                "MASK_None",
                "Position_0",
                f"Program_{pg}",
                f"Pitch_{pitch}",
                "Velocity_63",
                "Duration_0.2.4",
            )
        ]

    events = []
    for pitch in [67, 69, 72]:
        events.extend([bar, meter, note(0, 60), note(4, pitch)])
    rows = next(codec.windows(np.asarray(events, dtype=np.int16)))
    (trial,) = candidates(rows)
    assert trial["bar"] == 3 and trial["separation"] == 1
    assert trial["pitch"] - trial["chord"][0] == 12
    q = trial["query"]
    x = torch.tensor(rows[:q], dtype=torch.long)
    model = ScoreModel(
        len(codec.meters) - 1,
        width=32,
        layers=1,
        outline=outline,
        rotary=rotary,
        vertical=vertical,
    ).eval()
    emb = change_vectors(model, x, trial)
    for i, index in enumerate(["earlier", "earlier", "now", "now"], 1):
        diff = (emb[i] != emb[0]).any(-1).nonzero().flatten()
        assert diff.tolist() == [trial[index]]
    logits = list(
        model.logits(model.hidden(x[None]), torch.tensor(rows[1 : q + 1]).long()[None])
    )
    probability = logits[sc.B][0, -1].softmax(-1)[trial["pitch"] - 1]
    result = measure(model, rows, trial)
    assert result["predictions"]["clean"][1] == pytest.approx(
        probability.item(), abs=1e-6
    )
    written = visibility.expand(rows, trial)
    verify(written, codec)
    np.testing.assert_array_equal(
        codec.decode(rows[: q + 1], partial=True), codec.decode(written, partial=True)
    )
    first = visibility.measure(model, codec, rows, trial)
    full = visibility.measure(model, codec, rows, trial, cached=False)
    for edit in ("earlier", "compact", "written"):
        assert first[edit] == pytest.approx(full[edit], abs=4e-6)
    assert first["compact"]["p_target"] == pytest.approx(probability.item(), abs=1e-6)
    assert first["inserted"] == 1
    with torch.no_grad():
        model.parts.out.weight.zero_()
    null = measure(model, rows, trial)
    for condition in null["effects"].values():
        assert condition["direction_bits"] == pytest.approx(0.0, abs=1e-6)
        assert condition["truth_drop"] == pytest.approx(0.0, abs=1e-6)
    second = visibility.measure(model, codec, rows, trial)
    if vertical:
        assert second["compact"]["tv"] > 0
    else:
        assert second["compact"]["tv"] == pytest.approx(0.0, abs=1e-6)
    assert second["written"]["tv"] > 0
    stats = visibility.summarize({"first": first, "second": second})
    assert stats["n"] == stats["tv"]["delta"]["n"] == 2
