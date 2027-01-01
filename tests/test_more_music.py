import hashlib
import json
import sqlite3
import zlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import torch
from symusic import Note, Score, Track

from colab_compound import stage
from experiments import colab, lmd_groups
from experiments import extra_midi as midi
from experiments import fetch_extra as fetch
from experiments import more_music as pack
from experiments import source_screen as screen
from src import compound_codec as cc
from src import score_supplement as extra
from src import score_train as st
from src.music_corpus import LAKH_SHA, tokenizer


def make_song(seed=1, shift=0, programs=(0, 24), offset=0):
    score = Score(480)
    rng = np.random.default_rng(seed)
    for i, p in enumerate(programs):
        track = Track("player", p, False)
        for j, n in enumerate(rng.integers(43 + i * 13, 57 + i * 13, size=144)):
            track.notes.append(Note(j * 480 + offset, 420, int(n) + shift, 80))
        score.tracks.append(track)
    return bytes(score.dumps_midi())


def song(seed=1, **kwargs):
    status, meta, blob, keys = midi.encode(make_song(seed, **kwargs))
    assert status == "usable"
    return meta, blob, keys


def as_rows(codec, blob):
    return codec.prepare(
        cc.encode(np.frombuffer(zlib.decompress(blob), dtype="<u2"), codec.vocab)
    )


def empty():
    return {"exact": set(), "opening": set(), "eight_bars": set(), "line": set()}


def pdmx_row():
    return {
        "license": "cc-zero",
        "license_url": midi.PDMX_TAGS["cc-zero"],
        "subset:no_license_conflict": "True",
        "license_conflict": "False",
        "subset:deduplicated": "True",
        "subset:all_valid": "True",
        "is_draft": "False",
        "mid": "./mid/score.mid",
        "n_tracks": "4",
        "song_length.bars": "44",
        "n_notes": "224",
    }


@pytest.mark.parametrize(
    "name,value,expected",
    [
        ("license", "cc-by", "license_metadata"),
        ("license_url", "elsewhere", "license_metadata"),
        ("license_conflict", "True", "license_metadata"),
        ("subset:no_license_conflict", "False", "license_metadata"),
        ("subset:deduplicated", "False", "other_arrangement"),
        ("mid", "", "missing_format"),
        ("is_draft", "True", "draft"),
        ("n_tracks", "1", "single_track"),
        ("n_notes", "20", "short"),
    ],
)
def test_pdmx_screens(name, value, expected):
    row = pdmx_row()
    assert midi.pdmx_reason(row) == "candidate"
    row[name] = value
    assert midi.pdmx_reason(row) == expected


def test_pretraining_quality_is_on_performed_music():
    assert midi.encode(None)[0] == "oversize"
    assert midi.encode(make_song(programs=(0, 0)))[0] == "single_program"
    assert midi.encode(make_song(programs=(1, 121)))[0] == "effect_heavy"
    meta, _, _ = song()
    assert meta["programs"] == 2 and meta["bars"] == 36 and meta["pitched"] == 288


def test_screen_matches_pitches_without_performance_or_chord_metadata():
    codec = midi.score_codec()
    a = song()
    b = song(shift=3, programs=(16, 25), offset=120)
    assert a[2] != b[2]
    base = empty()
    base["line"].update(screen.melody_keys(as_rows(codec, a[1]), codec))
    assert base["line"]
    chosen = empty()
    assert pack.admit(*b, base, chosen, codec) == "original_line"
    assert chosen == empty()
    assert pack.admit(*a, empty(), chosen, codec) == "retained"
    assert pack.admit(*a, empty(), chosen, codec) == "supplement_exact"
    other = song(shift=2, programs=(16, 25))
    assert a[2] == other[2]
    chosen["opening"].clear()
    assert pack.admit(*other, empty(), chosen, codec) == "supplement_eight_bars"
    assert pack.admit(*song(seed=4), base, chosen, codec) == "retained"


def test_labels_never_touch_training_candidates():
    codec = midi.score_codec()
    _, blob, _ = song()
    x = as_rows(codec, blob)
    # A pitch-only hash should never depend on which top voice carries it.
    pg = x[:, 2] == codec.programs[2]
    keys = screen.melody_keys(x, codec)
    x[pg, 2] = codec.programs[8]
    assert keys and keys == screen.melody_keys(x, codec)


def test_lakh_clean_links_are_transitive_and_other_groups_get_one_member():
    ids = [f"{k:032x}" for k in range(10)]
    keys = [x[0] + "__" + x for x in ids]
    groups = lmd_groups.Groups(
        [ids[0]],
        {"x": {"survived_file": keys[3], "remove_file_list": [keys[4]]}},
        [
            {keys[0]: [keys[1]], keys[6]: [keys[7]]},
            {keys[1]: [keys[2]], keys[4]: [keys[5]]},
        ],
    )
    names = [f"lmd_full/0/{x}.mid" for x in ids]
    assert list(map(groups.exclusion, names[:6])) == [
        "clean_md5",
        "clean_component",
        "clean_component",
        "clean_query",
        "clean_query",
        "clean_component",
    ]
    groups.remember(names[7])
    assert groups.exclusion(names[6]) == "supplement_component"
    assert groups.exclusion(names[8]) is None
    with pytest.raises(ValueError):
        groups.remember(names[1])
    with pytest.raises(ValueError):
        lmd_groups.key("b__" + ids[0])


def test_group_blocked_by_a_later_match():
    names = ["a" * 32, "b" * 32]
    groups = lmd_groups.Groups([], {}, [{"a__" + names[0]: ["b__" + names[1]]}])
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE songs(name, status, meta, ids, keys)")
        for i, name in enumerate(names):
            meta, blob, hashes = song(seed=2 + i)
            db.execute(
                "INSERT INTO songs VALUES (?,?,?,?,?)",
                (name + ".mid", "usable", json.dumps(meta), blob, hashes),
            )
        base = empty()
        base["exact"].add(meta["digest"])
        pack.screen_groups(db, groups, base, midi.score_codec())
    assert groups.exclusion(names[0] + ".mid") == "matched_component"


def fixture(root):
    root.mkdir(exist_ok=True)
    vocab = tokenizer().vocab
    rows = []
    fields = {"vocab": json.dumps(vocab), "source": LAKH_SHA}
    for seed, part in enumerate(screen.SPLITS, 101):
        meta, blob, _ = song(seed)
        rows.append(meta)
        fields[part] = np.frombuffer(zlib.decompress(blob), dtype="<u2")
        fields[part + "_lengths"] = [meta["tokens"]]
    dest = root / "base.npz"
    np.savez(dest, **fields)
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(rows))
    screen.create(dest, manifest, root / "exclusions.npz")
    sub = root / "pdmx"
    sub.mkdir()
    db = midi.ledger(sub, "pdmx")
    # Include one known song from each original partition.
    for i, seed in enumerate((101, 102, 103, 4, 5, 6, 7, 8, 7)):
        meta, blob, hashes = song(seed)
        meta.update(license="publicdomain" if seed == 6 else "cc-zero")
        db.execute(
            "INSERT INTO songs VALUES (?,?,?,?,?)",
            (str(i), "usable", json.dumps(meta), blob, hashes),
        )
    summary = {"files": 9, "metadata": {"candidate": 9}, "scores": {"usable": 9}}
    db.execute("INSERT INTO config VALUES ('summary',?)", (json.dumps(summary),))
    db.commit()
    db.close()
    (sub / "summary.json").write_text(json.dumps(summary))
    return dest, manifest


def test_end_to_end_screen_reserve_and_loader(tmp_path):
    base, manifest = fixture(tmp_path)
    out = tmp_path / "selection"
    report = pack.assemble(
        tmp_path, base, manifest, ["pdmx"], out, reserve_per_source=2
    )
    assert report["selection"]["pdmx"]["screen"] == {
        "original_exact": 3,
        "retained": 5,
        "supplement_exact": 1,
    }
    supplement = out / "train.npz"
    meta = colab.supplement_info(supplement, midi.sha(base))
    assert meta["sources"] == {"pdmx": 3}
    assert meta["file_sha256"] == report["file_sha256"]
    assert midi.sha(out / "reserved.jsonl") == meta["reserved_sha256"]

    def ids(name):
        return {json.loads(r)["digest"] for r in (out / name).read_text().splitlines()}

    trained, dev = ids("manifest.jsonl"), ids("reserved.jsonl")
    assert len(trained) == 3 and len(dev) == 2 and not trained & dev
    cache = cc.build_cache(base, tmp_path / "compound.npz")
    codec = midi.score_codec()
    prior, x = st.load(cache, codec, 8192)
    expanded, y = st.load(cache, codec, 8192, supplement=supplement)
    assert x == y == midi.sha(base)
    assert len(expanded["train"]) == 4
    assert expanded["train"].supplement == meta
    assert expanded["validation"].supplement is None
    for part in ("train", "validation"):
        torch.testing.assert_close(expanded[part][0], prior[part][0], atol=0, rtol=0)
    assert len(expanded["validation"]) == len(prior["validation"]) == 1
    # Validation alone doesn't open the additional corpus.
    st.load(cache, codec, 8192, splits=("validation",), supplement=tmp_path / "missing")
    with pytest.raises(FileExistsError):
        pack.assemble(tmp_path, base, manifest, ["pdmx"], out)
    other = pack.assemble(
        tmp_path, base, manifest, ["pdmx"], tmp_path / "repeat", reserve_per_source=2
    )
    assert other == report
    cc0 = pack.assemble(
        tmp_path, base, manifest, ["pdmx"], tmp_path / "zero", cc0_only=True
    )
    assert cc0["selection"]["pdmx"]["tags"] == {"cc-zero": 4}
    with pytest.raises(ValueError, match="screened base"):
        extra.metadata(supplement, "another", codec.vocab)
    (out / "manifest.jsonl").write_text("")
    with pytest.raises(ValueError, match="receipt"):
        colab.supplement_info(supplement, midi.sha(base))


def test_incomplete_or_corrupted_files_are_rejected(tmp_path):
    base, manifest = fixture(tmp_path)
    out = tmp_path / "selection"
    pack.assemble(tmp_path, base, manifest, ["pdmx"], out)
    with np.load(out / "train.npz", allow_pickle=False) as data:
        contents = dict(data)
    broken = out / "changed.npz"
    np.savez(broken, **contents, validation=contents["train"])
    with pytest.raises(ValueError, match="training-only"):
        extra.metadata(broken, midi.sha(base), tokenizer().vocab)
    contents["train"][-2] = tokenizer().vocab["Velocity_63"]
    meta = json.loads(str(contents["supplement"]))
    meta["payload_sha256"] = "0" * 64
    contents["supplement"] = json.dumps(meta)
    np.savez(broken, **contents)
    with pytest.raises(ValueError, match="contents changed"):
        list(extra.packed_songs(broken, midi.sha(base), tokenizer().vocab))
    with pytest.raises(ValueError, match="lengths"):
        list(extra.flat_songs(broken, np.asarray([-1])))
    db = sqlite3.connect(tmp_path / "pdmx/index.sqlite")
    with db:
        db.execute("DELETE FROM config WHERE name='summary'")
    db.close()
    with ExitStack() as stack, pytest.raises(ValueError, match="Unfinished"):
        pack.open_ledger(stack, tmp_path, "pdmx", tokenizer().vocab)
    manifest.write_text("[]")
    with pytest.raises(ValueError, match="exclusion"):
        pack.protections(tmp_path / "exclusions.npz", midi.sha(base), manifest)


def test_archive_download_is_pinned_and_non_destructive(tmp_path, monkeypatch):
    payload = b"archive"
    digest = hashlib.sha256(payload).hexdigest()

    def mock(args, check):
        assert check and args[-1] == "url"
        Path(args[-2]).write_bytes(payload)

    monkeypatch.setattr(fetch.subprocess, "run", mock)
    with pytest.raises(ValueError, match="Downloaded"):
        fetch.fetch(tmp_path, "sample", "url", "wrong")
    assert not list(tmp_path.iterdir())
    fetch.fetch(tmp_path, "sample", "url", digest)
    with pytest.raises(ValueError, match="Existing"):
        fetch.fetch(tmp_path, "sample", "url", "wrong")
    assert (tmp_path / "sample").read_bytes() == payload


def test_supplement_staging_is_verified_before_execution(tmp_path):
    base = tmp_path / "base"
    base.write_bytes(b"fixed")
    more = tmp_path / "more"
    more.write_bytes(b"new")
    received = {}

    def call(command, *args, **kw):
        if command == "upload":
            received[args[1]] = Path(args[0]).read_bytes()
        else:
            assert command == "exec"
            code = kw["input"]
            compile(code, "staged", "exec")
            assert "supplement.npz" in code and midi.sha(more) in code
            received["script"] = True

    assert "src/score_supplement.py" in colab.SCORE
    stage(call, base, supplement=more, supplement_sha=midi.sha(more))
    assert received["content/supplement.npz.000"] == b"new"
    assert received["content/lakh.npz.000"] == b"fixed"
    assert received.pop("script")
    with pytest.raises(ValueError, match="changed during upload"):
        stage(call, base, supplement=more, supplement_sha="other")
    assert "script" not in received
