"""Read the CC0 scores in pinned OpenScore releases, without executing repository code.

This is a MusicXML importer for these three exports, not a general playback engine.
It preserves parts, concert pitch, written rhythmic values, ties and simple repeats.
"""

import hashlib
import re
from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from src import classical as cl

ROOT = Path("data/sources/classical")
SOURCES = {
    "StringQuartets": (
        "OpenScore/StringQuartets",
        "2614b0b2958dd1ce3f52e172a43e5f4d0e29570f",
        "f1a9d69cd56d1531fae04179e98f3734b03a1f1eec570a91dfaf95ada94ddd50",
    ),
    "Hauptstimme": (
        "MarkGotham/Hauptstimme",
        "9309b15c44b8e1e8c5ebce5b88173a16f72dd243",
        "94ba4a47c080a05627f1b880fc125fca0bfe59df7fb85a2340ee4f5bca00e235",
    ),
    "Lieder": (
        "OpenScore/Lieder",
        "38c5db510224d9facdc4b08d741fc788cfb58ea8",
        "51248b7ba04e3ab674532a7f74016e96c1642b4f027622759009a2ff8852b690",
    ),
}
STEP = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11), strict=True))
TICKS = dict(zip(cl.METERS, cl.LENGTHS, strict=True))


class Exclude(Exception):
    """An explicit quality gate rejected one file or movement."""


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(folder=ROOT, fetch=False):
    for name, (repo, rev, expected) in SOURCES.items():
        path = folder / (name + ".zip")
        if fetch and not path.exists():
            from urllib.request import urlretrieve

            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".zip.part")
            urlretrieve(f"https://codeload.github.com/{repo}/zip/{rev}", tmp)
            if sha(tmp) != expected:
                raise ValueError(f"Unexpected source digest for {repo}")
            tmp.replace(path)
        if sha(path) != expected:
            raise ValueError(f"Wrong archive for {name}")
        with ZipFile(path) as z:
            prefix = "data/" if name == "Hauptstimme" else "scores/"
            for member in sorted(z.namelist()):
                rel = member.partition("/")[2]
                if (
                    rel.startswith(prefix)
                    and rel.endswith(".mxl")
                    and not rel.endswith("_melody.mxl")
                ):
                    yield path, member


@lru_cache(maxsize=3)
def archive(path):
    return ZipFile(path)


def read_score(path, member):
    blob = archive(path).read(member)
    with ZipFile(BytesIO(blob)) as z:
        names = [
            n
            for n in z.namelist()
            if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")
        ]
        if len(names) != 1 or z.getinfo(names[0]).file_size > 128_000_000:
            raise Exclude("container")
        root = ET.fromstring(z.read(names[0]))
    if root.tag != "score-partwise":
        raise Exclude("schema")
    return root, hashlib.sha256(blob).hexdigest()


def identity(source, member):
    rel = member.partition("/")[2]
    pieces = rel.split("/")
    composer = pieces[1]
    work = pieces[2] if pieces[2] != "_" else pieces[3]
    return {
        "source": source,
        "file": rel,
        "composer": composer,
        "work": composer + "/" + work,
    }


def parts(root, source):
    """Keep distinct players when MusicXML reuses a MIDI patch."""
    definitions = {p.get("id"): p for p in root.findall("part-list/score-part")}
    occupied = Counter()
    result = []
    for part in root.findall("part"):
        entry = definitions[part.get("id")]
        name = (entry.findtext("part-name") or "").strip().casefold()
        code = entry.findtext("midi-instrument/midi-program")
        if not code:
            raise Exclude("missing_program")
        patch = int(code) - 1
        if source == "Lieder" and patch == 68 and not re.search("oboe|hautbois", name):
            # In this corpus MuseScore often assigns an oboe sound to solo voice.
            patch = 53
        if source == "Hauptstimme" and patch == 48:
            for label, gm in (
                ("violin", 40),
                ("viola", 41),
                ("cello", 42),
                ("bass", 43),
            ):
                if label in name:
                    patch = gm
                    break
        ids = [i for i, (p, _) in enumerate(cl.SLOTS) if p == patch]
        if occupied[patch] >= len(ids):
            raise Exclude("unmapped_part")
        result.append((ids[occupied[patch]], part.findall("measure")))
        occupied[patch] += 1
    if len(result) < 2:
        raise Exclude("solo")
    if len({len(bars) for _, bars in result}) != 1:
        raise Exclude("unaligned_parts")
    return result


def movement_ranges(bars, source):
    cuts = [0]
    if source == "StringQuartets":
        for i, m in enumerate(bars):
            if m.get("number") != "1" or i - cuts[-1] < 8:
                continue
            start = i
            if bars[i - 1].get("number") == "0" or (
                bars[i - 1].get("number", "").startswith("X")
                and bars[i - 1].find("print") is not None
            ):
                start -= 1
            cuts.append(start)
    return list(zip(cuts, [*cuts[1:], len(bars)], strict=True))


def signature(m):
    t = m.find("attributes/time")
    if t is None:
        return None
    if len(t.findall("beats")) != 1:
        return (0, 0)
    try:
        n = sum(int(u.strip("()")) for u in t.findtext("beats", "").split("+"))
        return n, int(t.findtext("beat-type", "").strip("()"))
    except ValueError:
        return (0, 0)


def repeat_order(bars):
    """Unfold ordinary two-pass repeats, omitting first endings on the return."""
    order = []
    start = 0
    first = None
    for i, bar in enumerate(bars):
        if bar.find("barline/repeat[@direction='forward']") is not None:
            start = i
            first = None
        order.append(i)
        for end in bar.findall("barline/ending[@type='start']"):
            number = end.get("number", "").strip(" .")
            if number == "1":
                first = i
            elif number != "2":
                raise Exclude("complex_endings")
        backward = bar.find("barline/repeat[@direction='backward']")
        if backward is not None:
            if backward.get("times", "2") != "2":
                raise Exclude("complex_repeats")
            stop = i + 1 if first is None else first
            if start >= stop:
                raise Exclude("ambiguous_repeat")
            order.extend(range(start, stop))
            start = i + 1
            first = None
    return order


def tick(v, divisions):
    return (v * cl.TPQ * 2 + divisions) // (2 * divisions)


def transpose(attribute):
    return int(attribute.findtext("chromatic", "0")) + 12 * int(
        attribute.findtext("octave-change", "0")
    )


def initial(bars, start):
    div, shift = 1, 0
    for m in reversed(bars[:start]):
        d = m.findtext("attributes/divisions")
        if d:
            div = int(d)
            break
    for m in reversed(bars[:start]):
        t = m.find("attributes/transpose")
        if t is not None:
            shift = transpose(t)
            break
    return div, shift


def read_part(slot, bars, start, stop, stats):
    div, shift = initial(bars, start)
    velocity = 72
    for bar in bars[start:stop]:
        previous = cursor = maximum = 0
        events = []
        for item in bar:
            tag = item.tag
            if tag == "attributes":
                d = item.findtext("divisions")
                if d:
                    if cursor and int(d) != div:
                        raise Exclude("changing_divisions")
                    div = int(d)
                t = item.find("transpose")
                if t is not None:
                    shift = transpose(t)
                if item.find("measure-style/measure-repeat") is not None:
                    raise Exclude("measure_repeat")
            elif tag == "direction":
                dynamic = item.find("sound[@dynamics]")
                if dynamic is not None:
                    velocity = max(
                        1, min(127, round(float(dynamic.get("dynamics")) * 0.9))
                    )
            elif tag in ("backup", "forward"):
                cursor += int(item.findtext("duration")) * (
                    1 if tag == "forward" else -1
                )
                if cursor < 0:
                    raise Exclude("negative_cursor")
                maximum = max(maximum, cursor)
            elif tag == "note":
                if item.find("grace") is not None:
                    stats["graces"] += 1
                    continue
                length = int(item.findtext("duration", "0"))
                if item.find("chord") is None:
                    previous = cursor
                    cursor += length
                maximum = max(maximum, previous + length)
                if item.find("cue") is not None or item.find("rest") is not None:
                    continue
                pitch = item.find("pitch")
                if pitch is None:
                    raise Exclude("unpitched")
                alteration = float(pitch.findtext("alter", "0"))
                if not alteration.is_integer():
                    raise Exclude("microtonal")
                number = (
                    (int(pitch.findtext("octave")) + 1) * 12
                    + STEP[pitch.findtext("step")]
                    + int(alteration)
                    + shift
                )
                onset = tick(previous, div)
                duration = max(1, tick(previous + length, div) - onset)
                v = velocity
                if "dynamics" in item.attrib:
                    v = max(1, min(127, round(float(item.get("dynamics")) * 0.9)))
                ties = {t.get("type") for t in item.findall("tie")}
                if (
                    item.find("notations/articulations/staccato") is not None
                    and not ties
                ):
                    duration = max(1, (duration + 1) // 2)
                if item.find("notations/articulations/accent") is not None:
                    v = min(127, v + 12)
                if previous * cl.TPQ % div:
                    stats["rounded_onsets"] += 1
                if length * cl.TPQ % div:
                    stats["rounded_lengths"] += 1
                stats["written_attacks"] += 1
                events.append(
                    (onset, slot, number, v, duration, "start" in ties, "stop" in ties)
                )
        yield tick(maximum, div), events


def align(parts_, start, stop, stats):
    parts_bars = parts_[0][1]
    current = None
    for m in reversed(parts_bars[:start]):
        current = signature(m)
        if current:
            break
    measures = []
    players = [read_part(slot, bars, start, stop, stats) for slot, bars in parts_]
    for i, group in enumerate(zip(*players, strict=True), start):
        meter = signature(parts_bars[i])
        if meter:
            current = meter
        if current not in TICKS:
            raise Exclude("meter")
        actual = max(span for span, _ in group)
        nominal = TICKS[current]
        if actual > nominal:
            raise Exclude("overfull_bar")
        if not actual:
            actual = nominal
        events = [e for _, row in group for e in row]
        measures.append((current, actual, events))
    return measures


def perform(measures, order, stats):
    """Join split bars and tie chains in playback order, preserving written rests."""
    played = []
    for index in order:
        meter, span, notes = measures[index]
        nominal = TICKS[meter]
        if (
            played
            and span < nominal
            and meter == played[-1][0]
            and span + played[-1][1] == nominal
        ):
            prev = played.pop()
            notes = prev[2] + [(pos + prev[1], *etc) for pos, *etc in notes]
            span = nominal
        played.append((meter, span, notes))
    now = 0
    pending = {}
    meters = []
    starts = []
    events = []
    for i, (meter, span, notes) in enumerate(played):
        offset = 0
        if span < TICKS[meter]:
            stats["partial_bars"] += 1
            if not i:
                offset = TICKS[meter] - span
            elif i + 1 != len(played):
                options = [m for m, v in TICKS.items() if v == span]
                if not options:
                    raise Exclude("irregular_bar")
                meter = options[0]
        meters.append(meter)
        starts.append(now)
        for pos, player, pitch, v, dur, tie_start, tie_stop in sorted(notes):
            pos += offset
            if pos >= TICKS[meter]:
                raise Exclude("bar_position")
            k = player, pitch
            e = pending.pop(k, None)
            if tie_stop and e is not None and e[0] + e[4] == now + pos:
                e[4] += dur
                stats["tied"] += 1
            else:
                if tie_stop:
                    stats["detached_ties"] += 1
                e = [now + pos, player, pitch, v, dur, i, pos]
                events.append(e)
            if tie_start:
                pending[k] = e
        now += TICKS[meter]
    return meters, events
