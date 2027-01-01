"""Bundle the original audition score and all training edits for offline A/B listening."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from symusic import Score

TAKES = {
    "original": (
        "Original",
        "Listen for the six-note opening figure in the guitar. The sax takes the middle four bars, then the guitar returns with a different ending.",
        "No edits",
        0,
    ),
    "answer": (
        "Handoff",
        "The sax stays for the final phrase. The first twelve attacks recall the guitar opening and the ending still follows the original score.",
        "21 notes change player",
        2,
    ),
    "thin": (
        "Rest",
        "The electric piano drops out under the sax in the middle four bars. When it comes back, the last phrase has a stronger downbeat.",
        "48 piano notes rest",
        1,
    ),
    "dynamics": (
        "Dynamics",
        "Listen for the guitar and bass against the keyboard. Both move up one velocity level. The renderer normalizes each take so the meaningful change is their balance.",
        "86 notes gain one level",
        0,
    ),
    "articulation": (
        "Articulation",
        "The guitar and sax release notes a little earlier. Listen to the space after the held notes. The starts and the drum groove stay put.",
        "47 shorter notes",
        1,
    ),
    "key": (
        "Key",
        "All pitched notes move up three semitones, from E minor to G minor. The kit keeps its original pitches and the same hits.",
        "Up three semitones",
        0,
    ),
    "mix": (
        "Combined",
        "The piano rests under the solo, the guitar and bass gain presence, and the sax carries the last phrase. The four performance edits are combined in the original key.",
        "Four changes together",
        1,
    ),
}
LANES = {-1: "Drums", 33: "Bass", 4: "Keys", 25: "Guitar", 66: "Sax"}


def event_list(path):
    score = Score(path)
    events = []
    for track in score.tracks:
        p = -1 if track.is_drum else track.program
        lane = list(LANES).index(p)
        for note in track.notes:
            tick, extra = divmod(note.time * 4, score.tpq)
            length, error = divmod(note.duration * 4, score.tpq)
            if extra or error or tick < 0 or tick + length > 192 or not length:
                raise ValueError(f"Unexpected sixteenth or length in {path}")
            events.append([lane, tick, length, note.pitch, note.velocity])
    return sorted(events)


def pack(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build(root):
    payload = {"lanes": list(LANES.values()), "takes": []}
    files = []
    expected = {"thin": 324, "mix": 324}
    for key, (title, description, delta, where) in TAKES.items():
        path = root / ("example-" + key + ".mid")
        mp3 = path.with_suffix(".mp3")
        notes = event_list(path)
        if len(notes) != expected.get(key, 372):
            raise ValueError(f"Different score in {path}")
        payload["takes"].append(
            {
                "key": key,
                "title": title,
                "description": description,
                "where": where,
                "delta": delta,
                "notes": notes,
                "midi": pack(path),
                "audio": pack(mp3),
            }
        )
        files.extend((path, mp3))
    template = Path(__file__).with_name("augmentation_player.html").read_text()
    out = root / "augmentation.html"
    out.write_text(
        template.replace("__DEMO__", json.dumps(payload, separators=(",", ":")))
    )
    with ZipFile(root / "augmentation.zip", "w", ZIP_DEFLATED) as z:
        for path in [*files, out]:
            z.write(path, path.name)
        z.writestr(
            "SHA256SUMS.txt",
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                for p in [*files, out]
            ),
        )
    print(out, len(payload["takes"]), out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/research/listen"))
    build(p.parse_args().root)
