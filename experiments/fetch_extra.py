"""Fetch the pinned MIDI archives and Lakh grouping metadata without extracting."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.extra_midi import ARCHIVES, ROOT, sha
from src.music_corpus import LAKH, LAKH_SHA

PDMX = "https://zenodo.org/records/15571083/files/"
FILTERS = "https://raw.githubusercontent.com/jech2/LMD_Deduplication/c42fa1c3f881261b92c0cf0d58dba5b0e5955d26/lmd_filtering_list/"
QUERY = "CAugBERT_0.99_with_CLaMP_0.99_query_from_lmd_clean.json"
BROAD = "CAugBERT_0.93_with_CLaMP_0.87.json"
STRICT = "CAugBERT_0.99_with_CLaMP_0.99.json"
LISTS = {
    "clean_midi.tar.gz": LAKH_SHA,
    QUERY: "5c501352f07c7220f7dbbec701a715e6a4555e711d92270c48ce518e35532345",
    BROAD: "6a27ce3a575ec33201c27e260e593a6ea720e3d88552bf0df72cabb8539538fb",
    STRICT: "8b0989f76ea4dcf13f9333c027110949bae4ff0e1b23202224bb0d48fa6a8751",
}


def urls(source):
    if source == "lmd-filters":
        for name, digest in LISTS.items():
            yield name, LAKH if name.endswith(".gz") else FILTERS + name, digest
    else:
        for name, digest in ARCHIVES[source].items():
            url = (
                PDMX + name + "?download=1"
                if source == "pdmx"
                else LAKH.rsplit("/", 1)[0] + "/" + name
            )
            yield name, url, digest


def fetch(folder, name, url, digest):
    """Check SHA-256 even for existing files. Leave unexpected files untouched."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / name
    if path.exists():
        if sha(path) != digest:
            raise ValueError(f"Existing file differs from the pinned version: {path}")
    else:
        print("Downloading", path, flush=True)
        with TemporaryDirectory(dir=folder) as temp:
            payload = Path(temp) / name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    "25",
                    "--max-time",
                    "4800",
                    "--retry",
                    "4",
                    "--retry-delay",
                    "7",
                    "--retry-all-errors",
                    "--speed-limit",
                    "2048",
                    "--speed-time",
                    "45",
                    "--output",
                    str(payload),
                    url,
                ],
                check=True,
            )
            if sha(payload) != digest:
                raise ValueError(f"Downloaded data do not match {name}")
            path.hardlink_to(payload)
    print("Verified", path, digest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=[*ARCHIVES, "lmd-filters"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for source in args.sources:
        for name, url, digest in urls(source):
            fetch(args.root / source, name, url, digest)


if __name__ == "__main__":
    main()
