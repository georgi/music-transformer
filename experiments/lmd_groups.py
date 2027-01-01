"""Conservative Lakh exclusions using published CAugBERT and CLaMP lists.

These are risk groups, not claims that every member is the same song. A
connected component can include many different songs by transitivity.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from experiments.extra_midi import ROOT, sha
from experiments.fetch_extra import BROAD, LISTS, QUERY, STRICT
from src.music_corpus import members


def key(value):
    """The published lists use the Lakh subdirectory plus __ and the MD5."""
    if not re.fullmatch(r"([0-9a-f])__\1[0-9a-f]{31}", value):
        raise ValueError(f"Unknown Lakh identifier {value!r}")
    return value[3:]


class Groups:
    def __init__(self, clean, query, full):
        parent = {}

        def find(item):
            parent.setdefault(item, item)
            while item != parent[item]:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        for table in full:
            for head, rest in table.items():
                root = find(key(head))
                for member in rest:
                    parent[find(key(member))] = root
        self.roots = {item: find(item) for item in parent}
        self.clean = set(clean)
        self.query = {
            key(x)
            for record in query.values()
            for x in (record["survived_file"], *record["remove_file_list"])
        }
        self.blocked = {self.roots.get(x, x) for x in self.clean | self.query}
        self.matched = set()
        self.chosen = set()
        sizes = Counter(self.roots.values())
        self.stats = {
            "raw_clean_ids": len(self.clean),
            "clean_queries": len(query),
            "query_ids": len(self.query),
            "grouped": len(self.roots),
            "components": len(sizes),
            "largest": max(sizes.values(), default=0),
            "largest_blocked": max(
                (v for k, v in sizes.items() if k in self.blocked), default=0
            ),
            "blocked_ids": len(
                self.clean
                | self.query
                | {x for x, c in self.roots.items() if c in self.blocked}
            ),
        }

    def lookup(self, name):
        identifier = PurePosixPath(name).stem
        if not re.fullmatch("[a-f0-9]{32}", identifier):
            raise ValueError(f"Unexpected Lakh filename {name}")
        return identifier, self.roots.get(identifier, identifier)

    def exclusion(self, name):
        ident, cluster = self.lookup(name)
        if ident in self.clean:
            return "clean_md5"
        if ident in self.query:
            return "clean_query"
        if cluster in self.blocked:
            return "clean_component"
        if cluster in self.matched:
            return "matched_component"
        if cluster in self.chosen:
            return "supplement_component"
        return None

    def remember(self, name):
        if self.exclusion(name) is not None:
            raise ValueError("An excluded song cannot be selected")
        self.chosen.add(self.lookup(name)[1])


def read(root):
    folder = root / "lmd-filters"
    for filename, digest in LISTS.items():
        if sha(folder / filename) != digest:
            raise ValueError(f"Unexpected Lakh reference file {filename}")
    clean = {hashlib.md5(raw).hexdigest() for _, raw in members(folder)}

    def table(name):
        return json.loads((folder / name).read_text())

    return Groups(clean, table(QUERY), [table(STRICT), table(BROAD)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    print(read(p.parse_args().root).stats)
