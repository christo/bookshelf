"""Which sightings in different photos are the same physical book."""

import json
import threading

import numpy as np

from . import belief, db, photos
from .overlaps import same_books, small_copy
from .pipeline import SAME_SHELF, at_edge, outline_of, split_sightings


def links(con: db.Database) -> dict[tuple[int, int], list]:
    """Photos of the same shelf, with alignments from first to second. A person's word is final."""
    found, refused = {}, set()
    for row in con.execute("SELECT subject_id, value, polarity FROM evidence WHERE subject_type = 'photo' "
                           "AND type = ? ORDER BY id", (SAME_SHELF,)):
        value = json.loads(row["value"])
        pair = (row["subject_id"], value["photo_id"])
        if row["polarity"] < 0:
            refused |= {pair, pair[::-1]}
        else:
            found[pair] = value["matrices"]
    return {pair: matrices for pair, matrices in found.items() if pair not in refused}


def in_focus(con: db.Database, photo_id: int) -> dict[int, list]:
    """Outlines of whole and cut-off books, without the blurred background."""
    split = split_sightings(con, photo_id)
    return {s: outline_of(con, s) for s in split.books + split.cut}


def top_work(con: db.Database, sighting_id: int) -> dict | None:
    works = belief.current(con, sighting_id, "work")
    return works[0] if works and works[0]["candidate"] != belief.OTHER else None


class Copies:
    """Which sightings are the same physical book. Worked out from current outlines, and kept until they change."""

    def __init__(self, con: db.Database, photo_path):
        self.con = con
        self.photo_path = photo_path
        self.lock = threading.Lock()
        self.pairs: dict[tuple, list[tuple[int, int]]] = {}

    def _paired(self, linked: dict[tuple[int, int], list]) -> list[tuple[int, int]]:
        def newest(photo_id):
            return tuple(self.con.execute(
                "SELECT (SELECT MAX(id) FROM model_run WHERE photo_id = :p AND stage = 'find'), (SELECT MAX(id) FROM evidence "
                "WHERE subject_type = 'sighting' AND model_run_id IS NULL AND subject_id IN "
                "(SELECT id FROM sighting WHERE photo_id = :p))", {"p": photo_id}).fetchone())
        state = {p: newest(p) for pair in linked for p in pair}
        fresh = {}
        for pair, matrices in linked.items():
            key = (pair, state[pair[0]], state[pair[1]])
            if key not in self.pairs:
                outlines = [in_focus(self.con, p) for p in pair]
                self.pairs[key] = same_books(*outlines, matrices, tuple(small_copy(self.photo_path(p)) for p in pair))
            fresh[key] = self.pairs[key]
        self.pairs = fresh
        return [pair for pairs in fresh.values() for pair in pairs]

    def current(self) -> "Seen":
        with self.lock:
            linked = links(self.con)
            pairs = self._paired(linked)
        return Seen(self.con, linked, self._grouped(pairs))

    def _grouped(self, pairs: list[tuple[int, int]]) -> dict[int, dict[int, int]]:
        """For each sighting seen elsewhere, every sighting of the same copy as {photo: sighting}."""
        photo_of = {r["id"]: r["photo_id"] for r in self.con.execute("SELECT id, photo_id FROM sighting")}
        groups: dict[int, dict[int, int]] = {}
        for s, t in pairs:
            first, second = (groups.get(x, {photo_of[x]: x}) for x in (s, t))
            # One copy cannot be in a photo twice, and two books read clearly as different titles are not one copy.
            if first is second or first.keys() & second.keys() or self._differ(s, t):
                continue
            joined = first | second
            groups |= dict.fromkeys(joined.values(), joined)
        return groups

    def _differ(self, s: int, t: int) -> bool:
        ours, theirs = top_work(self.con, s), top_work(self.con, t)
        return bool(ours and theirs and min(ours["p"], theirs["p"]) >= belief.SURE and ours["candidate"] != theirs["candidate"])


class Seen:
    """What the photos show between them, as things stand now."""

    def __init__(self, con: db.Database, linked: dict[tuple[int, int], list], groups: dict[int, dict[int, int]]):
        self.con = con
        self.linked = linked
        self.groups = groups
        self.whole_in: dict[int, set[int]] = {}

    def overlapping(self, photo_id: int) -> dict[int, int]:
        """Photos of the same shelf, and how many books each shares with this one."""
        others = {b if a == photo_id else a for a, b in self.linked if photo_id in (a, b)}
        mine = [g for s, g in self.groups.items() if g.get(photo_id) == s]
        return {other: sum(other in g for g in mine) for other in sorted(others)}

    def whole(self, photo_id: int, sighting_id: int) -> bool:
        if photo_id not in self.whole_in:
            outlines = {s: outline_of(self.con, s) for s in split_sightings(self.con, photo_id).books}
            self.whole_in[photo_id] = outlines.keys() - at_edge(outlines)
        return sighting_id in self.whole_in[photo_id]

    def best_view(self, photo_id: int, sighting_id: int) -> tuple[int, int]:
        """The photo and sighting that say most surely what this book is, whole ones first."""
        group = self.groups.get(sighting_id, {photo_id: sighting_id})
        return max(group.items(), key=lambda view: (self.whole(*view), (top_work(self.con, view[1]) or {"p": 0})["p"]))

    def cut_sides(self, photo_id: int) -> dict[str, int]:
        """How many books run off each side of a photo and are not seen whole in another."""
        outlines = in_focus(self.con, photo_id)
        sides = dict.fromkeys(("left", "top", "right", "bottom"), 0)
        for s in at_edge(outlines):
            if any(self.whole(*view) for view in self.groups.get(s, {}).items()):
                continue
            (x1, y1), (x2, y2) = np.min(outlines[s], axis=0), np.max(outlines[s], axis=0)
            gaps = {"left": x1, "top": y1, "right": photos.OUTLINE_SCALE - x2, "bottom": photos.OUTLINE_SCALE - y2}
            sides[min(gaps, key=gaps.get)] += 1
        return sides
