"""Find books in a photo, match it to photos of the same shelf, read each book, then identify it.

Each stage can be rerun alone. Lookups have their own queue, so a slow catalogue does not hold up reading.
"""

import itertools
import json
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import httpx
import numpy as np
from PIL import Image

from . import belief, db, overlaps, photos
from .llama import Runner
from .openlibrary import (
    GOOD_MATCH,
    OpenLibrary,
    is_publisher,
    save_as_read,
    save_work,
    searchable,
    title_beside_author,
)
from .outline import NAME, Outliner, area, blurs, in_order, overlap, straighten

STAGES = ("find", "match", "read", "identify")
SAME_SHELF = "same_shelf"
HIDDEN_COLOUR = (128, 128, 128)
MAX_COMPARED = 200  # photos to compare a new one with, latest first
SAME_OUTLINE_OVERLAP = 0.35
BOOKS_BETWEEN_PAUSES = 8
BARELY_MOVED = 0.85  # an outline this close to the one last read needs no new reading
CROP_MARGIN = 0.02
UNMATCHED_SCORE = 0.6
NO_TITLE_SCORE = 0.85  # enough to doubt another model, which may have made up a famous title for a book nobody can read
MIN_CANDIDATE_SCORE = 0.6
AS_READ_SCORE, AS_READ_NO_AUTHOR_SCORE = 0.7, 0.65
EDGE = 8  # outlines this close to the photo's edge may be cut off by it
MAX_PARTIAL_LENGTH = 0.5  # as a share of the typical whole book in the same photo
OUT_OF_FOCUS = 1.6  # edges wider than this are behind or in front of what the photo is of
STUTTER = re.compile(r"(.{1,4}?)\1{9,}", re.DOTALL)  # a model stuck repeating itself, not text on a book
MIN_OUTLINE_AREA = 20
MAX_TEXT = 200

READ_PROMPT_VERSION = "read-2"
MATCHING = "+match-3"  # change when better matching is worth looking up unsure books again
READ_PROMPT = (
    "This crop shows the spine or cover of one book, magazine or other publication, possibly with slivers of its "
    "neighbours. Transcribe only the main one. "
    "Copy text exactly as printed, in its original language. Use an empty string for anything you cannot read: never "
    "guess. 'kind' is 'periodical' only for a magazine, journal or zine that comes out in issues, and 'issue' is then its "
    "printed volume, number or date; for a book leave 'issue' empty. 'is_publication' is false only if this is neither a "
    "book nor a periodical, such as a sign or a bookend. 'design' briefly notes colours, typography, logo, stickers and wear. Return JSON.")


BOOK, PERIODICAL = "book", "periodical"


def text_field(limit: int = MAX_TEXT) -> dict:
    return {"type": "string", "maxLength": limit}


READ_SCHEMA = {"type": "object", "properties": {
    "is_publication": {"type": "boolean"}, "kind": {"enum": [BOOK, PERIODICAL]}, "issue": text_field(60), "text": text_field(), "title": text_field(), "author": text_field(),
    "publisher": text_field(60), "design": text_field(120), "confidence": {"type": "number"}},
    "required": ["is_publication", "kind", "issue", "text", "title", "author", "publisher", "design", "confidence"]}


def with_issue(title: str, issue: str) -> str:
    """Each issue of a magazine is a different thing to own."""
    issue = issue.strip()
    return f"{title}, {issue}" if title and issue and issue.lower() not in title.lower() else title


def usable(quad: list[list[float]]) -> list[list[float]] | None:
    """Tidy four corners on a 0-1000 scale, or None if they do not make a usable outline."""
    points = [[round(min(photos.OUTLINE_SCALE, max(0, v)), 1) for v in point] for point in quad]
    convex = cv2.isContourConvex(np.float32(in_order(points)))
    return in_order(points) if convex and area(points) >= MIN_OUTLINE_AREA else None


def outline_of(con: db.Database, sighting_id: int, before: str = "9999") -> list[list[float]]:
    """Four corners. A person's latest outline wins; otherwise the latest model outline. Can look back in time."""
    row = con.execute("SELECT value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND "
                      "type = 'outline' ORDER BY created_at <= ? DESC, model_run_id IS NULL DESC, id DESC LIMIT 1",
                      (sighting_id, before)).fetchone()
    value = json.loads(row["value"])
    if "quad" in value:
        return value["quad"]
    x1, y1, x2, y2 = value["box"]  # how outlines were stored before they could lean
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def covers_of(con: db.Database, sighting_id: int) -> list[int]:
    """What a person has said is in front of this book. The latest word on each counts."""
    latest = {json.loads(r["value"])["sighting_id"]: r["polarity"] for r in con.execute(
        "SELECT value, polarity FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND type = ? ORDER BY id",
        (sighting_id, belief.COVERED_BY))}
    return [s for s, polarity in latest.items() if polarity > 0]


def all_sightings(con: db.Database, photo_id: int) -> list[int]:
    return [r["id"] for r in con.execute("SELECT id FROM sighting WHERE photo_id = ? ORDER BY id", (photo_id,))]


def last_read(con: db.Database, sighting_id: int, source: str | None = None) -> tuple[int, dict] | None:
    """The latest text evidence and its fields, leaving out fields where the model only repeated itself."""
    row = con.execute("SELECT id, value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND "
                      "type = 'text' AND source = COALESCE(?, source) ORDER BY id DESC LIMIT 1", (sighting_id, source)).fetchone()
    if not row:
        return None
    return row["id"], {k: "" if isinstance(v, str) and STUTTER.search(v) else v for k, v in json.loads(row["value"]).items()}


def at_edge(outlines: dict[int, list]) -> set[int]:
    return {s for s, quad in outlines.items() if np.min(quad) <= EDGE or np.max(quad) >= photos.OUTLINE_SCALE - EDGE}


def partial(outlines: dict[int, list], width: int, height: int) -> set[int]:
    """Short pieces cut off by the photo's edge, usually from the shelves above and below."""
    def length(quad):
        points = np.array(quad) * [width, height] / photos.OUTLINE_SCALE
        return max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[1] - points[2]))
    cut = at_edge(outlines)
    whole = [length(quad) for s, quad in outlines.items() if s not in cut]
    if not whole:
        return set()
    return {s for s in cut if length(outlines[s]) < MAX_PARTIAL_LENGTH * np.median(whole)}


def out_of_focus(con: db.Database, sightings: list[int]) -> set[int]:
    """Blurred outlines in a photo that has something sharp. If all is blurred, the photo is just shaky."""
    blur = {s: con.execute("SELECT json_extract(value, '$.blur') FROM evidence WHERE subject_type = 'sighting' AND "
                           "subject_id = ? AND type = 'outline' AND model_run_id IS NOT NULL ORDER BY id DESC LIMIT 1",
                           (s,)).fetchone() for s in sightings}
    known = {s: row[0] for s, row in blur.items() if row and row[0] is not None}
    blurred = {s for s, width in known.items() if width > OUT_OF_FOCUS}
    return blurred if len(blurred) < len(known) else set()


class Split(NamedTuple):
    """What was outlined in a photo. Only books are read and tracked, plus anything a person has touched."""
    books: list[int]
    cut: list[int]
    background: list[int]


def split_sightings(con: db.Database, photo_id: int) -> Split:
    found = latest_sightings(con, photo_id)
    touched = {s for s in found if con.execute("SELECT 1 FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? "
                                               "AND model_run_id IS NULL", (s,)).fetchone()}
    background = out_of_focus(con, found) - touched
    photo = con.execute("SELECT width, height FROM photo WHERE id = ?", (photo_id,)).fetchone()
    cut = partial({s: outline_of(con, s) for s in found if s not in background}, photo["width"], photo["height"]) - touched
    books = [s for s in found if s not in cut | background]
    if len(background) > len(books):  # a photo of a few books in front of others, whose edges do not matter
        cut, background = set(), background | cut
    return Split(books, sorted(cut), sorted(background))


def sightings_of(con: db.Database, photo_id: int) -> list[int]:
    return split_sightings(con, photo_id).books


def latest_sightings(con: db.Database, photo_id: int) -> list[int]:
    """Books outlined by the latest run, plus any a person has touched. Older outlines stay stored but are not shown."""
    return [r["id"] for r in con.execute(
        "SELECT id FROM sighting s WHERE photo_id = ? AND EXISTS (SELECT 1 FROM evidence e WHERE "
        "e.subject_type = 'sighting' AND e.subject_id = s.id AND (e.model_run_id IS NULL OR (e.type = 'outline' AND "
        "e.model_run_id = (SELECT MAX(id) FROM model_run WHERE photo_id = s.photo_id AND stage = 'find')))) ORDER BY id",
        (photo_id,))]


def add_sighting(con: db.Database, photo_id: int) -> int:
    copy_id = db.insert(con, "copy", notes=None)
    return db.insert(con, "sighting", photo_id=photo_id, copy_id=copy_id, created_at=db.now())


def add_evidence(con, sighting_id: int, kind: str, value: dict, source: str, *, polarity: int = 1, **extra) -> int:
    return db.insert(con, "evidence", subject_type="sighting", subject_id=sighting_id, type=kind, value=value,
                     polarity=polarity, source=source, created_at=db.now(), **extra)


class Stopping(Exception):
    """The app is closing; unfinished work resumes at the next start."""


class Job:
    """Progress of one queued run, and how long the rest should take. Reading and lookups advance side by side."""

    MIN_DONE_FOR_RATE = 3
    RECENT_RUNS = 100
    WAITING, LOADING = "waiting", "load"

    def __init__(self, stages: list[str], number: int, priority: int = 0):
        self.stages = stages
        self.priority = priority
        self.number = number
        self.active = True
        self.loading = False
        self.error = None
        self.counts: dict[str, tuple[int, int]] = {}
        self.started: dict[str, float] = {}

    def update(self, stage: str, done: int = 0, total: int = 0) -> None:
        self.loading = stage == self.LOADING
        if not self.loading:
            self.started.setdefault(stage, time.monotonic())
            self.counts[stage] = (done, total)

    @property
    def stage(self) -> str:
        """The first stage with work left, which is what holds up the rest."""
        if self.loading:
            return self.LOADING
        if not self.counts:
            return self.WAITING
        return next((s for s in self.stages if s not in self.counts or self.counts[s][0] < self.counts[s][1]), self.stages[-1])

    @property
    def done(self) -> int:
        return self.counts.get(self.stage, (0, 0))[0]

    @property
    def total(self) -> int:
        return self.counts.get(self.stage, (0, 0))[1]

    def finish(self, error: str | None = None) -> None:
        self.active, self.error = False, error

    def seconds_left(self, pace) -> int | None:
        """pace(stage) gives past seconds per book. None until the number of books is known."""
        books = [s for s in ("read", "identify") if s in self.stages]
        if not books or any(s not in self.counts for s in books):
            return None
        left = []
        for stage in books:
            done, total = self.counts[stage]
            rate = pace(stage)
            if done >= self.MIN_DONE_FOR_RATE:
                rate = (time.monotonic() - self.started[stage]) / done
            if rate is None:
                return None
            left.append(rate * (total - done))
        return round(max(left))


class Pipeline:
    def __init__(self, con: db.Database, settings: dict, root: Path):
        self.con = con
        self.settings = settings
        self.originals = root / settings["data_dir"] / "originals"
        self.crops = root / settings["data_dir"] / "crops"
        self.runner = Runner(settings, root)
        self.outliner = Outliner(settings, root)
        self.library = OpenLibrary(con, settings["lookup"], settings["google_books"])
        self.stopping = threading.Event()
        self.lookups = ThreadPoolExecutor(settings["lookup"]["parallel"])

    def stop(self) -> None:
        self.stopping.set()
        self.lookups.shutdown(wait=False, cancel_futures=True)
        self.runner.stop()

    def _check_running(self) -> None:
        if self.stopping.is_set():
            raise Stopping

    def unread(self, photo_id: int) -> list[int]:
        """Books never read, or whose outline has clearly changed since."""
        return [s for s in sightings_of(self.con, photo_id) if (read := self._read_at(s)) is None or self._moved(s, read)]

    def _read_at(self, sighting_id: int, model: str | None = None) -> str | None:
        return self.con.execute("SELECT MAX(created_at) FROM model_run WHERE sighting_id = ? AND stage = 'read' AND error IS "
                                "NULL AND model = COALESCE(?, model)", (sighting_id, model)).fetchone()[0]

    def _moved(self, sighting_id: int, since: str) -> bool:
        return overlap(outline_of(self.con, sighting_id, since), outline_of(self.con, sighting_id)) < BARELY_MOVED

    def unidentified(self, photo_id: int) -> list[int]:
        """Books with no belief, read since the last one, or left unsure by an older way of matching or a failed lookup."""
        def waiting(sighting_id):
            known, read = self.con.execute(
                "SELECT (SELECT MAX(created_at) FROM belief WHERE subject_type = 'sighting' AND subject_id = :s), (SELECT "
                "MAX(created_at) FROM evidence WHERE subject_type = 'sighting' AND subject_id = :s AND type = 'text')",
                {"s": sighting_id}).fetchone()
            if known is None or (read is not None and known < read):
                return True
            last = self.con.execute("SELECT model_version, error FROM model_run WHERE sighting_id = ? AND stage = 'identify' "
                                    "ORDER BY id DESC LIMIT 1", (sighting_id,)).fetchone()
            return bool(last and (last["error"] or not last["model_version"].endswith(MATCHING)) and self.unsure(sighting_id))
        return [s for s in sightings_of(self.con, photo_id) if waiting(s)]

    def unsure(self, sighting_id: int) -> bool:
        """Neither the models nor a person have said what this is."""
        best = next(iter(belief.current(self.con, sighting_id, "work")), None)
        found = best and best["candidate"] != belief.OTHER and best["p"] >= belief.SURE
        not_a_book = any(c["candidate"] == belief.NO and c["p"] > 0.5 for c in belief.current(self.con, sighting_id, "is_book"))
        return not found and not not_a_book and belief.answer(self.con, sighting_id) is None

    def worth_a_second_look(self, photo_id: int) -> list[int]:
        """Unsure books the second model has not tried yet as they are now outlined, if there is one."""
        model = self.settings["second_model"]
        if not model or model == self.settings["default_model"] or not self.runner.available(model):
            return []
        tried = {r["sighting_id"] for r in self.con.execute(
            "SELECT DISTINCT sighting_id FROM model_run r WHERE photo_id = ? AND stage = 'identify' AND model = ? AND NOT EXISTS (SELECT 1 "
            "FROM evidence WHERE subject_type = 'sighting' AND subject_id = r.sighting_id AND model_run_id IS NULL AND "
            "type IN ('outline', ?) AND created_at > r.created_at)", (photo_id, model, belief.COVERED_BY))}
        def stale(sighting_id):
            read = self._read_at(sighting_id, model)
            return read is not None and self._moved(sighting_id, read)
        return [s for s in sightings_of(self.con, photo_id) if (s not in tried or stale(s)) and self.unsure(s)]

    def remaining_stages(self, photo_id: int) -> list[str]:
        """What this photo still needs: work the app was closed during, or outlines or shelf links from an older method."""
        def up_to_date(stage, version):
            last = self.con.execute("SELECT model_version FROM model_run WHERE photo_id = ? AND stage = ? ORDER BY id DESC "
                                    "LIMIT 1", (photo_id, stage)).fetchone()
            return bool(last and last["model_version"] == version)
        match = [] if up_to_date("match", overlaps.VERSION) else ["match"]
        if not up_to_date("find", self.outliner.version()):
            return [s for s in STAGES if s != "match" or match]
        if self.unread(photo_id):
            return [*match, "read", "identify"]
        return [*match, "identify"] if self.unidentified(photo_id) else match

    def photo_path(self, photo_id: int) -> Path:
        row = self.con.execute("SELECT file_hash FROM photo WHERE id = ?", (photo_id,)).fetchone()
        return photos.file_path(self.originals, row["file_hash"])

    def run(self, photo_id: int, model: str, stages=STAGES, sightings: list[int] | None = None, resume: bool = False,
            progress=lambda stage, done=0, total=0: None, pause=lambda: None) -> list[Future]:
        """Run the chosen stages for a whole photo, or only some of its books. Returns lookups that may still be going.

        pause is called between batches of books, so that more urgent work can go first.
        """
        belief.ensure_weight(self.con, f"model:{model}")
        for stage, work in (("find", self.find), ("match", self.match)):
            if stage in stages:
                progress(stage, 0, 1)
                work(photo_id)
                progress(stage, 1, 1)
        books = sightings or sightings_of(self.con, photo_id)
        reading = [] if "read" not in stages else self.unread(photo_id) if resume and not sightings else books
        looking = [] if "identify" not in stages else self.unidentified(photo_id) if resume and not sightings else books
        ready = [s for s in looking if s not in reading]
        lookups, done, lock = [], 0, threading.Lock()
        total = len(ready) + (len(reading) if "identify" in stages else 0)

        def look_up(sighting_id):
            nonlocal done
            self.identify(photo_id, sighting_id, model)
            with lock:
                done += 1
                progress("identify", done, total)
        if reading:
            progress("load")
            pause()
            self.runner.load(model)
            progress("read", 0, len(reading))
        if "identify" in stages:
            progress("identify", 0, total)
            lookups += [self.lookups.submit(look_up, s) for s in ready]
        if reading:
            image = photos.upright(self.photo_path(photo_id))
            count = 0
            with ThreadPoolExecutor(self.settings["runner"]["parallel"]) as pool:
                for batch in itertools.batched(reading, BOOKS_BETWEEN_PAUSES):
                    if count:
                        pause()
                        self.runner.load(model)  # urgent work may have used another model
                    for sighting_id in pool.map(lambda s: self.read(image, photo_id, s, model) or s, batch):
                        count += 1
                        progress("read", count, len(reading))
                        if "identify" in stages:
                            lookups.append(self.lookups.submit(look_up, sighting_id))
        return lookups

    def pace(self, stage: str) -> float | None:
        """Recent seconds per book, allowing for several being handled at once."""
        row = self.con.execute(
            "SELECT AVG(duration_s) AS seconds FROM (SELECT duration_s FROM model_run WHERE stage = ? AND error IS NULL "
            "ORDER BY id DESC LIMIT ?)", (stage, Job.RECENT_RUNS)).fetchone()
        parallel = self.settings["runner" if stage == "read" else "lookup"]["parallel"]
        if row["seconds"] is None:
            return self.settings["lookup"]["min_interval_s"] if stage == "identify" else None
        return row["seconds"] / parallel

    def _record(self, stage: str, model: str, version: str, started: float, **fields) -> int:
        config = self.settings[{"find": "find", "match": "find", "read": "read", "identify": "lookup"}[stage]]
        return db.insert(self.con, "model_run", stage=stage, model=model, model_version=version,
                         settings=config, duration_s=round(time.monotonic() - started, 2), created_at=db.now(), **fields)

    def find(self, photo_id: int) -> None:
        started = time.monotonic()
        image = photos.upright(self.photo_path(photo_id))
        books = self.outliner.outline(image)
        scale = np.array([photos.OUTLINE_SCALE / image.width, photos.OUTLINE_SCALE / image.height])
        measured = zip(books, blurs(image, [b["quad"] for b in books]), strict=True)
        found = [b | {"quad": quad, "blur": blur} for b, blur in measured
                 if (quad := usable((np.array(b["quad"]) * scale).tolist()))]
        run = self._record("find", NAME, self.outliner.version(), started, method="find then trace", photo_id=photo_id,
                           raw_output=found)
        known = {s: outline_of(self.con, s) for s in all_sightings(self.con, photo_id)}
        for book in found:
            match = max(known, key=lambda s: overlap(known[s], book["quad"]), default=None)
            if match is not None and overlap(known[match], book["quad"]) >= SAME_OUTLINE_OVERLAP:
                del known[match]
            else:
                match = add_sighting(self.con, photo_id)
            add_evidence(self.con, match, "outline", {"quad": book["quad"], "blur": book["blur"]}, f"model:{NAME}",
                         raw_score=book["score"], model_run_id=run)

    def match(self, photo_id: int) -> None:
        """Look for earlier photos of the same shelf. Pictures never change, so each pair is compared once per version."""
        started = time.monotonic()
        def photo(row_id):
            return self.con.execute("SELECT id, width, height FROM photo WHERE id = ?", (row_id,)).fetchone()
        ours, found, compared = photo(photo_id), [], []
        for row in self.con.execute("SELECT id FROM photo WHERE id < ? ORDER BY id DESC LIMIT ?", (photo_id, MAX_COMPARED)).fetchall():
            self._check_running()
            theirs = photo(row["id"])
            matrices, matches = overlaps.align(self.photo_path(photo_id), self.photo_path(theirs["id"]))
            compared.append([theirs["id"], matches])
            if matrices:
                found.append({"photo_id": theirs["id"], "matches": matches, "matrices": [overlaps.between_outlines(
                    m, (ours["width"], ours["height"]), (theirs["width"], theirs["height"])) for m in matrices]})
        run = self._record("match", overlaps.NAME, overlaps.VERSION, started, method="matching details", photo_id=photo_id,
                           raw_output=compared)
        for value in found:
            db.insert(self.con, "evidence", subject_type="photo", subject_id=photo_id, type=SAME_SHELF, value=value, polarity=1,
                      source=f"model:{overlaps.NAME}", model_run_id=run, created_at=db.now())

    def crop(self, image, sighting_id: int) -> bytes:
        """The book cut out along its outline and straightened, with anything in front of it blanked."""
        scale = np.array([image.width, image.height]) / photos.OUTLINE_SCALE
        pixels, covers = np.asarray(image), covers_of(self.con, sighting_id)
        if covers:
            pixels = pixels.copy()
        for cover in covers:
            cv2.fillConvexPoly(pixels, np.int32(np.array(outline_of(self.con, cover)) * scale), HIDDEN_COLOUR)
        cut = straighten(pixels, np.array(outline_of(self.con, sighting_id)) * scale, CROP_MARGIN)
        return photos.jpeg(Image.fromarray(cut), self.settings["read"]["image_long_side"])

    def read(self, image, photo_id: int, sighting_id: int, model: str) -> None:
        self._check_running()
        config = self.settings["read"]
        started = time.monotonic()
        crop, version = self.crop(image, sighting_id), self.runner.version(model)
        fields = {"method": "crop", "photo_id": photo_id, "sighting_id": sighting_id,
                  "prompt_version": READ_PROMPT_VERSION}
        try:
            answer = self.runner.ask(crop, READ_PROMPT, READ_SCHEMA, config["max_tokens"])
        except httpx.HTTPError as error:
            self._check_running()
            self._record("read", model, version, started, error=repr(error), **fields)
            return
        try:
            seen = json.loads(answer["choices"][0]["message"]["content"])
            seen["is_book"] = seen.pop("is_publication")  # magazines are tracked just as books are
        except ValueError:
            self._record("read", model, version, started, raw_output=answer, error="answer was cut short", **fields)
            return
        run = self._record("read", model, version, started, raw_output=answer, **fields)
        source = f"model:{model}"
        text = add_evidence(self.con, sighting_id, "text", seen, source, raw_score=seen["confidence"], model_run_id=run)
        verdict = add_evidence(self.con, sighting_id, "is_book", {"is_book": belief.YES if seen["is_book"] else belief.NO},
                               source, raw_score=0.8, model_run_id=run)
        crop_hash = photos.store(self.crops, crop)
        for evidence_id in (text, verdict):
            db.insert(self.con, "evidence_link", evidence_id=evidence_id, crop_hash=crop_hash)

    def identify(self, photo_id: int, sighting_id: int, model: str) -> None:
        self._check_running()
        source = f"model:{model}"
        read = last_read(self.con, sighting_id, source)
        if not read:
            belief.revise(self.con, sighting_id)
            return
        text_id, seen = read
        author = "" if is_publisher(seen["author"]) else seen["author"].strip()
        title = title_beside_author(seen["title"].strip(), author, seen["text"])
        started, version = time.monotonic(), self.runner.version(model) + MATCHING
        fields = {"method": "catalogue search", "photo_id": photo_id, "sighting_id": sighting_id}
        try:
            # The catalogues list books. A magazine's name there is usually some other book.
            periodical = seen.get("kind") == PERIODICAL and not author
            docs = self.library.search(title, author, seen["text"]) if title and not periodical else []
        except (httpx.HTTPError, RuntimeError) as error:
            self._record("identify", model, version, started, error=repr(error), **fields)
            belief.revise(self.con, sighting_id)
            return
        run = self._record("identify", model, version, started, raw_output=docs, **fields)
        candidates = [({"work_id": save_work(self.con, d)}, round(d["score"], 4))
                      for d in docs if d["score"] >= MIN_CANDIDATE_SCORE]
        if periodical:
            title, author = with_issue(title, seen["issue"]), ""
        if searchable(title) and all(score < GOOD_MATCH for _, score in candidates):
            candidates.append(({"work_id": save_as_read(self.con, title, author)},
                               AS_READ_SCORE if author else AS_READ_NO_AUTHOR_SCORE))
        for value, score in candidates or [({belief.OTHER: True}, UNMATCHED_SCORE if searchable(title) else NO_TITLE_SCORE)]:
            evidence_id = add_evidence(self.con, sighting_id, "work", value, source, raw_score=score, model_run_id=run)
            db.insert(self.con, "evidence_link", evidence_id=evidence_id, based_on_evidence_id=text_id)
        belief.revise(self.con, sighting_id)
