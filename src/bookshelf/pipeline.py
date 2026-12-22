"""Find books in a photo, read each one, then identify it. Each stage can be rerun alone."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

from . import belief, db, photos
from .llama import Runner
from .openlibrary import GOOD_MATCH, OpenLibrary, save_as_read, save_work, searchable
from .outline import NAME, Outliner, area, in_order, overlap, straighten

STAGES = ("find", "read", "identify")
SAME_OUTLINE_OVERLAP = 0.35
CROP_MARGIN = 0.02
UNMATCHED_SCORE = 0.6
MIN_CANDIDATE_SCORE = 0.6
AS_READ_SCORE, AS_READ_NO_AUTHOR_SCORE = 0.7, 0.65
EDGE = 8  # outlines this close to the photo's edge may be cut off by it
MAX_PARTIAL_LENGTH = 0.5  # as a share of the typical whole book in the same photo
STUTTER = re.compile(r"(.{1,4}?)\1{9,}", re.DOTALL)  # a model stuck repeating itself, not text on a book
MIN_OUTLINE_AREA = 20
MAX_TEXT = 200

READ_PROMPT_VERSION = "read-1"
READ_PROMPT = (
    "This crop shows one book spine or cover, possibly with slivers of its neighbours. Transcribe only the main book. "
    "Copy text exactly as printed, in its original language. Use an empty string for anything you cannot read: never "
    "guess. 'design' briefly notes colours, typography, logo, stickers and wear. Return JSON.")


def text_field(limit: int = MAX_TEXT) -> dict:
    return {"type": "string", "maxLength": limit}


READ_SCHEMA = {"type": "object", "properties": {
    "is_book": {"type": "boolean"}, "text": text_field(), "title": text_field(), "author": text_field(),
    "publisher": text_field(60), "design": text_field(120), "confidence": {"type": "number"}},
    "required": ["is_book", "text", "title", "author", "publisher", "design", "confidence"]}


def usable(quad: list[list[float]]) -> list[list[float]] | None:
    """Tidy four corners on a 0-1000 scale, or None if they do not make a usable outline."""
    points = [[round(min(photos.OUTLINE_SCALE, max(0, v)), 1) for v in point] for point in quad]
    convex = cv2.isContourConvex(np.float32(in_order(points)))
    return in_order(points) if convex and area(points) >= MIN_OUTLINE_AREA else None


def outline_of(con: db.Database, sighting_id: int) -> list[list[float]]:
    """Four corners. A person's latest outline wins; otherwise the latest model outline."""
    row = con.execute("SELECT value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND "
                      "type = 'outline' ORDER BY model_run_id IS NULL DESC, id DESC LIMIT 1", (sighting_id,)).fetchone()
    value = json.loads(row["value"])
    if "quad" in value:
        return value["quad"]
    x1, y1, x2, y2 = value["box"]  # how outlines were stored before they could lean
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def all_sightings(con: db.Database, photo_id: int) -> list[int]:
    return [r["id"] for r in con.execute("SELECT id FROM sighting WHERE photo_id = ? ORDER BY id", (photo_id,))]


def last_read(con: db.Database, sighting_id: int, source: str | None = None) -> tuple[int, dict] | None:
    """The latest text evidence and its fields, leaving out fields where the model only repeated itself."""
    row = con.execute("SELECT id, value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND "
                      "type = 'text' AND source = COALESCE(?, source) ORDER BY id DESC LIMIT 1", (sighting_id, source)).fetchone()
    if not row:
        return None
    return row["id"], {k: "" if isinstance(v, str) and STUTTER.search(v) else v for k, v in json.loads(row["value"]).items()}


def partial(outlines: dict[int, list], width: int, height: int) -> set[int]:
    """Short pieces cut off by the photo's edge, usually from the shelves above and below."""
    def length(quad):
        points = np.array(quad) * [width, height] / photos.OUTLINE_SCALE
        return max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[1] - points[2]))
    at_edge = {s for s, quad in outlines.items() if np.min(quad) <= EDGE or np.max(quad) >= photos.OUTLINE_SCALE - EDGE}
    whole = [length(quad) for s, quad in outlines.items() if s not in at_edge]
    if not whole:
        return set()
    return {s for s in at_edge if length(outlines[s]) < MAX_PARTIAL_LENGTH * np.median(whole)}


def split_sightings(con: db.Database, photo_id: int) -> tuple[list[int], list[int]]:
    """Books to work on, and partial ones to leave out unless a person has touched them."""
    found = latest_sightings(con, photo_id)
    photo = con.execute("SELECT width, height FROM photo WHERE id = ?", (photo_id,)).fetchone()
    cut = partial({s: outline_of(con, s) for s in found}, photo["width"], photo["height"])
    cut = {s for s in cut if not con.execute("SELECT 1 FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? "
                                             "AND model_run_id IS NULL", (s,)).fetchone()}
    return [s for s in found if s not in cut], sorted(cut)


def sightings_of(con: db.Database, photo_id: int) -> list[int]:
    return split_sightings(con, photo_id)[0]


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
    """Progress of one queued run, and how long the rest should take."""

    MIN_DONE_FOR_RATE = 3
    RECENT_RUNS = 100

    def __init__(self, stages: list[str], number: int):
        self.stages = stages
        self.number = number
        self.active = True
        self.error = None
        self.update("waiting")

    def update(self, stage: str, done: int = 0, total: int = 0) -> None:
        if done == 0:
            self.stage_started = time.monotonic()
        self.stage, self.done, self.total = stage, done, total

    def finish(self, error: str | None = None) -> None:
        self.active, self.error = False, error

    def seconds_left(self, pace) -> int | None:
        """pace(stage) gives past seconds per book. None until the number of books is known."""
        if self.stage not in ("read", "identify"):
            return None
        rate = pace(self.stage)
        if self.done >= self.MIN_DONE_FOR_RATE:
            rate = (time.monotonic() - self.stage_started) / self.done
        rates = [(rate, self.total - self.done)]
        if self.stage == "read" and "identify" in self.stages:
            rates.append((pace("identify"), self.total))
        return None if any(r is None for r, _ in rates) else round(sum(r * n for r, n in rates))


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

    def stop(self) -> None:
        self.stopping.set()
        self.runner.stop()

    def _check_running(self) -> None:
        if self.stopping.is_set():
            raise Stopping

    def unread(self, photo_id: int) -> list[int]:
        """Books never read, or whose outline has changed since."""
        return [s for s in sightings_of(self.con, photo_id) if self._older(
            "SELECT MAX(created_at) FROM model_run WHERE sighting_id = ? AND stage = 'read' AND error IS NULL",
            "SELECT created_at FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND type = 'outline' "
            "ORDER BY model_run_id IS NULL DESC, id DESC LIMIT 1", s)]

    def unidentified(self, photo_id: int) -> list[int]:
        """Books with no belief, or read since the last one."""
        return [s for s in sightings_of(self.con, photo_id) if self._older(
            "SELECT MAX(created_at) FROM belief WHERE subject_type = 'sighting' AND subject_id = ?",
            "SELECT MAX(created_at) FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND type = 'text'", s)]

    def _older(self, done_query: str, changed_query: str, sighting_id: int) -> bool:
        done, changed = (self.con.execute(q, (sighting_id,)).fetchone()[0] for q in (done_query, changed_query))
        return done is None or (changed is not None and done < changed)

    def remaining_stages(self, photo_id: int) -> list[str]:
        """What a first run of this photo still has to do, if the app was closed part-way."""
        if not self.con.execute("SELECT 1 FROM model_run WHERE photo_id = ? AND stage = 'find'", (photo_id,)).fetchone():
            return list(STAGES)
        if self.unread(photo_id):
            return ["read", "identify"]
        return ["identify"] if self.unidentified(photo_id) else []

    def photo_path(self, photo_id: int) -> Path:
        row = self.con.execute("SELECT file_hash FROM photo WHERE id = ?", (photo_id,)).fetchone()
        return photos.file_path(self.originals, row["file_hash"])

    def run(self, photo_id: int, model: str, stages=STAGES, sightings: list[int] | None = None, resume: bool = False, progress=lambda stage, done=0, total=0: None):
        """Run the chosen stages in order, for a whole photo or only some of its sightings."""
        belief.ensure_weight(self.con, f"model:{model}")
        if "find" in stages:
            progress("find")
            self.find(photo_id)
        if "read" in stages:
            progress("load")
            self.runner.load(model)
        targets = sightings or (self.unread if resume else lambda p: sightings_of(self.con, p))(photo_id)
        if "read" in stages:
            progress("read", 0, len(targets))
            image = photos.upright(self.photo_path(photo_id))
            with ThreadPoolExecutor(self.settings["runner"]["parallel"]) as pool:
                for done, _ in enumerate(pool.map(lambda s: self.read(image, photo_id, s, model), targets), 1):
                    progress("read", done, len(targets))
        if "identify" in stages:
            if resume:
                targets = self.unidentified(photo_id)
            progress("identify", 0, len(targets))
            with ThreadPoolExecutor(self.settings["lookup"]["parallel"]) as pool:
                for done, _ in enumerate(pool.map(lambda s: self.identify(photo_id, s, model), targets), 1):
                    progress("identify", done, len(targets))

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
        config = self.settings[{"find": "find", "read": "read", "identify": "lookup"}[stage]]
        return db.insert(self.con, "model_run", stage=stage, model=model, model_version=version,
                         settings=config, duration_s=round(time.monotonic() - started, 2), created_at=db.now(), **fields)

    def find(self, photo_id: int) -> None:
        started = time.monotonic()
        image = photos.upright(self.photo_path(photo_id))
        books = self.outliner.outline(image)
        scale = np.array([photos.OUTLINE_SCALE / image.width, photos.OUTLINE_SCALE / image.height])
        found = [b | {"quad": quad} for b in books if (quad := usable((np.array(b["quad"]) * scale).tolist()))]
        run = self._record("find", NAME, self.outliner.version(), started, method="find then trace", photo_id=photo_id,
                           raw_output=found)
        known = {s: outline_of(self.con, s) for s in all_sightings(self.con, photo_id)}
        for book in found:
            match = max(known, key=lambda s: overlap(known[s], book["quad"]), default=None)
            if match is not None and overlap(known[match], book["quad"]) >= SAME_OUTLINE_OVERLAP:
                del known[match]
            else:
                match = add_sighting(self.con, photo_id)
            add_evidence(self.con, match, "outline", {"quad": book["quad"]}, f"model:{NAME}", raw_score=book["score"],
                         model_run_id=run)

    def crop(self, image, sighting_id: int) -> bytes:
        """The book cut out along its outline and straightened."""
        scale = np.array([image.width, image.height]) / photos.OUTLINE_SCALE
        cut = straighten(np.asarray(image), np.array(outline_of(self.con, sighting_id)) * scale, CROP_MARGIN)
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
        title, author = seen["title"].strip(), seen["author"].strip()
        started, version = time.monotonic(), self.runner.version(model)
        fields = {"method": "catalogue search", "photo_id": photo_id, "sighting_id": sighting_id}
        try:
            docs = self.library.search(title, author) if title else []
        except (httpx.HTTPError, RuntimeError) as error:
            self._record("identify", model, version, started, error=repr(error), **fields)
            belief.revise(self.con, sighting_id)
            return
        run = self._record("identify", model, version, started, raw_output=docs, **fields)
        candidates = [({"work_id": save_work(self.con, d)}, round(d["score"], 4))
                      for d in docs if d["score"] >= MIN_CANDIDATE_SCORE]
        if searchable(title) and all(score < GOOD_MATCH for _, score in candidates):
            candidates.append(({"work_id": save_as_read(self.con, title, author)},
                               AS_READ_SCORE if author else AS_READ_NO_AUTHOR_SCORE))
        for value, score in candidates or [({belief.OTHER: True}, UNMATCHED_SCORE)]:
            evidence_id = add_evidence(self.con, sighting_id, "work", value, source, raw_score=score, model_run_id=run)
            db.insert(self.con, "evidence_link", evidence_id=evidence_id, based_on_evidence_id=text_id)
        belief.revise(self.con, sighting_id)
