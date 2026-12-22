"""Find books in a photo, read each one, then identify it. Each stage can be rerun alone."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from . import belief, db, photos
from .llama import Runner
from .openlibrary import OpenLibrary, save_work

STAGES = ("find", "read", "identify")
SAME_OUTLINE_OVERLAP = 0.5
CUT_OFF_SHARE = 0.7
WHOLE = (0.0, 0.0, 1.0, 1.0)
UNMATCHED_SCORE = 0.6
MIN_OUTLINE_SIDE = 3
MAX_TEXT = 200

FIND_PROMPT_VERSION = "find-1"
FIND_PROMPT = (
    "Find every book spine or book cover in this photo, left to right, then top to bottom. Include books too blurred "
    "or small to read. Ignore objects that are not books. For each, give bbox_2d as [x1, y1, x2, y2] on a 0-1000 "
    "scale. Return JSON.")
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


def find_schema(limit: int) -> dict:
    outline = {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}
    book = {"type": "object", "properties": {"bbox_2d": outline}, "required": ["bbox_2d"]}
    return {"type": "object", "required": ["books"],
            "properties": {"books": {"type": "array", "maxItems": limit, "items": book}}}


def parse_books(content: str) -> list[dict]:
    """Parse the answer, keeping complete entries if it was cut short."""
    try:
        return json.loads(content)["books"]
    except ValueError:
        end = content.rfind("}")
        return json.loads(content[: end + 1] + "]}")["books"] if end > 0 else []


def overlap(a: list[float], b: list[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def tiles(landscape: bool, config: dict) -> list[tuple[float, float, float, float]]:
    """Overlapping parts of a photo, as fractions of its width and height."""
    long, short, margin = config["tiles_long_side"], config["tiles_short_side"], config["tile_margin"]
    columns, rows = (long, short) if landscape else (short, long)
    return [(max(0, (c - margin) / columns), max(0, (r - margin) / rows),
             min(1, (c + 1 + margin) / columns), min(1, (r + 1 + margin) / rows))
            for r in range(rows) for c in range(columns)]


def from_tile(box: list[int], tile: tuple[float, float, float, float]) -> list[int]:
    left, top, right, bottom = tile
    return [round(left * photos.OUTLINE_SCALE + box[0] * (right - left)), round(top * photos.OUTLINE_SCALE + box[1] * (bottom - top)),
            round(left * photos.OUTLINE_SCALE + box[2] * (right - left)), round(top * photos.OUTLINE_SCALE + box[3] * (bottom - top))]


def mostly_inside(small: list[int], big: list[int]) -> bool:
    width = min(small[2], big[2]) - max(small[0], big[0])
    height = min(small[3], big[3]) - max(small[1], big[1])
    return width > 0 and height > 0 and width * height >= CUT_OFF_SHARE * (small[2] - small[0]) * (small[3] - small[1])


def without_cut_offs(boxes: list[list[int]]) -> list[list[int]]:
    """Neighbouring tiles both see books on their border: keep the fullest outline of each, in reading order."""
    kept: list[list[int]] = []
    for box in sorted(boxes, key=lambda b: (b[0] - b[2]) * (b[3] - b[1])):
        if not any(mostly_inside(box, k) for k in kept):
            kept.append(box)
    return [b for b in boxes if b in kept]


def usable(box: list[int]) -> list[int] | None:
    x1, y1, x2, y2 = (min(photos.OUTLINE_SCALE, max(0, v)) for v in box)
    return [x1, y1, x2, y2] if x2 - x1 >= MIN_OUTLINE_SIDE and y2 - y1 >= MIN_OUTLINE_SIDE else None


def outline_of(con: db.Database, sighting_id: int) -> list[float]:
    """A person's latest outline wins; otherwise the latest model outline."""
    row = con.execute("SELECT value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND "
                      "type = 'outline' ORDER BY model_run_id IS NULL DESC, id DESC LIMIT 1", (sighting_id,)).fetchone()
    return json.loads(row["value"])["box"]


def sightings_of(con: db.Database, photo_id: int) -> list[int]:
    return [r["id"] for r in con.execute("SELECT id FROM sighting WHERE photo_id = ? ORDER BY id", (photo_id,))]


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
        self.library = OpenLibrary(con, settings["lookup"])
        self.stopping = threading.Event()

    def stop(self) -> None:
        self.stopping.set()
        self.runner.stop()

    def _check_running(self) -> None:
        if self.stopping.is_set():
            raise Stopping

    def unread(self, photo_id: int) -> list[int]:
        return [r["id"] for r in self.con.execute(
            "SELECT id FROM sighting s WHERE photo_id = ? AND NOT EXISTS (SELECT 1 FROM model_run r WHERE "
            "r.sighting_id = s.id AND stage = 'read' AND error IS NULL) AND NOT EXISTS (SELECT 1 FROM belief b WHERE "
            "b.subject_type = 'sighting' AND b.subject_id = s.id) ORDER BY id", (photo_id,))]

    def unidentified(self, photo_id: int) -> list[int]:
        return [r["id"] for r in self.con.execute(
            "SELECT id FROM sighting s WHERE photo_id = ? AND NOT EXISTS (SELECT 1 FROM belief b WHERE "
            "b.subject_type = 'sighting' AND b.subject_id = s.id) ORDER BY id", (photo_id,))]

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

    def run(self, photo_id: int, model: str, stages=STAGES, sightings: list[int] | None = None, closer: bool = False,
            resume: bool = False, progress=lambda stage, done=0, total=0: None):
        """Run the chosen stages in order, for a whole photo or only some of its sightings."""
        belief.ensure_weight(self.con, f"model:{model}")
        if "find" in stages or "read" in stages:
            progress("load")
            self.runner.load(model)
        if "find" in stages:
            progress("find")
            self.find(photo_id, model, closer)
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

    def _record(self, stage: str, model: str, started: float, **fields) -> int:
        config = self.settings[{"find": "find", "read": "read", "identify": "lookup"}[stage]]
        return db.insert(self.con, "model_run", stage=stage, model=model, model_version=self.runner.version(model),
                         settings=config, duration_s=round(time.monotonic() - started, 2), created_at=db.now(), **fields)

    def find(self, photo_id: int, model: str, closer: bool = False) -> None:
        config = self.settings["find"]
        started = time.monotonic()
        image = photos.upright(self.photo_path(photo_id))
        parts = tiles(image.width > image.height, config) if closer else [WHOLE]
        side, limit, tokens = ((config["tile_image_long_side"], config["tile_max_books"], config["tile_max_tokens"])
                               if closer else (config["image_long_side"], config["max_books"], config["max_tokens"]))

        def look(part):
            pixels = [round(v * size) for v, size in zip(part, image.size * 2, strict=True)]
            return self.runner.ask(photos.jpeg(image.crop(pixels), side), FIND_PROMPT, find_schema(limit), tokens)

        with ThreadPoolExecutor(self.settings["runner"]["parallel"]) as pool:
            answers = list(pool.map(look, parts))
        run = self._record("find", model, started, method="tiles" if closer else "whole photo", photo_id=photo_id,
                           prompt_version=FIND_PROMPT_VERSION,
                           raw_output=[{"part": part, "answer": a} for part, a in zip(parts, answers, strict=True)])
        boxes = [box for part, answer in zip(parts, answers, strict=True)
                 for book in parse_books(answer["choices"][0]["message"]["content"])
                 if (box := usable(from_tile(book["bbox_2d"], part)))]
        known = {s: outline_of(self.con, s) for s in sightings_of(self.con, photo_id)}
        for box in without_cut_offs(boxes) if closer else boxes:
            match = max(known, key=lambda s: overlap(known[s], box), default=None)
            if match is None or overlap(known[match], box) < SAME_OUTLINE_OVERLAP:
                match = add_sighting(self.con, photo_id)
                known[match] = box
            add_evidence(self.con, match, "outline", {"box": box}, f"model:{model}", model_run_id=run)

    def read(self, image, photo_id: int, sighting_id: int, model: str) -> None:
        self._check_running()
        config = self.settings["read"]
        started = time.monotonic()
        crop = photos.jpeg(photos.crop(image, outline_of(self.con, sighting_id)), config["image_long_side"])
        fields = {"method": "crop", "photo_id": photo_id, "sighting_id": sighting_id,
                  "prompt_version": READ_PROMPT_VERSION}
        try:
            answer = self.runner.ask(crop, READ_PROMPT, READ_SCHEMA, config["max_tokens"])
        except httpx.HTTPError as error:
            self._check_running()
            self._record("read", model, started, error=repr(error), **fields)
            return
        try:
            seen = json.loads(answer["choices"][0]["message"]["content"])
        except ValueError:
            self._record("read", model, started, raw_output=answer, error="answer was cut short", **fields)
            return
        run = self._record("read", model, started, raw_output=answer, **fields)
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
        row = self.con.execute("SELECT id, value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND "
                               "type = 'text' AND source = ? ORDER BY id DESC LIMIT 1", (sighting_id, source)).fetchone()
        if not row:
            belief.revise(self.con, sighting_id)
            return
        seen = json.loads(row["value"])
        title, author = seen["title"].strip(), seen["author"].strip()
        started = time.monotonic()
        fields = {"method": "open library search", "photo_id": photo_id, "sighting_id": sighting_id}
        try:
            docs = self.library.search(title, author) if title else []
        except (httpx.HTTPError, RuntimeError) as error:
            self._record("identify", model, started, error=repr(error), **fields)
            belief.revise(self.con, sighting_id)
            return
        run = self._record("identify", model, started, raw_output=docs, **fields)
        candidates = [({"work_id": save_work(self.con, d)}, round(d["score"], 4)) for d in docs]
        for value, score in candidates or [({belief.OTHER: True}, UNMATCHED_SCORE)]:
            evidence_id = add_evidence(self.con, sighting_id, "work", value, source, raw_score=score, model_run_id=run)
            db.insert(self.con, "evidence_link", evidence_id=evidence_id, based_on_evidence_id=row["id"])
        belief.revise(self.con, sighting_id)
