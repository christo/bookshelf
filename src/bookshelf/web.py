import hashlib
import io
import itertools
import json
import re
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Literal

import httpx
import zxingcpp
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import belief, db, photos
from .copies import Copies, Seen, top_work
from .history import Sites, save_place, versions
from .openlibrary import AS_READ, save_edition, save_work, valid_isbn
from .outline import area, reading_order, shared_area, visible
from .pipeline import (
    SAME_SHELF,
    STAGES,
    Job,
    Pipeline,
    add_evidence,
    add_sighting,
    covers_of,
    last_read,
    latest_sightings,
    outline_of,
    sightings_of,
    split_sightings,
    usable,
    with_issue,
)
from .places import MapNames, known_nearby
from .work import BACKGROUND, URGENT, Worker

DATABASE = "bookshelf.sqlite"
VIEW_LONG_SIDE = 2000
THUMB_LONG_SIDE = 400
REGION_LONG_SIDE = 1600
REGION_LIMIT = 3000  # editing near an edge shows a little beyond the photo
MAX_UPLOAD_BYTES = 60 * 1024 * 1024
# Browsers cannot send this header across sites without permission, which blocks forged requests.
APP_HEADER = "x-bookshelf"
VERSION_HEADER = "X-Bookshelf-Version"
OUTDATED_PAGE = "Bookshelf has been updated. Please reload this page in your browser."
BARCODE_SCORE = 0.97
MIN_COVERED = 0.03  # neighbours whose outlines only graze are not in front
HOME = "home"
TIME_PATTERNS = {
    "exact": r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?(\.\d+)?([+-]\d\d:\d\d|Z)?",
    "day": r"\d{4}-\d\d-\d\d", "month": r"\d{4}-\d\d", "year": r"\d{4}", "unknown": r""}


class TimeEdit(BaseModel):
    precision: Literal["exact", "day", "month", "year", "unknown"]
    taken_at: str = ""


class LocationEdit(BaseModel):
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    accuracy_m: float | None = Field(None, ge=0)
    place_name: str = Field("", max_length=200)
    place_type: Literal["home", "street library", "bookshop", "public library", "unknown"] = "unknown"
    source: Literal["user", "device"] = "user"


class RunRequest(BaseModel):
    model: str
    stages: list[Literal["find", "match", "read", "identify"]] = list(STAGES)
    sighting_id: int | None = None


class SameShelf(BaseModel):
    photo_id: int


class Outline(BaseModel):
    quad: list[tuple[float, float]] = Field(min_length=4, max_length=4)


class Verdict(BaseModel):
    kind: Literal["work", "is_book"]
    polarity: Literal[-1, 1] = 1
    work_id: int | None = None
    work_key: str | None = None
    title: str = Field("", max_length=500)
    authors: str = Field("", max_length=500)
    issue: str = Field("", max_length=60)
    cannot_tell: bool = False
    is_book: Literal["yes", "no"] = "yes"
    thing: Literal["poster", "photo", "sign", "bookend", "something else"] | None = None
    suggestion_visible: bool = True


class Cover(BaseModel):
    sighting_id: int
    covers: bool


class Isbn(BaseModel):
    isbn: str


def code_version() -> str:
    """Changes whenever the app's code does, so pages left open know to reload."""
    source = Path(str(files("bookshelf")))
    code = sorted(p for p in source.rglob("*") if p.suffix in (".py", ".js", ".css", ".html"))
    return hashlib.sha256(b"".join(p.read_bytes() for p in code)).hexdigest()[:12]


def create_app(settings: dict, root: Path) -> FastAPI:
    con = db.Database(root / settings["data_dir"] / DATABASE)
    db.initialise(con, settings["operator"])
    belief.ensure_weight(con, db.OPERATOR, belief.OPERATOR_WEIGHT)
    pipeline = Pipeline(con, settings, root)
    map_names = MapNames(con, settings["map"], settings["lookup"]["user_agent"])
    worker = Worker()
    jobs: dict[int, Job] = {}
    book_jobs: dict[int, Job] = {}
    second_looks: dict[int, Job] = {}
    numbers = itertools.count()
    batch_start = 0  # the queue shown covers work added since it was last empty
    copies = Copies(con, pipeline.photo_path)
    write_lock = threading.Lock()
    version = code_version()

    @asynccontextmanager
    async def lifespan(_):
        for photo in con.execute("SELECT id FROM photo ORDER BY id DESC").fetchall():
            if stages := pipeline.remaining_stages(photo["id"]):
                start(photo["id"], RunRequest(model=settings["default_model"], stages=stages), resume=True)
            else:
                look_again(photo["id"])
        yield
        worker.stop()
        pipeline.stop()

    app = FastAPI(title="Bookshelf", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.pipeline, app.state.map_names = pipeline, map_names

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD") and APP_HEADER not in request.headers:
            return JSONResponse({"detail": f"Missing {APP_HEADER} header"}, httpx.codes.FORBIDDEN)
        response = await call_next(request)
        # Pages too old to send their version cannot update themselves, so say what to do.
        if (request.url.path.startswith("/api/") and VERSION_HEADER not in request.headers
                and request.method == "GET" and response.headers.get("content-type") == "application/json"):
            response = JSONResponse({"detail": OUTDATED_PAGE}, httpx.codes.CONFLICT)
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers[VERSION_HEADER] = version
        if not request.url.path.startswith("/api/images/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings["server"]["allowed_hosts"])

    def need(table: str, row_id: int):
        row = con.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
        if not row:
            raise HTTPException(httpx.codes.NOT_FOUND, f"No such {table}")
        return row

    def rows(sql: str, *args) -> list[dict]:
        return [dict(r) for r in con.execute(sql, args)]

    def start(photo_id: int, request: RunRequest, resume: bool = False) -> None:
        if request.model not in settings["models"]:
            raise HTTPException(httpx.codes.BAD_REQUEST, "Unknown model")
        queue, key = (book_jobs, request.sighting_id) if request.sighting_id else (jobs, photo_id)
        if key in queue and queue[key].active:
            raise HTTPException(httpx.codes.CONFLICT, "Already being processed")
        enqueue(queue, key, photo_id, request, [request.sighting_id] if request.sighting_id else None, resume)

    def look_again(photo_id: int) -> None:
        """In the background, let the second model read what the first left unsure."""
        books = pipeline.worth_a_second_look(photo_id)
        if books and not (photo_id in second_looks and second_looks[photo_id].active):
            enqueue(second_looks, photo_id, photo_id,
                    RunRequest(model=settings["second_model"], stages=["read", "identify"]), books, resume=True)

    def enqueue(queue: dict[int, Job], key: int, photo_id: int, request: RunRequest, books: list[int] | None, resume: bool) -> None:
        nonlocal batch_start
        number = next(numbers)
        if not any(j.active for j in all_jobs()):
            batch_start = number
        job = queue[key] = Job(request.stages, number, BACKGROUND if resume else URGENT)

        def finish_after(lookups):
            """The next photo can start while this one's lookups finish."""
            left, lock = len(lookups), threading.Lock()

            def finished(_):
                nonlocal left
                with lock:
                    left -= 1
                    last = left == 0
                if last:
                    failed = next((e for f in lookups if (e := None if f.cancelled() else f.exception())), None)
                    done(failed and (str(failed) or repr(failed)))
            for lookup in lookups:
                lookup.add_done_callback(finished)
            if not lookups:
                done()

        def done(error=None):
            if queue is not second_looks and not error and not worker.stopped:
                look_again(photo_id)
            job.finish(error)

        def work():
            try:
                finish_after(pipeline.run(photo_id, request.model, request.stages,
                                          books, resume, job.update,
                                          worker.let_urgent_in if resume else lambda: None))
            except Exception as error:  # shown in the app: one bad run must not stop the queue
                job.finish(str(error) or repr(error))
        worker.submit(work, number, job.priority)

    def all_jobs() -> list[Job]:
        return [*jobs.values(), *book_jobs.values(), *second_looks.values()]

    def describe_job(queue: dict[int, Job], key: int) -> dict | None:
        job = queue.get(key)
        return job and {
            "active": job.active, "stage": job.stage, "stages": job.stages, "done": job.done, "total": job.total,
            "error": job.error, "seconds_left": job.seconds_left(pipeline.pace) if job.active else None,
            "ahead": sum(
                j.active and (j.priority, j.number) < (job.priority, job.number) for j in all_jobs())}

    def describe_photo(photo, seen: Seen) -> dict:
        taken, where = (versions(con, table, photo["id"])[-1] for table in ("photo_time", "photo_location"))
        if where["place_id"]:
            where["place_type"] = need("place", where["place_id"])["type"]  # may have been changed from another photo
        return dict(photo) | {
            "time": taken, "location": where,
            "book_count": sum(not not_a_book(s) for s in sightings_of(con, photo["id"])),
            "overlaps": [{"photo_id": p, "books": n} for p, n in seen.overlapping(photo["id"]).items()], "job": describe_job(jobs, photo["id"])}

    def named(candidates: list[dict], table: str) -> list[dict]:
        for c in candidates:
            if c["candidate"] != belief.OTHER:
                row = need(table, int(c["candidate"]))
                c["title"] = row["title"]
                c["detail"] = " · ".join(str(row[k]) for k in (
                    ("authors", "first_year") if table == "work" else ("publisher", "year", "format", "isbn")) if row[k])
                if table == "work" and (row["external_id"] or "").startswith(AS_READ):
                    c["detail"] = " · ".join(filter(None, [c["detail"], "as read, not in the catalogue"]))
        return candidates

    def shape_of(sighting_id: int) -> dict:
        covers = covers_of(con, sighting_id)
        return {"covers": covers, "shape": visible(outline_of(con, sighting_id), [outline_of(con, c) for c in covers]) if covers else None}

    def touching(photo_id: int, sighting_id: int) -> list[int]:
        """Other outlines that share a noticeable part of this one, so may be in front of it."""
        mine = outline_of(con, sighting_id)
        return [s for s in latest_sightings(con, photo_id)
                if s != sighting_id and shared_area(outline_of(con, s), mine) >= MIN_COVERED * area(mine)]

    def not_a_book(sighting_id: int) -> bool:
        return next((c["p"] for c in belief.current(con, sighting_id, "is_book") if c["candidate"] == belief.NO), 0) > 0.5

    def describe_sighting(sighting_id: int) -> dict:
        read = last_read(con, sighting_id)
        return {"id": sighting_id, "quad": outline_of(con, sighting_id),
                "job": describe_job(book_jobs, sighting_id), "answer": belief.answer(con, sighting_id),
                "thing": belief.thing(con, sighting_id), **shape_of(sighting_id),
                "read": read[1] if read else None,
                "is_book": next((c["p"] for c in belief.current(con, sighting_id, "is_book")
                                 if c["candidate"] == belief.YES), None),
                "works": named(belief.current(con, sighting_id, "work"), "work"),
                "editions": named(belief.current(con, sighting_id, "edition"), "edition")}

    def describe_in_photo(photo_id: int, sighting_id: int, seen: Seen) -> dict:
        """A book, with a clearer view of it from another photo where there is one."""
        book, better = describe_sighting(sighting_id), None
        best_photo, best = seen.best_view(photo_id, sighting_id)
        if best != sighting_id and (work := top_work(con, best)) and work["p"] > (top_work(con, sighting_id) or {"p": 0})["p"]:
            better = {"photo_id": best_photo, "sighting_id": best, "work": named([work], "work")[0]}
        return book | {"better": better, "also_in": [p for p in seen.groups.get(sighting_id, {}) if p != photo_id]}

    @app.get("/api/config")
    def config():
        return {"default_model": settings["default_model"], "sure": belief.SURE,
                "models": [{"name": m, "available": pipeline.runner.available(m)} for m in settings["models"]]}

    @app.get("/api/photos")
    def list_photos():
        seen = copies.current()
        return [describe_photo(p, seen) for p in con.execute("SELECT * FROM photo ORDER BY id DESC").fetchall()]

    @app.post("/api/photos")
    def upload(file: UploadFile, model: str | None = None):
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(httpx.codes.REQUEST_ENTITY_TOO_LARGE, "Photo is too large")
        try:
            with Image.open(io.BytesIO(data)) as im:
                width, height = ImageOps.exif_transpose(im).size
            found = photos.metadata(data)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(httpx.codes.BAD_REQUEST, "Not a readable photo") from None
        with write_lock:
            digest = photos.store(pipeline.originals, data)
            existing = con.execute("SELECT id FROM photo WHERE file_hash = ?", (digest,)).fetchone()
            if existing:
                return {"id": existing["id"], "duplicate": True, "needs_location": False}
            photo_id = db.insert(con, "photo", file_hash=digest, file_name=file.filename, width=width, height=height,
                                 uploaded_by=db.OPERATOR_ID, uploaded_at=db.now())
            taken, where = found["taken_at"], found["location"]
            db.insert(con, "photo_time", photo_id=photo_id, precision="exact", source="file" if taken else "upload",
                      taken_at=taken or datetime.now().astimezone().isoformat(timespec="seconds"), created_at=db.now())
            db.insert(con, "photo_location", photo_id=photo_id, source="file", created_at=db.now(), **(where or {}))
        start(photo_id, RunRequest(model=model or settings["default_model"]))
        return {"id": photo_id, "duplicate": False, "needs_location": where is None}

    @app.get("/api/queue")
    def queue():
        """Everything added since the queue was last empty, for the summary at the top of each page."""
        batch = [j for j in all_jobs() if j.number >= batch_start] if any(j.active for j in all_jobs()) else []

        def lane(stage):
            involved = [j for j in batch if stage in j.stages]
            counts = [j.counts[stage] for j in involved if stage in j.counts]
            return {"stage": stage, "done": sum(d for d, _ in counts), "total": sum(t for _, t in counts),
                    "uncounted": sum(j.active and stage not in j.counts for j in involved)}
        active = [j for j in batch if j.active]
        left = [j.seconds_left(pipeline.pace) for j in active]
        return {"active": len(active), "lanes": [lane(s) for s in ("find", "read", "identify")],
                "photos": [{"id": p} | describe_job(jobs, p) for p, j in jobs.items() if j.active],
                "second_looks": sum(j.active for j in second_looks.values()),
                "seconds_left": None if None in left else sum(left)}

    @app.get("/api/books")
    def books():
        """One entry per copy at home. Elsewhere, stock of the same title is one entry."""
        seen, listed, entries, sites = copies.current(), set(), {}, Sites()
        for photo in con.execute("SELECT * FROM photo ORDER BY id DESC").fetchall():
            about = describe_photo(photo, seen)
            site = sites.of(about["location"])
            for s in sightings_of(con, photo["id"]):
                if not_a_book(s):
                    continue
                group = seen.groups.get(s, {photo["id"]: s})
                best_photo, best = seen.best_view(photo["id"], s)
                if best in listed:
                    continue
                listed.add(best)
                work = top_work(con, best)
                sure = work and work["p"] >= belief.SURE
                key = (site, work["candidate"]) if sure else best
                entry = entries.setdefault(key, {
                    "photo_id": best_photo, "book": describe_sighting(best), "time": about["time"],
                    "location": about["location"], "photos": set(), "per_photo": {}})
                entry["photos"] |= group.keys()
                for p in group:
                    entry["per_photo"][p] = entry["per_photo"].get(p, 0) + 1
        # Copies side by side in one photo are certainly different ones. Across photos they may be one seen twice.
        return [e | {"photos": len(e["photos"]), "copies":
                     max(e["per_photo"].values()) if e["location"]["place_type"] == HOME else 1} for e in entries.values()]

    @app.post("/api/photos/{photo_id}/different-shelf")
    def different_shelf(photo_id: int, other: SameShelf):
        need("photo", photo_id)
        need("photo", other.photo_id)
        db.insert(con, "evidence", subject_type="photo", subject_id=photo_id, type=SAME_SHELF, polarity=-1,
                  value={"photo_id": other.photo_id}, source=db.OPERATOR, method="by eye", created_at=db.now())
        return {"ok": True}

    @app.get("/api/photos/{photo_id}")
    def get_photo(photo_id: int):
        seen = copies.current()
        photo = describe_photo(need("photo", photo_id), seen)
        books, cut, background = (reading_order([describe_in_photo(photo_id, s, seen) for s in part]) for part in split_sightings(con, photo_id))
        return photo | {
            "nearby_places": known_nearby(con, photo["location"]),
            "books": [b for b in books if not not_a_book(b["id"])], "things": [b for b in books if not_a_book(b["id"])],
            "partial": cut, "background": background, "cut_sides": seen.cut_sides(photo_id),
            "time_history": versions(con, "photo_time", photo_id),
            "location_history": versions(con, "photo_location", photo_id)}

    @app.post("/api/photos/{photo_id}/run")
    def run(photo_id: int, request: RunRequest):
        need("photo", photo_id)
        if request.sighting_id and need("sighting", request.sighting_id)["photo_id"] != photo_id:
            raise HTTPException(httpx.codes.BAD_REQUEST, "That book is in another photo")
        start(photo_id, request)
        return {"ok": True}

    @app.post("/api/photos/{photo_id}/time")
    def edit_time(photo_id: int, edit: TimeEdit):
        need("photo", photo_id)
        if not re.fullmatch(TIME_PATTERNS[edit.precision], edit.taken_at):
            raise HTTPException(httpx.codes.BAD_REQUEST, f"Time does not match precision '{edit.precision}'")
        now = versions(con, "photo_time", photo_id)[-1]
        if (edit.taken_at or None, edit.precision) == (now["taken_at"], now["precision"]):
            return {"ok": True}
        db.insert(con, "photo_time", photo_id=photo_id, taken_at=edit.taken_at or None, precision=edit.precision,
                  source=db.OPERATOR, created_at=db.now())
        return {"ok": True}

    @app.post("/api/photos/{photo_id}/location")
    def edit_location(photo_id: int, edit: LocationEdit):
        need("photo", photo_id)
        if (edit.latitude is None) != (edit.longitude is None):
            raise HTTPException(httpx.codes.BAD_REQUEST, "Give both latitude and longitude, or neither")
        name, now = edit.place_name.strip(), db.latest(con, "photo_location", photo_id)
        place_id = save_place(con, name, edit.place_type, edit.latitude, edit.longitude) if name else None
        value = {"latitude": edit.latitude, "longitude": edit.longitude, "accuracy_m": edit.accuracy_m, "place_id": place_id}
        if value == {k: now[k] for k in value} and versions(con, "photo_location", photo_id)[-1]["place_type"] == edit.place_type:
            return {"ok": True}
        db.insert(con, "photo_location", photo_id=photo_id, **value, created_at=db.now(),
                  source=db.OPERATOR if edit.source == "user" else "device")
        return {"ok": True}

    @app.post("/api/photos/{photo_id}/map-names")
    def map_names_near(photo_id: int):
        """A POST because it sends the coordinates elsewhere: only this app's own page may ask."""
        need("photo", photo_id)
        location = versions(con, "photo_location", photo_id)[-1]
        if location["latitude"] is None:
            raise HTTPException(httpx.codes.BAD_REQUEST, "This photo has no coordinates")
        try:
            return map_names.near(location)
        except (httpx.HTTPError, RuntimeError):
            raise HTTPException(httpx.codes.BAD_GATEWAY, "The map did not answer. Try again later.") from None

    @app.get("/api/places")
    def places():
        return rows("SELECT * FROM place ORDER BY name")

    @app.get("/api/images/{photo_id}")
    def image(photo_id: int, thumb: bool = False):
        need("photo", photo_id)
        side = THUMB_LONG_SIDE if thumb else VIEW_LONG_SIDE
        cached = root / settings["data_dir"] / "views" / f"{photo_id}-{side}.jpg"
        if not cached.exists():
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(photos.jpeg(photos.upright(pipeline.photo_path(photo_id)), side))
        return FileResponse(cached, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/photos/{photo_id}/region")
    def region(photo_id: int, left: float, top: float, right: float, bottom: float):
        need("photo", photo_id)
        box = (left, top, right, bottom)
        if not (all(abs(v) <= REGION_LIMIT for v in box) and left < right and top < bottom):
            raise HTTPException(httpx.codes.BAD_REQUEST, "Not a usable region")
        return Response(photos.region(photos.upright(pipeline.photo_path(photo_id)), box, REGION_LONG_SIDE),
                        media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/photos/{photo_id}/sightings")
    def add_missed(photo_id: int, outline: Outline):
        need("photo", photo_id)
        quad = usable(outline.quad)
        if not quad:
            raise HTTPException(httpx.codes.BAD_REQUEST, "Outline is too small or its corners cross")
        sighting_id = add_sighting(con, photo_id)
        add_evidence(con, sighting_id, "outline", {"quad": quad}, db.OPERATOR, method="by eye")
        belief.revise(con, sighting_id)
        return {"id": sighting_id}

    @app.get("/api/sightings/{sighting_id}")
    def get_sighting(sighting_id: int):
        sighting = need("sighting", sighting_id)
        trail = rows("SELECT e.*, r.stage, r.model, r.model_version, r.prompt_version, r.duration_s, "
                     "(SELECT crop_hash FROM evidence_link WHERE evidence_id = e.id AND crop_hash IS NOT NULL) AS crop_hash, "
                     "(SELECT based_on_evidence_id FROM evidence_link WHERE evidence_id = e.id "
                     " AND based_on_evidence_id IS NOT NULL) AS based_on FROM evidence e "
                     "LEFT JOIN model_run r ON r.id = e.model_run_id "
                     "WHERE subject_type = 'sighting' AND subject_id = ? ORDER BY e.id", sighting_id)
        for item in trail:
            item["value"] = json.loads(item["value"])
            if "work_id" in item["value"]:
                item["label"] = need("work", item["value"]["work_id"])["title"]
            if "edition_id" in item["value"]:
                item["label"] = need("edition", item["value"]["edition_id"])["title"]
        history = [{"created_at": r["created_at"], "candidates": named(json.loads(r["candidates"])[:3], "work")}
                   for r in con.execute("SELECT * FROM belief WHERE subject_type = 'sighting' AND subject_id = ? AND "
                                        "question = 'work' ORDER BY id", (sighting_id,)).fetchall()]
        errors = rows("SELECT stage, model, error, created_at FROM model_run WHERE sighting_id = ? AND error IS NOT NULL",
                      sighting_id)
        return describe_in_photo(sighting["photo_id"], sighting_id, copies.current()) | {
            "touching": [describe_sighting(s) for s in touching(sighting["photo_id"], sighting_id)],
            "photo_id": sighting["photo_id"], "trail": trail, "history": history, "errors": errors}

    @app.get("/api/sightings/{sighting_id}/crop")
    def crop(sighting_id: int):
        sighting = need("sighting", sighting_id)
        return Response(pipeline.crop(photos.upright(pipeline.photo_path(sighting["photo_id"])), sighting_id),
                        media_type="image/jpeg")

    @app.post("/api/sightings/{sighting_id}/outline")
    def redraw(sighting_id: int, outline: Outline):
        need("sighting", sighting_id)
        quad = usable(outline.quad)
        if not quad:
            raise HTTPException(httpx.codes.BAD_REQUEST, "Outline is too small or its corners cross")
        add_evidence(con, sighting_id, "outline", {"quad": quad}, db.OPERATOR, method="by eye", suggestion_visible=1)
        return {"ok": True}

    @app.post("/api/sightings/{sighting_id}/verdict")
    def verdict(sighting_id: int, v: Verdict):
        need("sighting", sighting_id)
        if v.kind == "is_book":
            value = {"is_book": v.is_book} | ({"thing": v.thing} if v.thing and v.is_book == belief.NO else {})
        elif v.cannot_tell:
            value = {belief.OTHER: True}
        elif v.work_id:
            value = {"work_id": need("work", v.work_id)["id"]}
        elif v.title.strip():
            if v.work_key:
                work_id = save_work(con, {"key": v.work_key, "title": v.title.strip(), "author_name": [v.authors]})
            else:
                work_id = db.insert(con, "work", title=with_issue(v.title.strip(), v.issue), authors=v.authors.strip())
            value = {"work_id": work_id}
        else:
            raise HTTPException(httpx.codes.BAD_REQUEST, "Choose a title")
        add_evidence(con, sighting_id, v.kind, value, db.OPERATOR, polarity=v.polarity, raw_score=1.0,
                     method="by eye", suggestion_visible=int(v.suggestion_visible))
        if v.kind == "work" and v.polarity > 0 and not_a_book(sighting_id):
            add_evidence(con, sighting_id, "is_book", {"is_book": belief.YES}, db.OPERATOR, raw_score=1.0, method="by eye")
        belief.revise(con, sighting_id)
        return describe_sighting(sighting_id)

    @app.post("/api/sightings/{sighting_id}/covered")
    def covered(sighting_id: int, cover: Cover):
        """Say that something else outlined in the photo is, or is not, in front of this book."""
        if need("sighting", sighting_id)["photo_id"] != need("sighting", cover.sighting_id)["photo_id"] or sighting_id == cover.sighting_id:
            raise HTTPException(httpx.codes.BAD_REQUEST, "Choose something else in the same photo")
        behind = covers_of(con, cover.sighting_id)
        if cover.covers and sighting_id in behind:
            add_evidence(con, cover.sighting_id, belief.COVERED_BY, {"sighting_id": sighting_id}, db.OPERATOR, polarity=-1, method="by eye")
        add_evidence(con, sighting_id, belief.COVERED_BY, {"sighting_id": cover.sighting_id}, db.OPERATOR,
                     polarity=1 if cover.covers else -1, method="by eye")
        return describe_sighting(sighting_id)

    @app.post("/api/sightings/{sighting_id}/clear")
    def clear_answer(sighting_id: int):
        need("sighting", sighting_id)
        add_evidence(con, sighting_id, belief.CLEARED, {}, db.OPERATOR, method="by eye")
        belief.revise(con, sighting_id)
        return describe_sighting(sighting_id)

    def apply_isbn(sighting_id: int, text: str, method: str) -> dict:
        need("sighting", sighting_id)
        isbn = valid_isbn(text)
        if not isbn:
            raise HTTPException(httpx.codes.BAD_REQUEST, "That is not a valid ISBN")
        base = add_evidence(con, sighting_id, "isbn", {"isbn": isbn}, db.OPERATOR, raw_score=BARCODE_SCORE, method=method)
        try:
            found = pipeline.library.by_isbn(isbn)
        except (httpx.HTTPError, RuntimeError):
            return {"isbn": isbn, "found": False, "message": "ISBN saved, but the lookup failed. Try again later."}
        if not found:
            return {"isbn": isbn, "found": False, "message": "ISBN saved, but no catalogue has it."}
        work_id = save_work(con, found[0])
        edition_id = save_edition(con, work_id, found[1], isbn)
        for kind, value in (("work", {"work_id": work_id}), ("edition", {"edition_id": edition_id})):
            derived = add_evidence(con, sighting_id, kind, value, db.OPERATOR, raw_score=BARCODE_SCORE, method=method)
            db.insert(con, "evidence_link", evidence_id=derived, based_on_evidence_id=base)
        belief.revise(con, sighting_id)
        return {"isbn": isbn, "found": True, "message": found[0]["title"]}

    @app.post("/api/sightings/{sighting_id}/isbn")
    def isbn(sighting_id: int, body: Isbn):
        return apply_isbn(sighting_id, body.isbn, "typed ISBN")

    @app.post("/api/sightings/{sighting_id}/barcode")
    def barcode(sighting_id: int, file: UploadFile):
        try:
            with Image.open(io.BytesIO(file.file.read(MAX_UPLOAD_BYTES))) as im:
                codes = [c.text for c in zxingcpp.read_barcodes(ImageOps.exif_transpose(im).convert("RGB"))]
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(httpx.codes.BAD_REQUEST, "Not a readable photo") from None
        code = next((c for c in codes if valid_isbn(c)), None)
        if not code:
            raise HTTPException(httpx.codes.BAD_REQUEST, "No ISBN barcode found in that photo")
        return apply_isbn(sighting_id, code, "barcode")

    @app.get("/api/search")
    def search(title: str, author: str = ""):
        try:
            return pipeline.library.search(title, author)
        except (httpx.HTTPError, RuntimeError) as error:
            raise HTTPException(httpx.codes.BAD_GATEWAY, f"Lookup failed: {error}") from None

    static = files("bookshelf").joinpath("static")

    @app.get("/")
    def index():
        """Give changed code a new address, so no browser can reuse an old copy."""
        page = static.joinpath("index.html").read_text()
        for asset in ("app.js", "style.css"):
            page = page.replace(f'"{asset}"', f'"{asset}?v={version}"')
        return HTMLResponse(page)

    app.mount("/", StaticFiles(directory=str(static)))
    return app
