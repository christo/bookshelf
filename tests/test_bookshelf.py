import hashlib
import io
import itertools
import json
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
import zxingcpp
from fastapi.testclient import TestClient
from PIL import ExifTags, Image, ImageDraw

from bookshelf import belief, db, overlaps
from bookshelf.openlibrary import (
    GOOD_MATCH,
    GoogleBooks,
    OpenLibrary,
    is_publisher,
    merged,
    save_as_read,
    save_work,
    similarity,
    support,
    title_beside_author,
    valid_isbn,
)
from bookshelf.outline import (
    Outliner,
    blurs,
    distinct,
    fit_corners,
    in_order,
    leftover,
    overlap,
    reading_order,
    straighten,
    tiles,
    two_spines,
    visible,
    whole_books,
)
from bookshelf.pipeline import OUT_OF_FOCUS, Job, add_evidence, outline_of
from bookshelf.settings import load_settings as load_any_settings
from bookshelf.setup import fetch, setup
from bookshelf.web import create_app
from bookshelf.work import BACKGROUND, URGENT, Worker

ROOT = Path(__file__).parents[1]
MODEL, SECOND = "qwen3.5-4b", "qwen3.5-9b"
ISBN = "9780441013593"
DUNE = {"key": "/works/OL1W", "title": "Dune", "author_name": ["Frank Herbert"], "first_publish_year": 1965}
MESSIAH = {"key": "/works/OL2W", "title": "Dune Messiah", "author_name": ["Frank Herbert"], "first_publish_year": 1969}
READ = {"is_publication": True, "kind": "book", "issue": "", "text": "DUNE Herbert", "title": "Dune", "author": "Frank Herbert", "publisher": "",
        "design": "", "confidence": 0.99}


def load_settings(root):
    return load_any_settings(root, local=False)


def box(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


class FakeOutliner:
    quads = [box(0, 0, 100, 1000), box(100, 0, 200, 1000)]

    def version(self): return "test"

    def outline(self, image):
        scale = (image.width / 1000, image.height / 1000)
        return [{"quad": [[x * scale[0], y * scale[1]] for x, y in q], "score": 0.9, "traced": True} for q in self.quads]


class FakeRunner:

    def load(self, name): ...
    def stop(self): ...
    def available(self, name): return True
    def version(self, name): return "test"

    def ask(self, image, prompt, schema, max_tokens):
        return {"choices": [{"message": {"content": json.dumps(READ)}}]}


def fake_get(path, **params):
    if path.startswith("/isbn/"):
        return {"key": "/books/OL1M", "title": "Dune", "publishers": ["Ace"], "publish_date": "2005"}
    return {"docs": [DUNE] if str(params.get("q", "")).startswith("isbn:") else [DUNE, MESSIAH]}


@pytest.fixture
def client(tmp_path):
    app = create_app(load_settings(ROOT), tmp_path)
    app.state.pipeline.runner = FakeRunner()
    app.state.pipeline.outliner = FakeOutliner()
    app.state.pipeline.library._get = fake_get
    with TestClient(app, base_url="http://localhost", headers={"X-Bookshelf": "1", "X-Bookshelf-Version": "test"}) as c:
        c.con = app.state.pipeline.con
        yield c


def png(colour="red") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), colour).save(buffer, "PNG")
    return buffer.getvalue()


def finished(client, photo_id) -> dict:
    for _ in range(200):
        photo = client.get(f"/api/photos/{photo_id}").json()
        if not photo["job"]["active"]:
            assert not photo["job"]["error"], photo["job"]
            return photo
        time.sleep(0.02)
    raise AssertionError("job did not finish")


@pytest.fixture
def photo(client):
    return finished(client, client.post("/api/photos", files={"file": png()}).json()["id"])


def verdict(client, book, **body):
    response = client.post(f"/api/sightings/{book['id']}/verdict", json={"kind": "work"} | body)
    assert response.status_code == 200, response.text
    return response.json()


def test_photo_becomes_books_with_traceable_evidence(client, photo):
    assert photo["time"]["source"] == "upload" and photo["location"]["latitude"] is None
    assert len(photo["books"]) == 2
    best = photo["books"][0]["works"][0]
    assert best["title"] == "Dune" and 0.5 < best["p"] < 1
    assert photo["books"][0]["works"][-1]["p"] > 0
    trail = client.get(f"/api/sightings/{photo['books'][0]['id']}").json()["trail"]
    work = next(e for e in trail if e["type"] == "work")
    assert next(e for e in trail if e["id"] == work["based_on"])["crop_hash"]


def test_duplicate_upload_and_rerun_do_not_duplicate_books(client, photo):
    assert client.post("/api/photos", files={"file": png()}).json()["duplicate"]
    client.post(f"/api/photos/{photo['id']}/run", json={"model": MODEL})
    again = finished(client, photo["id"])
    assert len(again["books"]) == 2
    assert again["books"][0]["works"] == photo["books"][0]["works"]


def test_second_model_changes_probability(client, photo):
    client.post(f"/api/photos/{photo['id']}/run", json={"model": SECOND})
    assert finished(client, photo["id"])["books"][0]["works"][0]["p"] != photo["books"][0]["works"][0]["p"]


def test_a_title_is_doubted_if_another_model_could_read_none(client, monkeypatch):
    def reading(**fields):
        return lambda *_: {"choices": [{"message": {"content": json.dumps(READ | fields)}}]}
    runner = client.app.state.pipeline.runner
    monkeypatch.setattr(runner, "ask", reading(title="", author="", text=""), raising=False)
    photo = finished(client, client.post("/api/photos", files={"file": png()}).json()["id"])
    monkeypatch.setattr(runner, "ask", reading(), raising=False)
    client.post(f"/api/photos/{photo['id']}/run", json={"model": SECOND})
    best = finished(client, photo["id"])["books"][0]["works"][0]
    assert best["title"] == "Dune" and best["p"] < belief.SURE


def test_an_outline_of_two_books_is_split_even_if_neither_was_found_by_itself():
    whole = np.array(box(400, 100, 500, 900), float)

    def trace(left, right, sure=0.9, fill=0.9):
        return np.array(box(left, 100, right, 900), float), fill, sure
    one, other = trace(400, 450), trace(450, 500)
    split = two_spines(whole, [trace(400, 500), one, trace(430, 480), other], [])
    assert [quad[:, 0].min() for quad in split] == [400, 450]
    assert two_spines(whole, [one, trace(480, 500)], []) is None  # one spine and its shadow
    assert two_spines(whole, [one, trace(450, 500, fill=0.5)], []) is None
    unsure = trace(450, 500, sure=0.5)
    assert two_spines(whole, [one, unsure], []) is None
    assert two_spines(whole, [one, unsure], [one[0]]) is not None


def test_what_a_model_made_of_two_books_does_not_count_once_they_are_split(client, photo):
    book = photo["books"][0]["id"]
    run = client.con.execute("SELECT MAX(id) FROM model_run WHERE stage = 'find'").fetchone()[0]
    for right, title in ((99, "Dune"), (50, None)):  # barely moved, then halved
        add_evidence(client.con, book, "outline", {"quad": box(0, 0, right, 1000)}, "model:test", model_run_id=run)
        belief.revise(client.con, book)
        best = belief.current(client.con, book, "work")[0]
        assert (best["candidate"] != belief.OTHER) == bool(title)


def test_user_outweighs_model_and_can_change_their_mind(client, photo):
    book = photo["books"][0]
    dune, messiah = int(book["works"][0]["candidate"]), save_work(client.con, MESSIAH)
    assert verdict(client, book, work_id=messiah)["works"][0]["title"] == "Dune Messiah"
    assert verdict(client, book, work_id=dune)["works"][0]["title"] == "Dune"
    assert verdict(client, book, cannot_tell=True)["works"][0]["candidate"] == belief.OTHER
    assert verdict(client, book, title="Something Else")["works"][0]["title"] == "Something Else"
    assert verdict(client, book, kind="is_book", is_book="no")["is_book"] < 0.5


def test_time_and_place_edits_keep_history(client, photo):
    url = f"/api/photos/{photo['id']}"
    assert client.post(f"{url}/time", json={"precision": "month", "taken_at": "2026-12"}).status_code == 200
    assert client.post(f"{url}/time", json={"precision": "day", "taken_at": "2026"}).status_code == 400
    assert client.post(f"{url}/location", json={"place_name": "Home", "place_type": "home"}).status_code == 200
    assert client.post(f"{url}/location", json={"latitude": 1}).status_code == 400
    after = client.get(url).json()
    assert after["time"]["taken_at"] == "2026-12" and after["location"]["place_name"] == "Home"
    assert len(after["time_history"]) == len(after["location_history"]) == 2


def test_barcode_photo_gives_edition_and_work(client, photo):
    book = photo["books"][0]["id"]
    code = Image.fromarray(zxingcpp.create_barcode(ISBN, zxingcpp.BarcodeFormat.EAN13).to_image(scale=4))
    buffer = io.BytesIO()
    code.save(buffer, "PNG")
    response = client.post(f"/api/sightings/{book}/barcode", files={"file": buffer.getvalue()})
    assert response.json()["isbn"] == ISBN, response.text
    after = client.get(f"/api/sightings/{book}").json()
    assert after["editions"][0]["title"] == "Dune" and after["works"][0]["p"] > 0.9


def test_missed_book_and_redraw(client, photo):
    added = client.post(f"/api/photos/{photo['id']}/sightings", json={"quad": box(500, 0, 600, 900)}).json()["id"]
    client.post(f"/api/sightings/{added}/outline", json={"quad": box(510, 0, 610, 900)})
    assert client.get(f"/api/sightings/{added}").json()["quad"] == box(510, 0, 610, 900)


def test_records_are_append_only(client, photo):
    for table in ("evidence", "photo", "model_run", "belief"):
        with pytest.raises(sqlite3.IntegrityError):
            client.con.execute(f"DELETE FROM {table}")


def test_foreign_hosts_and_forged_requests_are_refused(client):
    assert client.get("/api/photos", headers={"Host": "evil.example"}).status_code == 400
    del client.headers["X-Bookshelf"]
    assert client.post("/api/photos", files={"file": png("blue")}).status_code == 403


def test_isbn_checksums():
    assert valid_isbn("978-0-441-01359-3") == ISBN and valid_isbn("0-441-17271-7") == "0441172717"
    assert valid_isbn("9780441013594") is None and valid_isbn("5012345678900") is None


def test_weight_change_applies_without_touching_evidence(client, photo):
    book = photo["books"][0]
    db.insert(client.con, "weight_event", source=f"model:{MODEL}", evidence_type="*", weight=0.01, reason="test",
              set_by=db.OPERATOR, created_at=db.now())
    belief.revise(client.con, book["id"])
    assert belief.current(client.con, book["id"], "work")[0]["candidate"] == belief.OTHER


def test_many_books_read_in_parallel(client, monkeypatch):
    monkeypatch.setattr(FakeOutliner, "quads", [box(x, 0, x + 20, 1000) for x in range(0, 1000, 20)])
    photo = finished(client, client.post("/api/photos", files={"file": png("green")}).json()["id"])
    assert len(photo["books"]) == 50
    assert all(b["read"]["title"] == "Dune" and b["works"][0]["title"] == "Dune" for b in photo["books"])


def test_duplicate_catalogue_records_count_as_one_work(client):
    library, copy = client.app.state.pipeline.library, DUNE | {"key": "/works/OL9W", "title": "DUNE", "author_name": ["F. Herbert"]}
    library._get = lambda path, **params: {"docs": [DUNE, copy, MESSIAH]}
    assert [d["title"] for d in library.search("Dune", "Herbert")] == ["Dune", "Dune Messiah"]
    assert save_work(client.con, DUNE) == save_work(client.con, copy) != save_work(client.con, MESSIAH)
    assert save_work(client.con, DUNE | {"key": "/works/OL8W", "author_name": ["Someone Else"]}) != save_work(client.con, DUNE)


def test_no_belief_is_ever_certain(client, photo):
    added = client.post(f"/api/photos/{photo['id']}/sightings", json={"quad": box(500, 0, 600, 900)}).json()["id"]
    nothing_known = client.get(f"/api/sightings/{added}").json()["works"]
    sure = verdict(client, photo["books"][0], title="Dune", authors="Frank Herbert")["works"]
    assert all(0 < w["p"] < 1 for w in nothing_known + sure)


def test_lookups_are_kept_and_reused(tmp_path):
    calls = []

    def reply(request):
        calls.append(request.url.path)
        return httpx.Response(404) if "isbn" in request.url.path else httpx.Response(200, json={"docs": [DUNE]})

    con = db.Database(tmp_path / "test.sqlite")
    db.initialise(con, "Tester")
    config = load_settings(ROOT)["lookup"] | {"min_interval_s": 0}
    for _ in range(2):  # the second round stands for a restart
        library = OpenLibrary(con, config, load_settings(ROOT)["google_books"])
        library.client = httpx.Client(base_url=config["url"], transport=httpx.MockTransport(reply))
        assert library.search("Dune", "Frank Herbert")[0]["key"] == DUNE["key"]
        assert library.by_isbn(ISBN) is None
    assert calls.count("/search.json") == 1 and calls.count(f"/isbn/{ISBN}.json") == 2
    saved = [json.loads(r["response"]) for r in con.execute("SELECT response FROM lookup_cache ORDER BY query")]
    assert None in saved and {"docs": [DUNE]} in saved


def test_job_estimates_time_left():
    job, pace = Job(["find", "read", "identify"], 0), {"read": 3.0, "identify": 1.0}.get
    assert job.seconds_left(pace) is None and job.stage == "waiting"
    job.update("find", 1, 1)
    job.update("read", 0, 10)
    job.update("identify", 0, 10)
    assert job.stage == "read"
    assert job.seconds_left(pace) == 30 and job.seconds_left(lambda _: None) is None
    job.started["read"] -= 10
    job.update("read", 5, 10)
    assert job.seconds_left(pace) == 10
    job.update("read", 10, 10)
    assert job.seconds_left(pace) == 10 and job.stage == "identify"


def test_queue_position_and_failed_jobs(client):
    release = threading.Event()
    client.app.state.pipeline.runner.load = lambda name: release.wait(5)
    first, second = (client.post("/api/photos", files={"file": png(c)}).json()["id"] for c in ("blue", "black"))
    waiting = client.get(f"/api/photos/{second}").json()["job"]
    assert waiting["stage"] == "waiting" and waiting["ahead"] == 1
    release.set()
    finished(client, first)
    assert finished(client, second)["job"]["ahead"] == 0

    def broken(name):
        raise RuntimeError("no model")
    client.app.state.pipeline.runner.load = broken
    client.post(f"/api/photos/{first}/run", json={"model": MODEL})
    while (job := client.get(f"/api/photos/{first}").json()["job"])["active"]:
        time.sleep(0.02)
    assert job["error"] == "no model"


def test_unfinished_photos_resume_after_restart(tmp_path):
    def open_app():
        app = create_app(load_settings(ROOT), tmp_path)
        app.state.pipeline.runner = FakeRunner()
        app.state.pipeline.outliner = FakeOutliner()
        app.state.pipeline.library._get = fake_get
        return app, TestClient(app, base_url="http://localhost", headers={"X-Bookshelf": "1", "X-Bookshelf-Version": "test"})

    app, client = open_app()
    reading, original = threading.Event(), app.state.pipeline.read
    lock, reads = threading.Lock(), []

    def stop_after_one(*args):
        with lock:
            if reads:
                reading.set()
                app.state.pipeline.stopping.wait(5)
            else:
                reads.append(1)
        original(*args)
    app.state.pipeline.read = stop_after_one
    with client:
        first, second = (client.post("/api/photos", files={"file": png(c)}).json()["id"] for c in ("blue", "black"))
        assert reading.wait(5)
    app, client = open_app()
    with client:
        for photo_id in (first, second):
            photo = finished(client, photo_id)
            assert [b["works"][0]["title"] for b in photo["books"]] == ["Dune", "Dune"]
        runs = app.state.pipeline.con.execute("SELECT stage, COUNT(*) AS n FROM model_run GROUP BY stage").fetchall()
        assert {r["stage"]: r["n"] for r in runs} == {"find": 2, "match": 2, "read": 4, "identify": 4}
    app, client = open_app()
    with client:
        assert client.get(f"/api/photos/{first}").json()["job"] is None


def test_time_and_place_in_the_file_beat_the_current_ones(client):
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.GPSInfo).update({1: "S", 2: (33.0, 30.0, 0.0), 3: "E", 4: (151.0, 0.0, 0.0)})
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = "2020:01:02 03:04:05"
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100)).save(buffer, "JPEG", exif=exif)
    added = client.post("/api/photos", files={"file": buffer.getvalue()}).json()
    assert added["needs_location"] is False
    photo = finished(client, added["id"])
    assert (photo["time"]["taken_at"], photo["time"]["source"]) == ("2020-01-02T03:04:05", "file")
    assert (photo["location"]["latitude"], photo["location"]["longitude"]) == (-33.5, 151)
    assert client.post("/api/photos", files={"file": png("white")}).json()["needs_location"] is True


def test_local_settings_override_shared_ones(tmp_path):
    (tmp_path / "settings.toml").write_text('operator = "A"\n[server]\nhost = "x"\nport = 1\n')
    (tmp_path / "settings.local.toml").write_text('[server]\nhost = "y"\n')
    assert load_any_settings(tmp_path) == {"operator": "A", "server": {"host": "y", "port": 1}}


def test_setup_checks_downloads(tmp_path, monkeypatch):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"model"))
    monkeypatch.setattr(httpx, "stream", lambda *a, follow_redirects, timeout: httpx.Client(transport=transport).stream(*a))
    good = hashlib.sha256(b"model").hexdigest()
    model = {"required": True, "repo": "a/b", "revision": "1", "licence": "MIT", "files": {"m.bin": good}}
    settings = load_settings(ROOT) | {"models": {"m": model}, "outliners": {}}
    setup(settings, tmp_path, [])
    assert (tmp_path / "models/m/m.bin").read_bytes() == b"model"
    with pytest.raises(SystemExit):
        fetch("https://x/y", tmp_path / "bad.bin", "0" * 64)
    assert not list(tmp_path.glob("bad*"))


LEANING = [[300, 100], [400, 100], [200, 900], [100, 900]]


def test_leaning_book_is_cropped_straight():
    page = Image.new("RGB", (1000, 1000), "white")
    ImageDraw.Draw(page).polygon([tuple(p) for p in LEANING], fill="black")
    cut = straighten(np.asarray(page), LEANING, 0)
    assert cut.shape[0] > 7 * cut.shape[1] and cut.mean() < 10


def test_corner_order_and_reading_order():
    assert in_order([LEANING[i] for i in (2, 0, 3, 1)]) == LEANING
    shelf = [{"quad": box(x, y, x + 40, y + 200), "score": 1} for y in (500, 0) for x in (300, 100)]
    assert [b["quad"][0] for b in reading_order(shelf)] == [[100, 0], [300, 0], [100, 500], [300, 500]]


def test_repeats_and_lumped_books_are_dropped():
    single = [box(x, 0, x + 50, 300) for x in (0, 50, 100)]
    books = [{"quad": q, "score": 0.8, "traced": True} for q in [*single, box(2, 0, 51, 299), box(0, 0, 150, 300)]]
    assert sorted(b["quad"][0][0] for b in distinct(whole_books(books), 0.3)) == [0, 50, 100]
    assert overlap(single[0], single[1]) == 0 and overlap(single[0], single[0]) == pytest.approx(1)
    assert tiles(100, 50, [1.0]) == [(0, 0, 100, 50)] and max(t[2] for t in tiles(100, 50, [0.4])) == 100


def test_new_outlines_replace_old_ones_but_keep_what_a_person_touched(client, photo, monkeypatch):
    touched, untouched = photo["books"]
    verdict(client, touched, title="Mine")
    monkeypatch.setattr(FakeOutliner, "quads", [LEANING])
    client.post(f"/api/photos/{photo['id']}/run", json={"model": MODEL})
    books = finished(client, photo["id"])["books"]
    assert untouched["id"] not in [b["id"] for b in books] and len(books) == 2
    assert next(b for b in books if b["id"] == touched["id"])["works"][0]["title"] == "Mine"
    assert client.con.execute("SELECT COUNT(*) FROM sighting").fetchone()[0] == 3


def test_confirmed_outline_wins_and_is_read_again(client, photo):
    book = photo["books"][0]["id"]
    assert client.app.state.pipeline.unread(photo["id"]) == []
    assert client.post(f"/api/sightings/{book}/outline", json={"quad": LEANING}).status_code == 200
    assert client.app.state.pipeline.unread(photo["id"]) == [book]
    client.post(f"/api/photos/{photo['id']}/run", json={"model": MODEL, "stages": ["read", "identify"], "sighting_id": book})
    while client.get(f"/api/sightings/{book}").json()["job"]["active"]:
        time.sleep(0.02)
    assert client.app.state.pipeline.unread(photo["id"]) == []
    assert client.get(f"/api/sightings/{book}").json()["quad"] == LEANING
    crossed = [LEANING[i] for i in (0, 0, 0, 0)]
    assert client.post(f"/api/sightings/{book}/outline", json={"quad": crossed}).status_code == 400


def test_region_shows_beyond_the_photo_edge(client, photo):
    url = f"/api/photos/{photo['id']}/region"
    reply = client.get(url, params={"left": -100, "top": -100, "right": 300, "bottom": 300})
    assert Image.open(io.BytesIO(reply.content)).getpixel((2, 2)) == (0, 0, 0)
    assert client.get(url, params={"left": 5, "top": 0, "right": 5, "bottom": 9}).status_code == 400


def test_every_reply_names_the_code_version(client):
    versions = {client.get(path).headers["X-Bookshelf-Version"] for path in ("/", "/api/config", "/api/photos")}
    assert len(versions) == 1 and versions.pop()


def test_page_loads_code_by_version(client):
    reply = client.get("/")
    assert f'app.js?v={reply.headers["X-Bookshelf-Version"]}"' in reply.text


def test_page_too_old_to_update_itself_is_told_to_reload(client):
    del client.headers["X-Bookshelf-Version"]
    reply = client.get("/api/photos")
    assert reply.status_code == 409 and "reload" in reply.json()["detail"]


def test_scores_need_the_right_author_but_forgive_misreadings():
    def score(title, author, found, *names):
        return similarity(title, author, {"title": found, "author_name": list(names)})
    assert score("THE ECONOMY OF ALGORITHMS", "Marek Kowalikiewicz", "Economy of Algorithms", "Marek Kowalkiewicz") > 0.95
    assert score("My Last Duchess", "Gloisa James", "My Last Duchess", "Eloisa James") > 0.95
    assert score("Crash", "J.G. BALLARD", "Crash", "James Graham Ballard") > 0.95
    assert score("Think before you think", "Adrian Owen", "Think Before You Think", "Stafford Beer") < 0.6
    assert score("Emma", "Peter James", "Emma", "Eloisa James") < 0.6
    assert score("Beautiful Code", "Oram & Wilson", "Beautiful Code", "Andy Oram", "Greg Wilson") > 0.95
    assert score("Executive Power", "Tom Clancy", "Executive Orders", "Tom Clancy") < 0.8
    assert 0.8 < score("The Origins of Efficiency", "Brian Potter", "The Origins of Efficiency") < 0.9


def test_a_catalogue_spelling_replaces_a_misread_author_but_not_another_writer(tmp_path):
    con = db.Database(tmp_path / "test.sqlite")
    db.initialise(con, "Tester")
    read = save_as_read(con, "DEEP WATER", "Margaret Wintorborne")
    another = save_work(con, {"key": "/works/OL2W", "title": "Deep Water", "author_name": ["Margaret Foster"]})
    assert another != read == save_as_read(con, "DEEP WATER", "Margaret Wintorborne")
    con.execute("DELETE FROM work WHERE id = ?", (another,))
    assert save_work(con, {"key": "/works/OL1W", "title": "Deep Water", "author_name": ["Margaret Winterbourne"]}) == read
    work = con.execute("SELECT title, authors, external_id FROM work WHERE id = ?", (read,)).fetchone()
    assert tuple(work) == ("Deep Water", "Margaret Winterbourne", "/works/OL1W")
    assert save_as_read(con, "DEEP WATER", "Margaret Wintorborne") == read
    short = save_as_read(con, "DEEP LAKE", "Adam Pots")
    assert save_work(con, {"key": "/works/OL4W", "title": "Deep Lake", "author_name": ["Adam Pott"]}) == short


def test_formats_and_records_without_an_author_join_the_same_work():
    docs = [{"key": str(i), "title": t, "author_name": a, "score": s} for i, (t, a, s) in enumerate([
        ("Blue Christmas", ["Mary Kay Andrews"], 1.0), ("Blue Christmas CD", ["Mary Kay Andrews"], 0.93),
        ("Blue Christmas", [], 0.85), ("Blue Christmas", ["Someone Else"], 0.5),
        ("Blue Cristmas", ["Mary K Andrews"], 0.9), ("Blue Christmas 2", ["Mary Kay Andrews"], 0.9)])]
    assert sorted(d["key"] for d in merged(docs)) == ["0", "3", "5"]


def test_unmatched_book_is_shown_as_read_and_can_be_confirmed(client, monkeypatch):
    monkeypatch.setitem(client.app.state.pipeline.settings, "second_model", "")
    monkeypatch.setattr(client.app.state.pipeline.library, "_get", lambda *a, **k: {"docs": []})
    photo = finished(client, client.post("/api/photos", files={"file": png("orange")}).json()["id"])
    best = photo["books"][0]["works"][0]
    assert best["title"] == "Dune" and "not in the catalogue" in best["detail"] and best["p"] < 0.8
    after = client.post(f"/api/sightings/{photo['books'][0]['id']}/verdict",
                        json={"kind": "work", "work_id": int(best["candidate"])}).json()
    assert after["works"][0]["candidate"] == best["candidate"] and after["works"][0]["p"] > 0.95


def test_google_books_fills_gaps_only_with_a_key(tmp_path):
    asked = []

    def reply(request):
        asked.append(request)
        return httpx.Response(200, json={"items": [{"id": "g1", "volumeInfo": {
            "title": "Users", "authors": ["Beeban Kidron"], "publishedDate": "2026-01"}}]})
    con = db.Database(tmp_path / "test.sqlite")
    db.initialise(con, "Tester")
    config = load_settings(ROOT)
    for key, expected in (("", []), ("secret", ["google:g1"])):
        library = OpenLibrary(con, config["lookup"] | {"min_interval_s": 0}, config["google_books"] | {"api_key": key})
        library.client = httpx.Client(base_url="http://x", transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"docs": []})))
        library.google.client = httpx.Client(base_url="http://g/v1/", transport=httpx.MockTransport(reply),
                                             headers=library.google.client.headers)
        assert [d["key"] for d in library.search("USERS", "BEEBAN KIDRON")] == expected
    assert len(asked) == 1 and "secret" not in str(asked[0].url)
    assert not con.execute("SELECT 1 FROM lookup_cache WHERE query LIKE '%secret%'").fetchone()


def test_google_records_without_an_author_or_named_after_one_are_left_out(tmp_path, monkeypatch):
    config = load_settings(ROOT)
    google = GoogleBooks(db.Database(tmp_path / "test.sqlite"), config["lookup"], config["google_books"])
    records = [("Users", None), ("Beeban Kidron", ["Beeban Kidron"]), ("Users", ["Beeban Kidron"])]
    monkeypatch.setattr(google, "volumes", lambda _: [
        {"id": str(i), "volumeInfo": {"title": title} | ({"authors": authors} if authors else {})}
        for i, (title, authors) in enumerate(records)])
    assert [w["key"] for w in google.search("Users", "")] == ["google:2"]


def test_google_books_failure_does_not_stop_lookups(tmp_path):
    con = db.Database(tmp_path / "test.sqlite")
    db.initialise(con, "Tester")
    config = load_settings(ROOT)
    google = GoogleBooks(con, config["lookup"] | {"min_interval_s": 0}, config["google_books"] | {"api_key": "k"})
    google.client = httpx.Client(base_url="http://g/", transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    assert google.search("Users", "") == [] and google.paused_until > time.monotonic()


def test_pieces_cut_off_by_the_edge_are_left_out_until_corrected(client, monkeypatch):
    whole, piece = [box(x, 200, x + 50, 800) for x in (100, 200, 300)], box(100, 0, 150, 90)
    tall = box(0, 150, 50, 800)  # touches the side, but is a whole book
    monkeypatch.setattr(FakeOutliner, "quads", [*whole, piece, tall])
    photo = finished(client, client.post("/api/photos", files={"file": png("purple")}).json()["id"])
    assert len(photo["books"]) == photo["book_count"] == 4 and len(photo["partial"]) == 1
    cut = photo["partial"][0]
    assert cut["read"] is None
    client.post(f"/api/sightings/{cut['id']}/verdict", json={"kind": "is_book", "is_book": "yes"})
    assert len(client.get(f"/api/photos/{photo['id']}").json()["books"]) == 5


def test_what_is_left_beside_a_spine_is_another_only_if_wide_enough():
    pair = np.array([[100, 0], [200, 0], [220, 900], [120, 900]])
    def share(left, right):
        top, bottom = [100, 0], [120, 900]
        return np.array([[top[0] + left, 0], [top[0] + right, 0], [bottom[0] + right, 900], [bottom[0] + left, 900]])
    assert overlap(leftover(share(0, 50), pair), share(50, 100)) > 0.95
    assert overlap(leftover(share(60, 100), pair), share(0, 60)) > 0.95
    assert leftover(share(10, 90), pair) is None


def test_two_thin_books_found_as_one_are_split_only_if_both_can_be_traced(monkeypatch):
    def found(quad, score):
        return {"quad": np.array(quad, float), "score": score, "tile": (0, 0, 1000, 1000), "traced": True}
    outliner = Outliner(load_settings(ROOT), ROOT)
    pair, one = found(box(400, 100, 500, 900), 0.8), found(box(400, 100, 450, 900), 0.2)
    image = Image.new("RGB", (1000, 1000))
    monkeypatch.setattr(outliner, "_trace", lambda _, books: [b.update(traced=True) for b in books])
    split = distinct(whole_books([pair, one, *outliner._missed_beside(image, [pair, one])]), 0.3)
    assert sorted(b["quad"][:, 0].min().round() for b in split) == [400, 450]
    loose = found(box(300, 100, 430, 900), 0.5)  # a neighbour outlined too wide
    kept = distinct([loose, one | {"score": 0.6}, *outliner._missed_beside(image, [pair, one])], 0.3)
    assert sorted(b["quad"][:, 0].min().round() for b in kept) == [300, 450]
    monkeypatch.setattr(outliner, "_trace", lambda _, books: [b.update(quad=pair["quad"], traced=True) for b in books])
    assert outliner._missed_beside(image, [pair, one]) == []


def test_a_word_split_in_two_and_a_logo_read_as_the_author_do_not_hide_a_book(client):
    library = client.app.state.pipeline.library
    bird = {"key": "/works/OL9W", "title": "To Kill a Mockingbird", "author_name": ["Harper Lee"]}
    library._get = lambda path, **params: {"docs": [bird] if " OR " in params.get("q", "") else []}
    title = "TO KILL A MOCKING BIRD"
    best, = library.search(title)
    assert best["title"] == bird["title"] and best["score"] > GOOD_MATCH
    assert similarity("Deep Water", "Ernest", {"title": "Deep Water", "author_name": ["M. E. Foster"]}) < 0.7
    assert similarity("Deep Water", "Bill Dunn", {"title": "Deep Water", "author_name": ["B.D Foster"]}) < 0.7
    assert similarity("Deep Water", "Margaret Simpson", {"title": "Deep Water", "author_name": ["Margaret Winterbourne"]}) > GOOD_MATCH
    assert is_publisher("CORG") and not is_publisher("Harper Lee")
    assert " OR " not in library.attempts("Dune Messiah", "")[-1].get("q", "")


def test_repeated_characters_are_not_a_title(client, photo):
    book = photo["books"][0]["id"]
    add_evidence(client.con, book, "text", READ | {"title": "1" * 200}, "model:test")
    assert client.get(f"/api/sightings/{book}").json()["read"]["title"] == ""


def shelf(left: int) -> bytes:
    """A window onto one long shelf of ten patterned books, each 100 wide, so photos with different windows overlap."""
    rng = np.random.default_rng(1)
    wall = np.asarray(Image.fromarray(rng.integers(0, 255, (75, 250, 3), np.uint8)).resize((1000, 300), Image.Resampling.BICUBIC))
    buffer = io.BytesIO()
    Image.fromarray(wall[:, left:left + 600]).save(buffer, "PNG")
    return buffer.getvalue()


def upload_shelf(client, monkeypatch, left):
    first = -left % 100
    monkeypatch.setattr(FakeOutliner, "quads", [box(x / 0.6, 50, (x + 100) / 0.6, 950) for x in range(first, 501, 100)])
    return finished(client, client.post("/api/photos", files={"file": shelf(left)}).json()["id"])


def test_overlapping_photos_count_each_book_once_until_told_otherwise(client, monkeypatch):
    titles = itertools.count(1)
    monkeypatch.setattr(client.app.state.pipeline.runner, "ask", lambda *_: {"choices": [{"message": {"content": json.dumps(
        READ | {"title": f"Volume {chr(96 + next(titles)) * 3}", "author": ""})}}]})
    client.app.state.pipeline.library._get = lambda path, **params: {"docs": []}
    first, second = upload_shelf(client, monkeypatch, 0), upload_shelf(client, monkeypatch, 300)
    assert second["overlaps"] == [{"photo_id": first["id"], "books": 3}]
    assert [b["also_in"] for b in second["books"]] == [[first["id"]]] * 3 + [[]] * 3
    assert len(client.get("/api/books").json()) == 9
    other = finished(client, client.post("/api/photos", files={"file": png()}).json()["id"])
    assert other["overlaps"] == []

    mine = second["books"][0]
    twin = client.con.execute("SELECT id FROM sighting WHERE photo_id = ? ORDER BY id LIMIT 1 OFFSET 3", (first["id"],)).fetchone()["id"]
    verdict(client, {"id": twin}, title="Dune")
    better = client.get(f"/api/sightings/{mine['id']}").json()["better"]
    assert better["sighting_id"] == twin and better["work"]["title"] == "Dune"

    assert client.post(f"/api/photos/{first['id']}/different-shelf", json={"photo_id": second["id"]}).status_code == 200
    assert client.get(f"/api/photos/{second['id']}").json()["overlaps"] == []


def test_a_logo_in_two_photos_does_not_make_them_the_same_shelf(tmp_path):
    rng = np.random.default_rng(1)

    def noise(width, height):
        return np.asarray(Image.fromarray(rng.integers(0, 255, (height // 4, width // 4, 3), np.uint8)).resize(
            (width, height), Image.Resampling.BICUBIC))

    def saved(name, pixels):
        Image.fromarray(pixels).save(tmp_path / name)
        return tmp_path / name
    logo, walls = noise(100, 100), [noise(2000, 600) for _ in range(2)]
    stamped = []
    for wall, left in zip(walls, (300, 500), strict=True):
        wall = wall.copy()
        wall[200:300, left:left + 100] = logo
        stamped.append(wall)
    matrices, matches = overlaps.align(saved("a.png", stamped[0]), saved("b.png", stamped[1]))
    assert matches >= overlaps.MIN_MATCHES and not matrices


def test_shelf_links_are_worked_out_again_by_a_newer_method(client, photo, monkeypatch):
    pipeline = client.app.state.pipeline
    assert pipeline.remaining_stages(photo["id"]) == []
    monkeypatch.setattr(overlaps, "VERSION", "newer")
    assert pipeline.remaining_stages(photo["id"]) == ["match"]


def test_copies_are_counted_at_home_but_not_in_a_shop(client, photo):
    for book in photo["books"]:
        verdict(client, book, work_key=DUNE["key"], title="Dune")
    for kind, copies in (("bookshop", 1), ("home", 2)):
        client.post(f"/api/photos/{photo['id']}/location", json={"place_name": kind, "place_type": kind})
        listed, = client.get("/api/books").json()
        assert listed["copies"] == copies and listed["book"]["works"][0]["title"] == "Dune"


def test_queue_summary_counts_each_stage_and_empties(client):
    assert client.get("/api/queue").json()["active"] == 0
    release = threading.Event()
    client.app.state.pipeline.library._get = lambda path, **params: release.wait(5) and {"docs": [DUNE]}
    first, second = (client.post("/api/photos", files={"file": png(c)}).json()["id"] for c in ("blue", "black"))
    for _ in range(200):
        lanes = {lane["stage"]: (lane["done"], lane["total"]) for lane in client.get("/api/queue").json()["lanes"]}
        if lanes["read"] == (4, 4):
            break
        time.sleep(0.02)
    assert lanes == {"find": (2, 2), "read": (4, 4), "identify": (0, 4)}  # reading does not wait for lookups
    release.set()
    finished(client, first)
    finished(client, second)
    assert client.get("/api/queue").json() == {"active": 0, "photos": [], "second_looks": 0, "seconds_left": 0, "lanes": [
        {"stage": s, "done": 0, "total": 0, "uncounted": 0} for s in ("find", "read", "identify")]}


def test_only_books_whose_outline_moved_are_read_again(client, photo, monkeypatch):
    pipeline = client.app.state.pipeline
    monkeypatch.setattr(FakeOutliner, "quads", [box(2, 0, 101, 1000), box(130, 0, 260, 1000)])
    pipeline.find(photo["id"])
    assert pipeline.unread(photo["id"]) == [photo["books"][1]["id"]]


def test_books_side_by_side_are_kept_and_a_fragment_is_not():
    whole, piece, beside = box(0, 0, 50, 300), box(1, 0, 49, 140), box(50, 0, 100, 300)
    books = [{"quad": q, "score": s, "traced": True} for q, s in ((piece, 0.9), (whole, 0.6), (beside, 0.1))]
    assert [b["quad"] for b in distinct(whole_books(books), 0.3)] == [whole, beside]
    faint = {"quad": box(400, 0, 700, 90), "score": 0.1, "traced": True}
    assert faint not in distinct([*books, faint], 0.3)


def test_a_spine_seen_at_an_angle_keeps_its_shape():
    mask = np.zeros((200, 200), np.uint8)
    corners = [[40, 20], [90, 30], [80, 180], [50, 180]]
    cv2.fillConvexPoly(mask, np.int32(corners), 1)
    quad, fill = fit_corners(mask)
    assert overlap(in_order(quad), corners) > 0.9 and fill > 0.9


def test_new_photos_go_ahead_of_background_work():
    worker, order, begun, release = Worker(), [], threading.Event(), threading.Event()
    finished_all = threading.Event()

    def background():
        begun.set()
        release.wait(5)
        worker.let_urgent_in()
        order.append("background")
    worker.submit(background, 1, BACKGROUND)
    begun.wait(5)
    worker.submit(lambda: order.append("later") or finished_all.set(), 2, BACKGROUND)
    worker.submit(lambda: order.append("urgent"), 3, URGENT)
    release.set()
    assert finished_all.wait(5) and order == ["urgent", "background", "later"]


def test_photos_from_an_older_outliner_are_outlined_again(client, photo, monkeypatch):
    pipeline = client.app.state.pipeline
    assert pipeline.remaining_stages(photo["id"]) == []
    monkeypatch.setattr(FakeOutliner, "version", lambda self: "newer")
    assert pipeline.remaining_stages(photo["id"]) == ["find", "read", "identify"]


def test_blur_is_measured_whatever_the_contrast():
    rng = np.random.default_rng(1)
    pattern = Image.fromarray(rng.integers(0, 2, (30, 70), np.uint8) * 255).resize((1400, 600), Image.Resampling.NEAREST)
    strong = np.asarray(pattern, np.float32)
    sharp, faint = strong, 100 + strong * 0.25
    left, right = box(20, 20, 680, 580), box(720, 20, 1380, 580)
    for picture in (sharp, faint):
        mixed = np.hstack([picture[:, :700], cv2.GaussianBlur(picture, (0, 0), 5)[:, 700:]])
        focused, blurred = blurs(Image.fromarray(np.uint8(mixed)), [left, right])
        assert focused < OUT_OF_FOCUS < blurred
    assert blurs(Image.new("RGB", (1400, 600)), [left]) == [None]


@pytest.mark.parametrize("widths, kept", [([0.8, 3.0, 3.0], 1), ([3.0, 3.0, 3.0], 3), ([0.8, None, 3.0], 2)])
def test_blurred_background_is_left_out_unless_nothing_is_sharp(client, monkeypatch, widths, kept):
    monkeypatch.setattr(FakeOutliner, "quads", [box(300, 200, 500, 800), box(0, 200, 50, 800), box(900, 200, 1000, 800)])
    monkeypatch.setattr("bookshelf.pipeline.blurs", lambda image, quads: widths)
    photo = finished(client, client.post("/api/photos", files={"file": png("navy")}).json()["id"])
    assert len(photo["books"]) == photo["book_count"] == kept
    assert sum(sum(b["per_photo"].values()) for b in client.get("/api/books").json()) == kept
    assert len(photo["background"]) == 3 - kept and all(b["read"] is None for b in photo["background"])
    if photo["background"]:
        assert photo["cut_sides"]["right"] == 0
        client.post(f"/api/sightings/{photo['background'][0]['id']}/verdict", json={"kind": "is_book", "is_book": "yes"})
        assert len(client.get(f"/api/photos/{photo['id']}").json()["books"]) == kept + 1


def test_edge_pieces_behind_a_held_book_are_background(client, monkeypatch):
    monkeypatch.setattr(FakeOutliner, "quads", [box(300, 200, 500, 800), box(600, 200, 650, 800), box(700, 200, 750, 800), box(100, 0, 150, 90)])
    monkeypatch.setattr("bookshelf.pipeline.blurs", lambda image, quads: [0.8, 3.0, 3.0, 1.0])
    photo = finished(client, client.post("/api/photos", files={"file": png("teal")}).json()["id"])
    assert (len(photo["books"]), len(photo["partial"]), len(photo["background"])) == (1, 0, 3)
    assert not any(photo["cut_sides"].values())


def test_naming_a_place_does_not_claim_its_coordinates(client, photo):
    url, spot = f"/api/photos/{photo['id']}", {"latitude": 52.5, "longitude": 13.4, "accuracy_m": 20}
    def save(**value):
        assert client.post(f"{url}/location", json=value).status_code == 200
        return client.get(url).json()
    save(**spot, source="device")
    named = save(**spot, place_name="Berlin bookshop", place_type="bookshop")
    assert (named["location"]["origin"], named["location"]["source"]) == ("device", db.OPERATOR)
    assert len(save(**spot, place_name="Berlin bookshop", place_type="bookshop")["location_history"]) == 3  # nothing changed
    assert save(**spot | {"latitude": 52.6}, place_name="Berlin bookshop", place_type="bookshop")["location"]["origin"] == db.OPERATOR
    assert save(**spot, place_name="Berlin bookshop", place_type="bookshop")["location"]["origin"] == "device"
    retyped = save(**spot, place_name="Berlin bookshop", place_type="public library")
    assert [v["place_type"] for v in retyped["location_history"]][-2:] == ["bookshop", "public library"]


def test_places_sharing_a_rough_name_are_told_apart_by_coordinates(client, monkeypatch):
    monkeypatch.setattr(FakeOutliner, "quads", [box(300, 0, 500, 1000)])
    ids = [finished(client, client.post("/api/photos", files={"file": png(c)}).json()["id"])["id"] for c in ("red", "blue", "green")]
    for photo_id, latitude in zip(ids, (52.5, 52.5005, 52.6), strict=True):
        book, = client.get(f"/api/photos/{photo_id}").json()["books"]
        verdict(client, book, work_key=DUNE["key"], title="Dune")
        client.post(f"/api/photos/{photo_id}/location", json={"latitude": latitude, "longitude": 13.4,
                                                              "place_name": "Berlin bookshop", "place_type": "bookshop"})
    assert sorted(len(b["per_photo"]) for b in client.get("/api/books").json()) == [1, 2]


def test_an_answer_is_one_choice_that_can_be_changed_or_cleared(client, photo):
    book = photo["books"][0]
    before = book["works"]
    assert book["answer"] is None
    best = before[0]["candidate"]
    def listed():
        return book["id"] in [b["book"]["id"] for b in client.get("/api/books").json()]
    assert verdict(client, book, work_id=int(best))["answer"] == best
    assert verdict(client, book, cannot_tell=True)["answer"] == belief.OTHER
    assert verdict(client, book, kind="is_book", is_book="no")["answer"] == belief.NOT_A_BOOK and not listed()
    again = verdict(client, book, work_id=int(best))
    assert again["answer"] == best and again["is_book"] > 0.5  # naming it says it is a book after all
    cleared = client.post(f"/api/sightings/{book['id']}/clear").json()
    assert cleared["answer"] is None and cleared["works"] == before
    kept = client.con.execute("SELECT COUNT(*) FROM evidence WHERE subject_id = ? AND subject_type = 'sighting' AND "
                              "model_run_id IS NULL", (book["id"],)).fetchone()[0]
    assert kept == 6  # nothing said is lost


@pytest.mark.parametrize("title, author, text, record, writer, fits", [
    ("Icon of Liberation", "Sarah Irving", "Leila Khaled / Icon of Liberation / Sarah Irving", ("Leila Khaled", "Icon of Liberation"), "Sarah Irving", True),
    ("jojo moyes Night Music", "", "jojo moyes Night Music", ("Night Music", ""), "Jojo Moyes", True),
    ("Dune Messiah", "Frank Herbert", "Dune Messiah Frank Herbert", ("Dune", ""), "Frank Herbert", False),
    ("Dune", "Herbert", "Dune Herbert", ("Dune Messiah", ""), "Frank Herbert", False),
    ("Nietzsche", "Christophe Fiat", "Christophe Fiat Nietzsche", ("Nietzsche", ""), "Friedrich Nietzsche", False),
    ("James Joyce", "Random House", "James Joyce Random House", ("James Joyce", ""), "Pendragon House", False),
    ("Science", "Lawrence Krauss", "The War on Science Lawrence Krauss", ("Science of Science", ""), "Alexander Krauss", False),
    ("Windows 8", "Smith", "Windows 8 Smith", ("Windows 7", ""), "John Smith", False)])
def test_a_record_must_explain_the_cover(title, author, text, record, writer, fits):
    doc = {"title": record[0], "subtitle": record[1], "author_name": [writer]}
    assert (support(title, author, text, doc) >= GOOD_MATCH) == fits


def test_editions_confirm_a_work_filed_under_a_short_title(client):
    library = client.app.state.pipeline.library
    library._get = lambda path, **params: (
        {"entries": [{"title": "Hamas", "subtitle": "a beginner's guide"}]} if path.endswith("/editions.json")
        else {"docs": [{"key": "/works/OL9W", "title": "Hamas", "author_name": ["Khaled Hroub"]}]})
    best, = library.search("Hamas a beginner's guide", "Khaled Hroub", "HAMAS / A BEGINNER'S GUIDE / KHALED HROUB")
    assert best["score"] >= GOOD_MATCH


def test_an_author_alone_is_not_the_title():
    assert title_beside_author("ACKER", "Kathy Acker", "Kathy / ACKER / in memoriam to identity") == "in memoriam to identity"
    assert title_beside_author("Emma", "Jane Austen", "Emma / Jane Austen") == "Emma"


def test_unsure_books_get_a_second_look_from_the_better_model(client, monkeypatch):
    runner, asked = client.app.state.pipeline.runner, []
    unreadable = READ | {"title": "Dvne Mxssxah Qzz", "author": "", "text": "Dvne"}
    monkeypatch.setattr(FakeRunner, "load", lambda self, name: setattr(self, "model", name))
    def ask(image, prompt, schema, max_tokens):
        asked.append(runner.model)
        return {"choices": [{"message": {"content": json.dumps(READ if runner.model == SECOND else unreadable)}}]}
    monkeypatch.setattr(runner, "ask", ask, raising=False)
    photo_id = client.post("/api/photos", files={"file": png("olive")}).json()["id"]
    for _ in range(200):
        if client.get("/api/queue").json()["active"] == 0:
            break
        time.sleep(0.02)
    assert asked == [MODEL] * 2 + [SECOND] * 2
    books = client.get(f"/api/photos/{photo_id}").json()["books"]
    assert all(b["works"][0]["title"] == "Dune" and b["works"][0]["p"] >= belief.SURE for b in books)
    pipeline = client.app.state.pipeline
    assert pipeline.worth_a_second_look(photo_id) == []
    monkeypatch.setattr(pipeline, "unsure", lambda _: True)
    assert pipeline.worth_a_second_look(photo_id) == []
    split, whole = (b["id"] for b in books)
    run = client.con.execute("SELECT MAX(id) FROM model_run WHERE stage = 'find'").fetchone()[0]
    for book, quad in ((split, box(0, 0, 50, 1000)), (whole, outline_of(client.con, whole))):
        add_evidence(client.con, book, "outline", {"quad": quad}, "model:test", model_run_id=run)
    assert pipeline.worth_a_second_look(photo_id) == [split]


def test_unsure_books_are_looked_up_again_when_matching_improves(client, photo, monkeypatch):
    pipeline = client.app.state.pipeline
    assert pipeline.remaining_stages(photo["id"]) == []
    monkeypatch.setattr("bookshelf.pipeline.MATCHING", "+newer")
    assert pipeline.remaining_stages(photo["id"]) == []  # already sure
    monkeypatch.setattr(pipeline, "unsure", lambda sighting_id: True)
    assert pipeline.remaining_stages(photo["id"]) == ["identify"]


def test_a_book_behind_others_keeps_only_its_visible_shape():
    whole = box(100, 100, 300, 300)
    corner, = visible(whole, [box(200, 200, 400, 400)])
    assert len(corner) == 6  # an L
    assert len(visible(whole, [box(150, 150, 200, 200)])) == 2  # a hole in the middle
    assert len(visible(whole, [box(180, 0, 220, 400)])) == 2  # split in two


def test_what_is_in_front_is_blanked_and_earlier_readings_no_longer_count(client, monkeypatch):
    monkeypatch.setattr(FakeOutliner, "quads", [box(100, 0, 600, 1000), box(500, 0, 900, 1000), box(910, 0, 1000, 1000)])
    photo = finished(client, client.post("/api/photos", files={"file": png("white")}).json()["id"])
    back, front, _ = (b["id"] for b in photo["books"])
    def shown():
        return np.asarray(Image.open(io.BytesIO(client.get(f"/api/sightings/{back}/crop").content)).convert("L"))
    assert [t["id"] for t in client.get(f"/api/sightings/{back}").json()["touching"]] == [front] and shown().min() > 250
    url = f"/api/sightings/{back}/covered"
    after = client.post(url, json={"sighting_id": front, "covers": True}).json()
    assert after["covers"] == [front] and len(after["shape"]) == 1 and shown()[:, -5].max() < 140 < 250 < shown()[:, 5].min()
    belief.revise(client.con, back)
    assert [c["candidate"] for c in belief.current(client.con, back, "work")] == [belief.OTHER]
    assert client.post(f"/api/sightings/{front}/covered", json={"sighting_id": back, "covers": True}).json()["covers"] == [back]
    assert client.get(f"/api/sightings/{back}").json()["covers"] == []  # two things cannot each be in front of the other
    assert client.post(url, json={"sighting_id": back, "covers": True}).status_code == 400


def test_things_that_are_not_books_are_listed_apart(client, photo):
    sign = photo["books"][0]
    said = verdict(client, sign, kind="is_book", is_book="no", thing="sign")
    assert (said["answer"], said["thing"]) == (belief.NOT_A_BOOK, "sign")
    after = client.get(f"/api/photos/{photo['id']}").json()
    assert [t["id"] for t in after["things"]] == [sign["id"]] and after["book_count"] == len(after["books"]) == 1


def test_place_names_are_suggested_from_nearby_photos_and_from_the_map_only_when_asked(client):
    ids = [client.post("/api/photos", files={"file": png(c)}).json()["id"] for c in ("red", "blue", "green")]
    def place(photo_id, latitude, **named):
        client.post(f"/api/photos/{photo_id}/location", json={"latitude": latitude, "longitude": 0, "accuracy_m": 20} | named)
    asked = []
    def reply(request):
        asked.append(request.url.host)
        shops = {"[shop=books]": [{"lat": "51.502", "lon": "0", "name": "Far Books"}],
                 "[amenity=library]": [{"lat": "51.5011", "lon": "0", "name": "Near Library"}, {"lat": "51.5", "lon": "0", "name": ""}]}
        return httpx.Response(200, json={"address": {"suburb": "Riverside", "city": "Town"}} if request.url.path == "/reverse"
                              else shops.get(request.url.params["q"], []))
    client.app.state.map_names.service.client = httpx.Client(base_url="http://map/", transport=httpx.MockTransport(reply))
    place(ids[0], 51.5, place_name="Corner Shop", place_type="bookshop")
    place(ids[1], 52.5, place_name="Elsewhere", place_type="home")
    place(ids[2], 51.501)
    near, = client.get(f"/api/photos/{ids[2]}").json()["nearby_places"]
    assert (near["name"], near["type"], near["metres"]) == ("Corner Shop", "bookshop", 111) and not asked
    found = client.post(f"/api/photos/{ids[2]}/map-names").json()
    assert [(p["name"], p["type"]) for p in found] == [("Near Library", "public library"), ("Far Books", "bookshop"), ("Riverside", "unknown")]
    assert asked


@pytest.mark.parametrize("read, title, looked_up", [
    ({"title": "Tide", "author": "", "kind": "periodical", "issue": "Vol. 3"}, "Tide, Vol. 3", False),
    ({"title": "Tide", "author": "", "kind": "book", "issue": ""}, "Tide", True),
    ({"title": "Tide", "author": "Ann Lee", "kind": "periodical", "issue": "April 2024"}, "Tide", True)])  # a dated proof
def test_an_issue_of_a_magazine_is_its_own_publication(client, monkeypatch, read, title, looked_up):
    pipeline, asked = client.app.state.pipeline, []
    monkeypatch.setitem(pipeline.settings, "second_model", "")
    monkeypatch.setattr(pipeline.library, "_get", lambda *a, **k: asked.append(a) or {"docs": []})
    monkeypatch.setattr(pipeline.runner, "ask", lambda *a: {"choices": [{"message": {"content": json.dumps(READ | read)}}]}, raising=False)
    photo = finished(client, client.post("/api/photos", files={"file": png("pink")}).json()["id"])
    assert photo["books"][0]["works"][0]["title"] == title and bool(asked) == looked_up


def test_a_person_can_name_an_issue(client, photo):
    said = verdict(client, photo["books"][0], title="Tide", issue="Vol. 3")
    assert said["works"][0]["title"] == "Tide, Vol. 3" and said["answer"] == said["works"][0]["candidate"]
