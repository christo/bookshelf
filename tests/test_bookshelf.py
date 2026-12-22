import hashlib
import io
import json
import sqlite3
import threading
import time
from pathlib import Path

import httpx
import pytest
import zxingcpp
from fastapi.testclient import TestClient
from PIL import ExifTags, Image

from bookshelf import belief, db
from bookshelf.openlibrary import OpenLibrary, save_work, valid_isbn
from bookshelf.pipeline import Job, from_tile, parse_books, tiles, without_cut_offs
from bookshelf.settings import load_settings as load_any_settings
from bookshelf.setup import fetch, setup
from bookshelf.web import create_app

ROOT = Path(__file__).parents[1]
MODEL, SECOND = "qwen3.5-4b", "qwen3.5-9b"
ISBN = "9780441013593"
DUNE = {"key": "/works/OL1W", "title": "Dune", "author_name": ["Frank Herbert"], "first_publish_year": 1965}
MESSIAH = {"key": "/works/OL2W", "title": "Dune Messiah", "author_name": ["Frank Herbert"], "first_publish_year": 1969}
READ = {"is_book": True, "text": "DUNE Herbert", "title": "Dune", "author": "Frank Herbert", "publisher": "",
        "design": "", "confidence": 0.99}


def load_settings(root):
    return load_any_settings(root, local=False)


class FakeRunner:
    boxes = [[0, 0, 100, 1000], [100, 0, 200, 1000]]

    def load(self, name): ...
    def stop(self): ...
    def available(self, name): return True
    def version(self, name): return "test"

    def ask(self, image, prompt, schema, max_tokens):
        found = {"books": [{"bbox_2d": b} for b in self.boxes]}
        return {"choices": [{"message": {"content": json.dumps(READ if "text" in schema["properties"] else found)}}]}


def fake_get(path, **params):
    if path.startswith("/isbn/"):
        return {"key": "/books/OL1M", "title": "Dune", "publishers": ["Ace"], "publish_date": "2005"}
    return {"docs": [DUNE] if str(params.get("q", "")).startswith("isbn:") else [DUNE, MESSIAH]}


@pytest.fixture
def client(tmp_path):
    app = create_app(load_settings(ROOT), tmp_path)
    app.state.pipeline.runner = FakeRunner()
    app.state.pipeline.library._get = fake_get
    with TestClient(app, base_url="http://localhost", headers={"X-Bookshelf": "1"}) as c:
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


def test_user_outweighs_model_and_can_change_their_mind(client, photo):
    book = photo["books"][0]
    dune, messiah = (next(int(w["candidate"]) for w in book["works"] if w.get("title") == t) for t in ("Dune", "Dune Messiah"))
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
    added = client.post(f"/api/photos/{photo['id']}/sightings", json={"box": [500, 0, 600, 900]}).json()["id"]
    client.post(f"/api/sightings/{added}/outline", json={"box": [510, 0, 610, 900]})
    assert client.get(f"/api/sightings/{added}").json()["box"] == [510, 0, 610, 900]


def test_records_are_append_only(client, photo):
    for table in ("evidence", "photo", "model_run", "belief"):
        with pytest.raises(sqlite3.IntegrityError):
            client.con.execute(f"DELETE FROM {table}")


def test_foreign_hosts_and_forged_requests_are_refused(client):
    assert client.get("/api/photos", headers={"Host": "evil.example"}).status_code == 400
    del client.headers["X-Bookshelf"]
    assert client.post("/api/photos", files={"file": png("blue")}).status_code == 403


def test_isbn_checksums_and_cut_off_answers():
    assert valid_isbn("978-0-441-01359-3") == ISBN and valid_isbn("0-441-17271-7") == "0441172717"
    assert valid_isbn("9780441013594") is None and valid_isbn("5012345678900") is None
    assert parse_books('{"books":[{"bbox_2d":[1,2,3,4]},{"bbox_2d":[5,') == [{"bbox_2d": [1, 2, 3, 4]}]


def test_weight_change_applies_without_touching_evidence(client, photo):
    book = photo["books"][0]
    db.insert(client.con, "weight_event", source=f"model:{MODEL}", evidence_type="*", weight=0.01, reason="test",
              set_by=db.OPERATOR, created_at=db.now())
    belief.revise(client.con, book["id"])
    assert belief.current(client.con, book["id"], "work")[0]["candidate"] == belief.OTHER


def test_many_books_read_in_parallel(client, monkeypatch):
    monkeypatch.setattr(FakeRunner, "boxes", [[x, 0, x + 20, 1000] for x in range(0, 1000, 20)])
    photo = finished(client, client.post("/api/photos", files={"file": png("green")}).json()["id"])
    assert len(photo["books"]) == 50
    assert all(b["read"]["title"] == "Dune" and b["works"][0]["title"] == "Dune" for b in photo["books"])


def test_tiles_map_back_and_drop_cut_off_outlines():
    parts = tiles(False, load_settings(ROOT)["find"])
    assert len(parts) == 6 and parts[0][:2] == (0, 0) and parts[-1][2:] == (1, 1)
    assert from_tile([0, 0, 1000, 1000], (0.5, 0.5, 1, 1)) == [500, 500, 1000, 1000]
    assert without_cut_offs([[0, 0, 50, 300], [0, 0, 50, 500], [50, 0, 100, 500]]) == [[0, 0, 50, 500], [50, 0, 100, 500]]


def test_look_closer(client, photo):
    client.post(f"/api/photos/{photo['id']}/run", json={"model": MODEL, "closer": True})
    assert len(finished(client, photo["id"])["books"]) > 2


def test_duplicate_catalogue_records_count_as_one_work(client):
    library, copy = client.app.state.pipeline.library, DUNE | {"key": "/works/OL9W", "title": "DUNE", "author_name": ["F. Herbert"]}
    library._get = lambda path, **params: {"docs": [DUNE, copy, MESSIAH]}
    assert [d["title"] for d in library.search("Dune", "Herbert")] == ["Dune", "Dune Messiah"]
    assert save_work(client.con, DUNE) == save_work(client.con, copy) != save_work(client.con, MESSIAH)
    assert save_work(client.con, DUNE | {"key": "/works/OL8W", "author_name": ["Someone Else"]}) != save_work(client.con, DUNE)


def test_no_belief_is_ever_certain(client, photo):
    added = client.post(f"/api/photos/{photo['id']}/sightings", json={"box": [500, 0, 600, 900]}).json()["id"]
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
        library = OpenLibrary(con, config)
        library.client = httpx.Client(base_url=config["url"], transport=httpx.MockTransport(reply))
        assert library.search("Dune", "Frank Herbert")[0]["key"] == DUNE["key"]
        assert library.by_isbn(ISBN) is None
    assert calls.count("/search.json") == 1 and calls.count(f"/isbn/{ISBN}.json") == 2
    saved = [json.loads(r["response"]) for r in con.execute("SELECT response FROM lookup_cache ORDER BY query")]
    assert None in saved and {"docs": [DUNE]} in saved


def test_job_estimates_time_left():
    job, pace = Job(["find", "read", "identify"], 0), {"read": 3.0, "identify": 1.0}.get
    assert job.seconds_left(pace) is None
    job.update("read", 0, 10)
    assert job.seconds_left(pace) == 40 and job.seconds_left(lambda _: None) is None
    job.stage_started -= 10
    job.update("read", 5, 10)
    assert job.seconds_left(pace) == 20
    job.update("identify", 0, 10)
    assert job.seconds_left(pace) == 10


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
        app.state.pipeline.library._get = fake_get
        return app, TestClient(app, base_url="http://localhost", headers={"X-Bookshelf": "1"})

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
        assert {r["stage"]: r["n"] for r in runs} == {"find": 2, "read": 4, "identify": 4}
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
