import io
import json
import sqlite3
import time
from pathlib import Path

import pytest
import zxingcpp
from fastapi.testclient import TestClient
from PIL import Image

from bookshelf import belief, db
from bookshelf.__main__ import load_settings
from bookshelf.openlibrary import save_work, valid_isbn
from bookshelf.pipeline import from_tile, parse_books, tiles, without_cut_offs
from bookshelf.web import create_app

ROOT = Path(__file__).parents[1]
MODEL, SECOND = "qwen3.5-4b", "qwen3.5-9b"
ISBN = "9780441013593"
DUNE = {"key": "/works/OL1W", "title": "Dune", "author_name": ["Frank Herbert"], "first_publish_year": 1965}
MESSIAH = {"key": "/works/OL2W", "title": "Dune Messiah", "author_name": ["Frank Herbert"], "first_publish_year": 1969}
READ = {"is_book": True, "text": "DUNE Herbert", "title": "Dune", "author": "Frank Herbert", "publisher": "",
        "design": "", "confidence": 0.99}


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
            assert "error" not in photo["job"], photo["job"]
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
    assert photo["time"]["precision"] == "unknown" and photo["location"]["latitude"] is None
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
