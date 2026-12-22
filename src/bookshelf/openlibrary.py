"""Look up works and editions in Open Library. Only text and ISBNs are sent."""

import json
import re
import threading
import time

import httpx
from rapidfuzz import fuzz, utils

from . import db

SEARCH_FIELDS = "key,title,subtitle,author_key,author_name,first_publish_year,edition_count"
TITLE_SHARE = 0.7
NO_AUTHOR_FACTOR = 0.85
TIMEOUT_S = 25
MIN_NAME_LENGTH = 2
NOT_FOUND = "null"
GOOD_MATCH = 0.8


def valid_isbn(text: str) -> str | None:
    isbn = re.sub(r"[\s-]", "", text).upper()
    if re.fullmatch(r"97[89]\d{10}", isbn):
        return isbn if sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(isbn)) % 10 == 0 else None
    if re.fullmatch(r"\d{9}[\dX]", isbn):
        return isbn if sum((10 if d == "X" else int(d)) * (10 - i) for i, d in enumerate(isbn)) % 11 == 0 else None
    return None


def similarity(title: str, author: str, doc: dict) -> float:
    def ratio(a, b):
        return fuzz.ratio(a, b, processor=utils.default_process) / 100
    short = doc.get("title", "")
    full = f"{short} {doc.get('subtitle', '')}"
    title_score = max(ratio(title, short), ratio(title, full), ratio(re.split(r"[:(]", title)[0], short))
    if not author:
        return title_score * NO_AUTHOR_FACTOR
    names = doc.get("author_name", [])
    author_score = max((fuzz.partial_token_set_ratio(author, n, processor=utils.default_process) / 100 for n in names),
                       default=0)
    return TITLE_SHARE * title_score + (1 - TITLE_SHARE) * author_score


def same_work(title: str, authors: str, other_title: str, other_authors: str) -> bool:
    """Open Library often holds several records of one work: same title, and an author's name in common."""
    def names(text):
        return {word for word in utils.default_process(text).split() if len(word) > MIN_NAME_LENGTH}
    return utils.default_process(title) == utils.default_process(other_title) and bool(names(authors) & names(other_authors))


def authors_of(doc: dict) -> str:
    return ", ".join(doc.get("author_name", []))


class OpenLibrary:
    def __init__(self, con, settings: dict):
        self.con = con
        self.config = settings
        self.client = httpx.Client(base_url=settings["url"], timeout=TIMEOUT_S, follow_redirects=True,
                                   headers={"User-Agent": settings["user_agent"]})
        self.lock = threading.Lock()
        self.next_start = 0.0

    def _get(self, path: str, **params) -> dict | None:
        if not self.config["enabled"]:
            raise RuntimeError("Lookup is switched off in settings.toml")
        query = str(httpx.URL(path, params=params))
        cached = self.con.execute("SELECT response FROM lookup_cache WHERE query = ?", (query,)).fetchone()
        if cached and cached["response"] != NOT_FOUND:
            return json.loads(cached["response"])
        self._wait_turn()
        response = self.client.get(path, params=params)
        if response.status_code == httpx.codes.NOT_FOUND:
            self._remember(query, NOT_FOUND)
            return None
        response.raise_for_status()
        body = response.json()
        self._remember(query, json.dumps(body, ensure_ascii=False))
        return body

    def _remember(self, query: str, response: str) -> None:
        """Keep whole replies: their Open Library keys match the full catalogue files, for a later import.
        Misses are kept as a record but asked again, since the book may have been added since."""
        self.con.execute("INSERT OR REPLACE INTO lookup_cache VALUES (?, ?, ?)", (query, response, db.now()))

    def _wait_turn(self) -> None:
        """Space out when requests start; slow replies may overlap."""
        with self.lock:
            start = max(time.monotonic(), self.next_start)
            self.next_start = start + self.config["min_interval_s"]
        time.sleep(max(0, start - time.monotonic()))

    def search(self, title: str, author: str = "") -> list[dict]:
        """Best matches first, each with a 'score' from 0 to 1."""
        limit = self.config["max_candidates"] * 2
        attempts = [{"title": title, "author": author}] if author else []
        attempts += [{"q": f"{title} {author}".strip()}, {"title": re.split(r"[:(]", title)[0]}]
        found: dict[str, dict] = {}
        for params in attempts:
            body = self._get("/search.json", **params, fields=SEARCH_FIELDS, limit=limit) or {}
            for doc in body.get("docs", []):
                found.setdefault(doc["key"], doc | {"score": similarity(title, author, doc)})
            if any(d["score"] > GOOD_MATCH for d in found.values()):
                break
        distinct: list[dict] = []
        for doc in sorted(found.values(), key=lambda d: (-d["score"], -d.get("edition_count", 0))):
            if not any(same_work(doc["title"], authors_of(doc), d["title"], authors_of(d)) for d in distinct):
                distinct.append(doc)
        return distinct[: self.config["max_candidates"]]

    def by_isbn(self, isbn: str) -> tuple[dict, dict] | None:
        """Return (work, edition), or None if Open Library does not have it."""
        edition = self._get(f"/isbn/{isbn}.json")
        if not edition:
            return None
        docs = (self._get("/search.json", q=f"isbn:{isbn}", fields=SEARCH_FIELDS, limit=1) or {}).get("docs", [])
        if docs:
            return docs[0], edition
        works = edition.get("works")
        return ({"key": works[0]["key"], "title": edition["title"]}, edition) if works else None


def save_work(con, doc: dict) -> int:
    """Return the work's id, reusing an equivalent work already stored under another record."""
    for row in con.execute("SELECT id, title, authors FROM work WHERE title = ? COLLATE NOCASE", (doc["title"],)):
        if same_work(doc["title"], authors_of(doc), row["title"], row["authors"]):
            return row["id"]
    con.execute("INSERT OR IGNORE INTO work (title, authors, first_year, external_id) VALUES (?, ?, ?, ?)",
                (doc["title"], authors_of(doc), doc.get("first_publish_year"), doc["key"]))
    return con.execute("SELECT id FROM work WHERE external_id = ?", (doc["key"],)).fetchone()["id"]


def save_edition(con, work_id: int, doc: dict, isbn: str) -> int:
    con.execute("INSERT OR IGNORE INTO edition (work_id, title, publisher, year, isbn, format, external_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (work_id, doc["title"], ", ".join(doc.get("publishers", [])), doc.get("publish_date"), isbn,
                 doc.get("physical_format"), doc["key"]))
    return con.execute("SELECT id FROM edition WHERE external_id = ?", (doc["key"],)).fetchone()["id"]
