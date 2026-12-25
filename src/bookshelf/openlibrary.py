"""Look up works and editions in Open Library, then Google Books. Only text and ISBNs are sent."""

import itertools
import json
import logging
import re
import threading
import time

import httpx
from rapidfuzz import fuzz, utils

from . import db

SEARCH_FIELDS = "key,title,subtitle,author_key,author_name,first_publish_year,edition_count"
TITLE_SHARE = 0.7
SURNAME_SHARE = 0.65
SURNAME_ONLY = 0.8
FIRST_NAME_ONLY = 0.6
SAME_WORD = 0.8
WORD_SHARE = 0.3
MAX_AUTHOR_LIFT = 0.05  # the right author cannot make up for the wrong title
SAME_TITLE = 0.9
BOTH_MATCH = 0.95
SAME_NAME = 0.5  # below this, two names belong to different people
OTHER_AUTHOR_FACTOR = 0.6
# With no author to compare, a title alone is weaker evidence, and a one-word title weaker still.
NO_AUTHOR_FACTOR, NO_AUTHOR_SHORT_TITLE_FACTOR = 0.85, 0.7
MIN_TITLE_LENGTH = 3
MIN_FUZZY_LENGTH = 4
FORMAT_WORDS = re.compile(
    r"\W*\b(cd|lp|mp3|audio ?book|large print|(un)?abridged|export|\d+-copy .*display)\b\W*$", re.IGNORECASE)
GOOGLE_PAUSE_S = 3600
TIMEOUT_S = 25
MIN_NAME_LENGTH = 2
COMMON_WORDS = {"the", "and", "for", "with", "from"}  # too common to search for by themselves
MIN_LOOSE_WORDS = 3
# Logos sometimes read as the author. Leaves out those that are also surnames, such as Harper and Scribner.
PUBLISHERS = ("allen & unwin", "bantam", "bloomsbury", "corgi", "doubleday", "ebury press", "faber & faber", "flamingo",
              "granada", "hachette", "harpercollins", "hodder & stoughton", "macmillan", "milkweed editions", "mit press", "o'reilly",
              "oxford", "oxford university press", "paladin", "panther", "penguin", "penguin books", "penguin classics",
              "picador", "puffin", "random house", "simon & schuster", "vintage")
PUBLISHER_WORDS = {"house", "press", "books"}  # not taken as an author's surname
NOT_FOUND = "null"
GOOD_MATCH = 0.8
MAX_WORKS_CHECKED, MAX_EDITIONS = 2, 50
AS_READ = "read:"  # marks works that no catalogue has confirmed


def valid_isbn(text: str) -> str | None:
    isbn = re.sub(r"[\s-]", "", text).upper()
    if re.fullmatch(r"97[89]\d{10}", isbn):
        return isbn if sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(isbn)) % 10 == 0 else None
    if re.fullmatch(r"\d{9}[\dX]", isbn):
        return isbn if sum((10 if d == "X" else int(d)) * (10 - i) for i, d in enumerate(isbn)) % 11 == 0 else None
    return None


def ratio(a: str, b: str) -> float:
    return fuzz.ratio(a, b, processor=utils.default_process) / 100


def bare(title: str) -> str:
    """A title without its leading article, which catalogues often leave out."""
    return re.sub(r"^(the|an?)\s+(?=\S)|,\s*(the|an?)$", "", title.strip(), flags=re.IGNORECASE)


def searchable(title: str) -> bool:
    return sum(c.isalnum() for c in title) >= MIN_TITLE_LENGTH


def words_of(name: str) -> list[str]:
    if "," in name:
        name = " ".join(reversed(name.split(",", 1)))
    return [w for w in utils.default_process(name).split() if w != "and"]


def name_score(read: str, name: str) -> float:
    """How well a name read from a spine fits a catalogue name, allowing for misread letters and initials."""
    seen, known = words_of(read), words_of(name)
    if not seen or not known:
        return 0.0

    def best(word: str) -> float:
        return max(1.0 if 1 in (len(word), len(s)) and s[0] == word[0] else fuzz.ratio(word, s) / 100 for s in seen)
    surname = max(fuzz.ratio(known[-1], s) / 100 for s in seen)
    given = max(map(best, known[:-1]), default=SURNAME_ONLY)
    first = max((fuzz.ratio(k, s) / 100 for k in known[:-1] for s in seen if len(s) > 1), default=0.0)
    if len(seen) == 1:
        return max(surname, first * FIRST_NAME_ONLY) if surname < SAME_WORD else surname
    score = SURNAME_SHARE * surname + (1 - SURNAME_SHARE) * given
    # A matching initial does not make up for another surname, but a first name in full may: surnames are misread.
    same = given >= SAME_NAME and (surname >= SAME_NAME or first >= SAME_WORD)
    return score if same else score * OTHER_AUTHOR_FACTOR


def author_score(read: str, names: list[str]) -> float:
    """Spines often give several authors, or only surnames: full marks if every word read belongs to some author."""
    seen, known = words_of(read), [w for name in names for w in words_of(name)]
    if len(seen) > 1 and all(max(fuzz.ratio(s, k) / 100 for k in known or [""]) >= SAME_WORD for s in seen):
        return 1.0
    return max(name_score(read, n) for n in names)


def is_publisher(name: str) -> bool:
    return any(ratio(name, publisher) >= SAME_WORD for publisher in PUBLISHERS)


def shared_words(title: str, other: str) -> float:
    """The share of words in a title that also appear, roughly, in another: 'Executive Power' is not 'Executive Orders'.
    A word may be split in two in either: 'motor cycle' is 'motorcycle'."""
    seen, known = (utils.default_process(t).split() for t in (title, other))

    def found(word, among):
        return any(fuzz.ratio(word, a) / 100 >= SAME_WORD for a in among)
    joined = [a + b for a, b in itertools.pairwise(known)]
    count = sum(found(word, known + joined) or any(found("".join(seen[j:j + 2]), known) and len(seen[j:j + 2]) == 2
                                                   for j in (i - 1, i) if j >= 0) for i, word in enumerate(seen))
    return count / max(len(seen), 1)


def similarity(title: str, author: str, doc: dict) -> float:
    title, short = bare(title), FORMAT_WORDS.sub("", bare(doc.get("title", "")))
    title_score = max(ratio(title, short), ratio(title, f"{short} {doc.get('subtitle') or ''}"),
                      ratio(re.split(r"[:(]", title)[0], short))
    title_score *= 1 - WORD_SHARE + WORD_SHARE * shared_words(title, f"{short} {doc.get('subtitle') or ''}")
    names = doc.get("author_name", [])
    if not author or not names:
        return title_score * (NO_AUTHOR_FACTOR if len(title.split()) > 1 else NO_AUTHOR_SHORT_TITLE_FACTOR)
    author_part = author_score(author, names)
    score = min(TITLE_SHARE * title_score + (1 - TITLE_SHARE) * author_part, title_score + MAX_AUTHOR_LIFT)
    return score if author_part >= SAME_NAME else score * OTHER_AUTHOR_FACTOR


def share_found(words: list[str], among: list[str]) -> float:
    """How much of some words appears, roughly, among others, using each once.
    Long words count for more, so "the" and "of" do not decide."""
    left, found = list(among), 0
    for word in words:
        match = max(left, key=lambda a: fuzz.ratio(word, a), default="")
        if fuzz.ratio(word, match) / 100 >= SAME_WORD:
            left.remove(match)
            found += len(word)
    return found / max(sum(map(len, words)), 1)


def support(title: str, author: str, text: str, doc: dict) -> float:
    """How well a record fits everything printed on a book, whichever part of it was taken for the title.

    The author must be on the book, the record's title and subtitle must be printed on it, and the title that was read
    must be covered by the record: "Dune" does not explain "Dune Messiah".
    """
    read = utils.default_process(title).split()
    printed = utils.default_process(text).split()
    printed += [w for w in read + words_of(author) if w not in printed]
    record = utils.default_process(f"{doc['title']} {doc.get('subtitle') or ''}").split()
    names = [n for name in doc.get("author_name", []) if (n := words_of(name))]
    writers = [w for n in names for w in n]
    signed = any(len(n[-1]) >= MIN_FUZZY_LENGTH and n[-1] not in PUBLISHER_WORDS and share_found(n[-1:], printed) for n in names)
    # A record named only after its author, such as "Nietzsche" by Nietzsche, matches any book about them.
    if not signed or not share_found(read, record) or share_found(record, writers) == 1:
        return 0.0
    if not {w for w in record if w.isdigit()} <= set(printed):
        return 0.0
    return min(share_found(record, printed), share_found(read, record + writers))


def named_after_author(doc: dict) -> bool:
    """Such as a file about an artist. It would match any book whose author was taken for the title."""
    title = utils.default_process(doc["title"]).split()
    return share_found(title, [w for name in doc["author_name"] for w in words_of(name)]) == 1


def title_beside_author(title: str, author: str, text: str) -> str:
    """The title, or the rest of the text if what was read as the title is only the author's name."""
    lines = [line.strip() for line in re.split(r"[\n/]", text)]
    names = words_of(author)
    if not names or share_found(utils.default_process(title).split(), names) < 1:
        return title
    rest = [line for line in lines if searchable(line) and share_found(utils.default_process(line).split(), names) < SAME_NAME]
    return rest[0] if rest else title


def plain_title(title: str) -> str:
    """A title without its article or words that only describe the format."""
    return utils.default_process(FORMAT_WORDS.sub("", bare(title)))


def same_work(title: str, authors: str, other_title: str, other_authors: str) -> bool:
    """Open Library often holds several records of one work: same title, and an author's name in common."""
    def names(text):
        return {word for word in utils.default_process(text).split() if len(word) > MIN_NAME_LENGTH}
    return plain_title(title) == plain_title(other_title) and bool(names(authors) & names(other_authors))


def authors_of(doc: dict) -> str:
    return ", ".join(doc.get("author_name", []))


def merged(docs: list[dict]) -> list[dict]:
    """Best first, with one record per work, since records often differ only in spelling, format or a missing author."""
    def same(a: dict, b: dict) -> bool:
        title, other = plain_title(a["title"]), plain_title(b["title"])
        if title == other:
            return (not (authors_of(a) and authors_of(b)) or min(a["score"], b["score"]) >= BOTH_MATCH
                    or same_work(a["title"], authors_of(a), b["title"], authors_of(b)))
        return (re.findall(r"\d+", title) == re.findall(r"\d+", other) and fuzz.ratio(title, other) / 100 >= SAME_TITLE
                and author_score(authors_of(a), b.get("author_name") or [""]) >= SAME_WORD)
    distinct: list[dict] = []
    for doc in sorted(docs, key=lambda d: (-d["score"], -d.get("edition_count", 0))):
        if not any(same(doc, d) for d in distinct):
            distinct.append(doc)
    return distinct


class Catalogue:
    """An online catalogue whose replies are kept, and which is asked gently."""

    def __init__(self, con, settings: dict, url: str, headers: dict):
        self.con = con
        self.config = settings
        self.client = httpx.Client(base_url=url, timeout=TIMEOUT_S, follow_redirects=True,
                                   headers={"User-Agent": settings["user_agent"]} | headers)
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


class GoogleBooks(Catalogue):
    """Used only for what Open Library lacks, and only if an API key is set."""

    def __init__(self, con, settings: dict, google: dict):
        # The key goes in a header so that it never appears in saved queries or error messages.
        super().__init__(con, settings, google["url"], {"X-goog-api-key": google["api_key"]})
        self.enabled = bool(google["api_key"])
        self.paused_until = 0.0

    def volumes(self, query: str) -> list[dict]:
        if not self.enabled or time.monotonic() < self.paused_until:
            return []
        try:
            body = self._get("volumes", q=query, printType="books", maxResults=self.config["max_candidates"]) or {}
        except httpx.HTTPError as error:
            self.paused_until = time.monotonic() + GOOGLE_PAUSE_S
            logging.warning("Google Books is paused for an hour: %r", error)
            return []
        return [v for v in body.get("items", []) if v["volumeInfo"].get("title")]

    @staticmethod
    def as_work(volume: dict) -> dict:
        info = volume["volumeInfo"]
        year = re.match(r"\d{4}", info.get("publishedDate", ""))
        return {"key": f"google:{volume['id']}", "title": info["title"], "subtitle": info.get("subtitle", ""),
                "author_name": info.get("authors", []), "first_publish_year": int(year[0]) if year else None}

    def search(self, title: str, author: str) -> list[dict]:
        works = map(self.as_work, self.volumes(f"{title} {author}".strip()))
        return [w for w in works if w["author_name"] and not named_after_author(w)]

    def by_isbn(self, isbn: str) -> tuple[dict, dict] | None:
        for volume in self.volumes(f"isbn:{isbn}"):
            info, work = volume["volumeInfo"], self.as_work(volume)
            if isbn in [i["identifier"] for i in info.get("industryIdentifiers", [])]:
                return work, {"key": work["key"], "title": work["title"], "publish_date": info.get("publishedDate"),
                              "publishers": [info["publisher"]] if info.get("publisher") else []}
        return None


class OpenLibrary(Catalogue):
    def __init__(self, con, settings: dict, google: dict):
        super().__init__(con, settings, settings["url"], {})
        self.google = GoogleBooks(con, settings, google)

    @staticmethod
    def attempts(title: str, author: str) -> list[dict]:
        """Searches from strict to forgiving. A word followed by ~ also matches similar spellings."""
        short = bare(re.split(r"[:(]", title)[0])
        words = [w for w in utils.default_process(short).split() if len(w) >= MIN_FUZZY_LENGTH]
        surname = (utils.default_process(author).split() or [""])[-1]
        fuzzy = " ".join(f"{w}~" for w in words)
        tries = [{"title": bare(title), "author": author}] if author else []
        tries += [{"title": short}, {"q": f"{bare(title)} {author}".strip()}]
        if len(words) > 1 or (words and author):
            tries.append({"q": f"title:({fuzzy})" + (f" author:({surname}~)" if len(surname) >= MIN_FUZZY_LENGTH else "")})
        telling = [w for w in utils.default_process(short).split() if len(w) >= MIN_TITLE_LENGTH and w not in COMMON_WORDS]
        if len(telling) >= MIN_LOOSE_WORDS:  # any of the words, for when one was misread or split in two
            tries.append({"q": f"title:({' OR '.join(telling)})"})
        return tries

    def editions(self, work_key: str) -> list[dict]:
        return (self._get(f"{work_key}/editions.json", limit=MAX_EDITIONS) or {}).get("entries", [])

    def check_editions(self, docs: list[dict], title: str, author: str, text: str) -> None:
        """A work is often filed under a short title, while its editions carry the subtitle printed on the cover."""
        def promise(doc):
            return max(support(title, author, text, doc), author_score(author or title, doc.get("author_name") or [""]))
        likely = [d for d in sorted(docs, key=promise, reverse=True) if d["key"].startswith("/works/") and promise(d) >= SAME_WORD]
        for doc in likely[:MAX_WORKS_CHECKED]:
            for edition in self.editions(doc["key"]):
                if edition.get("title"):
                    named = {"title": edition["title"], "subtitle": edition.get("subtitle")}
                    doc["score"] = max(doc["score"], support(title, author, text, doc | named))

    def search(self, title: str, author: str = "", text: str = "") -> list[dict]:
        """Best matches first, each with a 'score' from 0 to 1. The text is everything read on the book."""
        if not searchable(title):
            return []
        found: dict[str, dict] = {}

        def add(docs):
            for doc in docs:
                found.setdefault(doc["key"], doc | {"score": max(similarity(title, author, doc), support(title, author, text, doc))})
            return any(d["score"] > GOOD_MATCH for d in found.values())
        for params in self.attempts(title, author):
            body = self._get("/search.json", **params, fields=SEARCH_FIELDS, limit=self.config["max_candidates"] * 2)
            if add((body or {}).get("docs", [])):
                break
        else:
            self.check_editions(list(found.values()), title, author, text)
            if not add([]):
                add(self.google.search(title, author))
        return merged(list(found.values()))[: self.config["max_candidates"]]

    def by_isbn(self, isbn: str) -> tuple[dict, dict] | None:
        """Return (work, edition), or None if no catalogue has it."""
        edition = self._get(f"/isbn/{isbn}.json")
        if not edition:
            return self.google.by_isbn(isbn)
        docs = (self._get("/search.json", q=f"isbn:{isbn}", fields=SEARCH_FIELDS, limit=1) or {}).get("docs", [])
        if docs:
            return docs[0], edition
        works = edition.get("works")
        return ({"key": works[0]["key"], "title": edition["title"]}, edition) if works else None


def fits_author(read: str, authors: str) -> bool:
    """Whether what was read from a spine is, roughly, the name or just the surname of any catalogue author."""
    names = [name for name in authors.split(", ") if words_of(name)]
    return any(name_score(read, name) >= SAME_WORD
               or any(fuzz.ratio(words_of(name)[-1], seen) / 100 >= SAME_WORD for seen in words_of(read)) for name in names)


def save_work(con, doc: dict) -> int:
    """Return the work's id, reusing an equivalent work already stored under another record.
    A catalogue's spelling replaces what was only read from a spine. The reading itself stays in the evidence."""
    title, authors, key = doc["title"], authors_of(doc), doc["key"]
    values = title, authors, doc.get("first_publish_year"), key

    def stored():
        return con.execute("SELECT id FROM work WHERE external_id = ?", (key,)).fetchone()
    if known := stored():
        return known["id"]

    def as_read(external_id):
        return (external_id or "").startswith(AS_READ)

    def same(row):
        if as_read(row["external_id"]) == as_read(key):
            return same_work(title, authors, row["title"], row["authors"])
        return fits_author(row["authors"], authors) if as_read(row["external_id"]) else fits_author(authors, row["authors"])
    equal = [row for row in con.execute("SELECT * FROM work WHERE title = ? COLLATE NOCASE", (title,)) if same(row)]
    if equal:
        best = min(equal, key=lambda row: as_read(row["external_id"]))
        if as_read(best["external_id"]) and not as_read(key):
            # Lookups run side by side, so another may have just stored this record.
            con.execute("UPDATE OR IGNORE work SET title = ?, authors = ?, first_year = ?, external_id = ? WHERE id = ?",
                        (*values, best["id"]))
        return best["id"]
    con.execute("INSERT OR IGNORE INTO work (title, authors, first_year, external_id) VALUES (?, ?, ?, ?)", values)
    return stored()["id"]


def save_as_read(con, title: str, author: str) -> int:
    """Keep a book known only from its spine, so it can be shown and confirmed like any other."""
    key = f"{AS_READ}{utils.default_process(title)}|{utils.default_process(author)}"
    return save_work(con, {"key": key, "title": title, "author_name": [author] if author else []})


def save_edition(con, work_id: int, doc: dict, isbn: str) -> int:
    con.execute("INSERT OR IGNORE INTO edition (work_id, title, publisher, year, isbn, format, external_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (work_id, doc["title"], ", ".join(doc.get("publishers", [])), doc.get("publish_date"), isbn,
                 doc.get("physical_format"), doc["key"]))
    return con.execute("SELECT id FROM edition WHERE external_id = ?", (doc["key"],)).fetchone()["id"]
