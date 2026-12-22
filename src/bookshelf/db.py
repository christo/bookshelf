import json
import sqlite3
import threading
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path

APPEND_ONLY = ("photo", "photo_time", "photo_location", "place_type", "evidence", "evidence_link", "model_run", "weight_event", "belief")
OPERATOR_ID = 1
OPERATOR = f"user:{OPERATOR_ID}"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Database:
    """One SQLite connection per thread: sharing a connection mixes up results and row ids."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.local = threading.local()

    def execute(self, sql: str, parameters=()) -> sqlite3.Cursor:
        if not hasattr(self.local, "con"):
            con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            con.execute("PRAGMA journal_mode = WAL")
            self.local.con = con
        return self.local.con.execute(sql, parameters)

    def executescript(self, sql: str) -> None:
        self.execute("SELECT 1")
        self.local.con.executescript(sql)


def initialise(con: Database, operator_name: str) -> None:
    con.executescript(files("bookshelf").joinpath("schema.sql").read_text())
    for table in APPEND_ONLY:
        for action in ("UPDATE", "DELETE"):
            con.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()} BEFORE {action} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END"
            )
    con.execute("INSERT OR IGNORE INTO user (id, name, role) VALUES (?, ?, 'operator')", (OPERATOR_ID, operator_name))
    con.execute("INSERT INTO place_type (place_id, type, source, created_at) SELECT id, type, ?, ? FROM place "
                "WHERE id NOT IN (SELECT place_id FROM place_type)", (OPERATOR, now()))  # places from before types were kept


def insert(con: Database, table: str, **values) -> int:
    columns = ", ".join(values)
    marks = ", ".join("?" * len(values))
    encoded = [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in values.values()]
    return con.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", encoded).lastrowid


def latest(con: Database, table: str, photo_id: int) -> sqlite3.Row | None:
    return con.execute(f"SELECT * FROM {table} WHERE photo_id = ? ORDER BY id DESC LIMIT 1", (photo_id,)).fetchone()
