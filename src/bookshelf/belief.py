"""Combine evidence into probabilities.

Each candidate gets a score: the sum over its evidence of
    polarity * source weight * STRENGTH * raw_score ** SHARPNESS
"Other" starts at OTHER_SCORE. A softmax turns scores into probabilities, and FLOOR
keeps every candidate away from 0 and 1.

Sources looking at the same crop share its blur and glare, so the second-best source
for a candidate counts SHARED_CROP_DISCOUNT as much, the third that squared, and so on.
Rerunning one model is not new evidence: only its latest run for a sighting counts.
A user's latest choice replaces their earlier one.

These constants are uncalibrated starting points, not measured values.
"""

import json
import math
import sqlite3

from . import db
from .outline import corners_of, moved

STRENGTH = 6.0
SHARPNESS = 3
OTHER_SCORE = 1.5
SHARED_CROP_DISCOUNT = 0.5
FLOOR = 0.002
DEFAULT_WEIGHT = 1.0
OPERATOR_WEIGHT = 2.5
OTHER = "other"
YES, NO = "yes", "no"
ANY_TYPE = "*"
COVERED_BY = "covered_by"  # evidence that something is in front of a book, hiding part of it
CLEARED = "answer_cleared"  # evidence that a person took back everything they had said about a book
NOT_A_BOOK = "not_a_book"
BOOK_PRIOR_SCORE = 2.0
SURE = 0.8  # shown as identified


def weight(con: db.Database, source: str, evidence_type: str) -> float:
    row = con.execute(
        "SELECT weight FROM weight_event WHERE source = ? AND evidence_type IN (?, ?) "
        "ORDER BY evidence_type = ? DESC, id DESC LIMIT 1",
        (source, evidence_type, ANY_TYPE, evidence_type),
    ).fetchone()
    return row["weight"] if row else DEFAULT_WEIGHT


def ensure_weight(con: db.Database, source: str, initial: float = DEFAULT_WEIGHT) -> None:
    if not con.execute("SELECT 1 FROM weight_event WHERE source = ?", (source,)).fetchone():
        db.insert(con, "weight_event", source=source, evidence_type=ANY_TYPE, weight=initial,
                  reason="starting weight", set_by="system", created_at=db.now())


def _active(rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    """Drop evidence superseded by the same source."""
    last_run: dict[str, int] = {}
    last_choice: dict[str, int] = {}
    last_verdict: dict[tuple[str, str], int] = {}
    for r in rows:
        if r["model_run_id"]:
            last_run[r["source"]] = r["model_run_id"]
        else:
            last_verdict[r["source"], r["candidate"]] = r["id"]
            if r["polarity"] > 0:
                last_choice[r["source"]] = r["id"]
    kept = []
    for r in rows:
        if r["model_run_id"]:
            keep = r["model_run_id"] == last_run[r["source"]]
        else:
            keep = r["id"] == last_verdict[r["source"], r["candidate"]] and (
                r["polarity"] < 0 or r["id"] == last_choice[r["source"]])
        if keep:
            kept.append(r)
    return kept


def _combine(rows: list[sqlite3.Row], weights: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    contributions: dict[str, list[float]] = {c: [] for c in base}
    for r in _active(rows):
        raw = 1.0 if r["raw_score"] is None else r["raw_score"]
        contributions.setdefault(r["candidate"], []).append(
            r["polarity"] * weights[r["source"]] * STRENGTH * raw**SHARPNESS)
    scores = {}
    for candidate, values in contributions.items():
        values.sort(key=abs, reverse=True)
        scores[candidate] = base.get(candidate, 0.0) + sum(v * SHARED_CROP_DISCOUNT**i for i, v in enumerate(values))
    top = max(scores.values())
    exp = {c: math.exp(s - top) for c, s in scores.items()}
    total = sum(exp.values())
    spread = 1 - FLOOR * len(exp)
    return {c: min(1 - FLOOR, FLOOR + spread * v / total) for c, v in exp.items()}


def _rows(con, sighting_id: int, evidence_type: str) -> list[sqlite3.Row]:
    """Leaves out what a person took back, and what models made of the book before a person changed what they see of it."""
    key = {"work": "$.work_id", "edition": "$.edition_id", "is_book": "$.is_book"}[evidence_type]
    return con.execute(
        "SELECT *, CAST(COALESCE(json_extract(value, ?), ?) AS TEXT) AS candidate FROM evidence "
        "WHERE subject_type = 'sighting' AND subject_id = ? AND type = ? AND id > COALESCE((SELECT MAX(c.id) "
        "FROM evidence c WHERE c.subject_type = 'sighting' AND c.subject_id = evidence.subject_id AND c.model_run_id IS NULL AND "
        "((evidence.model_run_id IS NULL AND c.type = ?) OR (evidence.model_run_id IS NOT NULL AND c.type IN ('outline', ?)))), 0) "
        "ORDER BY id", (key, OTHER, sighting_id, evidence_type, CLEARED, COVERED_BY),
    ).fetchall()


def _still_seen(con: db.Database, sighting_id: int, rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    """Leaves out what models made of a clearly different outline, such as of two books since split."""
    outlines = [(r["id"], corners_of(json.loads(r["value"]))) for r in con.execute(
        "SELECT id, value FROM evidence WHERE subject_type = 'sighting' AND subject_id = ? AND type = 'outline' AND "
        "model_run_id IS NOT NULL ORDER BY id", (sighting_id,))]

    def seen(row):
        before = [quad for number, quad in outlines if number < row["id"]]
        return row["model_run_id"] is None or not before or not moved(before[-1], outlines[-1][1])
    return [r for r in rows if seen(r)]


def answer(con: db.Database, sighting_id: int) -> str | None:
    """What a person last said this is: a work's id, OTHER, NOT_A_BOOK, or None if they have not said."""
    said = [r for kind in ("work", "is_book") for r in _rows(con, sighting_id, kind) if r["model_run_id"] is None]
    current = None
    for r in sorted(said, key=lambda r: r["id"]):
        if r["type"] == "is_book":
            current = NOT_A_BOOK if r["candidate"] == NO else None if current == NOT_A_BOOK else current
        elif r["polarity"] > 0:
            current = r["candidate"]
        elif current == r["candidate"]:
            current = None
    return current


def thing(con: db.Database, sighting_id: int) -> str | None:
    """What kind of thing a person said this is, if not a book."""
    said = [r for r in _rows(con, sighting_id, "is_book") if r["model_run_id"] is None and r["candidate"] == NO]
    return json.loads(said[-1]["value"]).get("thing") if said else None


def revise(con: db.Database, sighting_id: int) -> None:
    """Recalculate every question about a sighting and keep the result as a new belief."""
    bases = {"work": {OTHER: OTHER_SCORE}, "edition": {OTHER: OTHER_SCORE}, "is_book": {YES: BOOK_PRIOR_SCORE, NO: 0.0}}
    for question, base in bases.items():
        rows = _still_seen(con, sighting_id, _rows(con, sighting_id, question))
        weights = {s: weight(con, s, question) for s in {r["source"] for r in rows}}
        result = _combine(rows, weights, base)
        ranked = [{"candidate": c, "p": round(p, 4)} for c, p in sorted(result.items(), key=lambda kv: -kv[1])]
        db.insert(con, "belief", subject_type="sighting", subject_id=sighting_id, question=question,
                  candidates=ranked, basis={"evidence": [r["id"] for r in _active(rows)], "weights": weights},
                  created_at=db.now())


def current(con: db.Database, sighting_id: int, question: str) -> list[dict]:
    row = con.execute(
        "SELECT candidates FROM belief WHERE subject_type = 'sighting' AND subject_id = ? AND question = ? "
        "ORDER BY id DESC LIMIT 1", (sighting_id, question)).fetchone()
    return json.loads(row["candidates"]) if row else []
