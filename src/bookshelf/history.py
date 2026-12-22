"""When and where a photo was taken: every value it has had, and where each one first came from."""

import math

from . import db

EARTH_RADIUS_M = 6_371_000
SAME_PLACE_M = 300  # photos this near each other, beyond what their accuracy allows for, can share a place
VALUE = {"photo_time": ("taken_at", "precision"), "photo_location": ("latitude", "longitude")}


def versions(con: db.Database, table: str, photo_id: int) -> list[dict]:
    """Oldest first. 'source' is who saved the entry; 'origin' is where its time or coordinates first came from.

    Naming a place saves the same coordinates again, which does not make them the person's own.
    """
    rows = [dict(r) for r in con.execute(f"SELECT * FROM {table} WHERE photo_id = ? ORDER BY id", (photo_id,))]
    origins: dict[tuple, str] = {}
    for row in rows:
        row["origin"] = origins.setdefault(tuple(row[c] for c in VALUE[table]), row["source"])
        if table == "photo_location":
            row |= place_at(con, row["place_id"], row["created_at"])
    return rows


def place_at(con: db.Database, place_id: int | None, when: str) -> dict:
    """A place's name, and the type it had then. Types from before they were recorded are the earliest known."""
    if place_id is None:
        return {"place_name": "", "place_type": "unknown"}
    row = con.execute(
        "SELECT name, type, (SELECT type FROM place_type WHERE place_id = p.id AND created_at <= :when ORDER BY id DESC LIMIT 1) AS "
        "then_type, (SELECT type FROM place_type WHERE place_id = p.id ORDER BY id LIMIT 1) AS first_type FROM place p WHERE id = :id",
        {"id": place_id, "when": when}).fetchone()
    return {"place_name": row["name"], "place_type": row["then_type"] or row["first_type"] or row["type"]}


def save_place(con: db.Database, name: str, kind: str, latitude: float | None, longitude: float | None) -> int:
    known = con.execute("SELECT id, type FROM place WHERE name = ?", (name,)).fetchone()
    place_id = known["id"] if known else db.insert(con, "place", name=name, type=kind, latitude=latitude, longitude=longitude)
    if not known or known["type"] != kind:
        con.execute("UPDATE place SET type = ? WHERE id = ?", (kind, place_id))
        db.insert(con, "place_type", place_id=place_id, type=kind, source=db.OPERATOR, created_at=db.now())
    return place_id


def metres_apart(a: dict, b: dict) -> float:
    lat1, lon1, lat2, lon2 = (math.radians(v) for v in (a["latitude"], a["longitude"], b["latitude"], b["longitude"]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


class Sites:
    """Tells apart places that share a rough name, such as two shops both called "Berlin bookshop"."""

    def __init__(self):
        self.known: dict[int | None, list[dict]] = {}

    def of(self, location: dict) -> tuple[int | None, int]:
        """Without coordinates, the name is all there is to go by."""
        if location["latitude"] is None:
            return location["place_id"], 0
        sites = self.known.setdefault(location["place_id"], [])
        for i, site in enumerate(sites):
            if metres_apart(site, location) <= SAME_PLACE_M + (site["accuracy_m"] or 0) + (location["accuracy_m"] or 0):
                return location["place_id"], i
        sites.append(location)
        return location["place_id"], len(sites) - 1
