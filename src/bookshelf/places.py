"""Suggest names for where a photo was taken: places already named nearby, and on request, names from OpenStreetMap."""

import math

from . import db
from .history import EARTH_RADIUS_M, metres_apart
from .openlibrary import Catalogue

NEARBY_M = 1000
MIN_SEARCH_M, MAX_SEARCH_M = 150, 1000
MAX_FOUND = 8
MIN_COSINE = 0.01  # near the poles
AREA_ZOOM = 14  # Nominatim's level for a suburb
AREAS = ("suburb", "neighbourhood", "quarter", "village", "town", "city_district", "city")
KINDS = {("shop", "books"): "bookshop", ("amenity", "library"): "public library", ("amenity", "public_bookcase"): "street library",
         ("shop", "charity"): "unknown", ("shop", "second_hand"): "unknown"}


def known_nearby(con: db.Database, location: dict) -> list[dict]:
    """Places named before within reach of this one, nearest first. Nothing leaves this computer."""
    if location["latitude"] is None:
        return []
    nearest: dict[int, dict] = {}
    for row in con.execute("SELECT p.id, p.name, p.type, l.latitude, l.longitude FROM photo_location l JOIN place p ON p.id = l.place_id "
                           "WHERE l.latitude IS NOT NULL AND l.id IN (SELECT MAX(id) FROM photo_location GROUP BY photo_id)"):
        metres = round(metres_apart(dict(row), location))
        if metres <= NEARBY_M + (location["accuracy_m"] or 0) and metres < nearest.get(row["id"], {"metres": metres + 1})["metres"]:
            nearest[row["id"]] = {"name": row["name"], "type": row["type"], "metres": metres}
    return sorted(nearest.values(), key=lambda p: p["metres"])


class MapNames:
    """Asks OpenStreetMap, which means sending it the coordinates. Only for a person who has just asked for that."""

    def __init__(self, con: db.Database, settings: dict, user_agent: str):
        self.service = Catalogue(con, settings | {"user_agent": user_agent}, settings["url"], {})

    def near(self, location: dict) -> list[dict]:
        """Named shops and libraries, nearest first, then the area."""
        latitude, longitude = location["latitude"], location["longitude"]
        reach = min(MAX_SEARCH_M, max(MIN_SEARCH_M, location["accuracy_m"] or 0))
        up = math.degrees(reach / EARTH_RADIUS_M)
        across = up / max(math.cos(math.radians(latitude)), MIN_COSINE)
        corners = f"{longitude - across},{latitude + up},{longitude + across},{latitude - up}"
        found = []
        for (key, value), kind in KINDS.items():
            for item in self.service._get("search", q=f"[{key}={value}]", viewbox=corners, bounded=1, limit=MAX_FOUND, format="jsonv2") or []:
                spot = {"latitude": float(item["lat"]), "longitude": float(item["lon"])}
                if item.get("name"):
                    found.append({"name": item["name"], "type": kind, "metres": round(metres_apart(spot, location))})
        area = (self.service._get("reverse", lat=latitude, lon=longitude, zoom=AREA_ZOOM, format="jsonv2") or {}).get("address", {})
        rough = next((area[key] for key in AREAS if key in area), None)
        return sorted(found, key=lambda p: p["metres"])[:MAX_FOUND] + ([{"name": rough, "type": "unknown", "metres": None}] if rough else [])
