"""Trace every book in a photo, including leaning ones.

RF-DETR knows what a book is but traces loosely, so it finds books at several zoom levels.
SAM traces edges tightly but does not know what a book is, so it only tightens what RF-DETR found.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from .setup import folder

FINDER, TRACER = "rf-detr", "sam2.1"
NAME = f"{FINDER}+{TRACER}"
BOOK_CLASS = 84
BATCH = 4
MASK_WIDTH = 384
MIN_FILL, MIN_TRACED_FILL = 0.6, 0.82  # how much of its fitted rectangle a mask must cover
MIN_WIDTH = 2
BORDER = 0.012  # outlines this close to an inner tile edge are cut off; a neighbouring tile has them whole
SAME_BOOK, MIN_TRACE_AGREEMENT = 0.45, 0.55
MOSTLY_COVERED = 0.6
PROMPT_POINTS = (0.2, 0.5, 0.8)


def area(quad) -> float:
    return float(cv2.contourArea(np.float32(quad)))


def shared_area(a, b) -> float:
    return float(cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0])


def overlap(a, b) -> float:
    """Shared area as a fraction of the combined area."""
    shared = shared_area(a, b)
    return shared / max(area(a) + area(b) - shared, 1e-9)


def in_order(quad) -> list[list[float]]:
    """Corners clockwise from top left, where the top is the highest edge."""
    points = np.array(quad, dtype=float)
    centre = points.mean(0)
    points = points[np.argsort(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))]
    heights = [points[i][1] + points[(i + 1) % 4][1] for i in range(4)]
    return np.roll(points, -int(np.argmin(heights)), axis=0).tolist()


def straighten(image: np.ndarray, quad, margin: float) -> np.ndarray:
    """Cut out a tilted outline, given in pixels, as an upright rectangle."""
    points = np.array(in_order(quad))
    centre = points.mean(0)
    top, right, bottom, left = (np.linalg.norm(points[i] - points[(i + 1) % 4]) for i in range(4))
    pad = margin * max(top, right, bottom, left)
    directions = points - centre
    points = points + directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9) * pad
    width, height = max(1, round(max(top, bottom) + pad)), max(1, round(max(left, right) + pad))
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.float32(points), target), (width, height),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def fit(mask: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The tightest tilted rectangle around a mask's main shape, and how much of it the shape fills."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    shape = max(contours, key=cv2.contourArea)
    rectangle = cv2.minAreaRect(shape)
    width, height = rectangle[1]
    if min(width, height) < MIN_WIDTH:
        return None
    return cv2.boxPoints(rectangle), cv2.contourArea(shape) / (width * height)


def tiles(width: int, height: int, zooms: list[float]) -> list[tuple[int, int, int, int]]:
    """Half-overlapping squares, each a fraction of the photo's long side."""
    def starts(length, size):
        if size >= length:
            return [0]
        count = math.ceil((length - size) / (size / 2)) + 1
        return [round(i * (length - size) / (count - 1)) for i in range(count)]
    found = []
    for zoom in zooms:
        size = int(max(width, height) * zoom)
        found += [(x, y, min(width, x + size), min(height, y + size))
                  for y in starts(height, size) for x in starts(width, size)]
    return found


def cut_off(quad, tile, width: int, height: int) -> bool:
    left, top, right, bottom = tile
    edge = BORDER * max(right - left, bottom - top)
    (x1, y1), (x2, y2) = quad.min(0), quad.max(0)
    return bool((x1 < left + edge and left > 0) or (y1 < top + edge and top > 0)
                or (x2 > right - edge and right < width) or (y2 > bottom - edge and bottom < height))


def distinct(books: list[dict]) -> list[dict]:
    """One outline per book: drop repeats, and outlines that lump several books together."""
    kept: list[dict] = []
    for book in sorted(books, key=lambda b: -b["score"]):
        if all(overlap(book["quad"], k["quad"]) < SAME_BOOK for k in kept):
            kept.append(book)

    def lump(book):
        size = area(book["quad"])
        parts = [area(k["quad"]) for k in kept if k is not book and area(k["quad"]) < 0.65 * size
                 and shared_area(book["quad"], k["quad"]) > 0.8 * area(k["quad"])]
        return len(parts) > 1 and sum(parts) > 0.5 * size
    final: list[dict] = []
    for book in sorted((b for b in kept if not lump(b)), key=lambda b: -area(b["quad"]) * b["score"]):
        if all(shared_area(book["quad"], f["quad"]) < MOSTLY_COVERED * min(area(book["quad"]), area(f["quad"]))
               for f in final):
            final.append(book)
    return final


def reading_order(books: list[dict]) -> list[dict]:
    """Shelf by shelf from the top, then left to right."""
    rows: list[list[dict]] = []
    for book in sorted(books, key=lambda b: np.mean(b["quad"], axis=0)[1]):
        ys = [p[1] for p in book["quad"]]
        middle = sum(ys) / 4
        row = next((r for r in rows if min(p[1] for p in r[0]["quad"]) < middle < max(p[1] for p in r[0]["quad"])), None)
        if row is None:
            rows.append([book])
        else:
            row.append(book)
    return [b for row in rows for b in sorted(row, key=lambda b: np.mean(b["quad"], axis=0)[0])]


class Outliner:
    def __init__(self, settings: dict, root: Path):
        self.config = settings["find"]
        self.models = settings["outliners"]
        self.root = root
        self.ready = False

    def version(self) -> str:
        return "+".join(self.models[name]["files"]["model.safetensors"] for name in (FINDER, TRACER))

    def load(self) -> None:
        if self.ready:
            return
        for name in (FINDER, TRACER):
            if not all((folder(self.root, name) / file).exists() for file in self.models[name]["files"]):
                raise RuntimeError(f"{name}: model files are missing. Run: uv run bookshelf setup")
        # Imported here because these libraries take seconds to load.
        import torch
        from transformers import (
            AutoImageProcessor,
            AutoModelForInstanceSegmentation,
            Sam2Model,
            Sam2Processor,
        )
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

        def local(kind, name):
            return kind.from_pretrained(folder(self.root, name), local_files_only=True)
        self.finder_input = local(AutoImageProcessor, FINDER)
        self.finder = local(AutoModelForInstanceSegmentation, FINDER).eval().to(self.device)
        self.tracer_input = local(Sam2Processor, TRACER)
        self.tracer = local(Sam2Model, TRACER).eval().to(self.device)
        self.ready = True

    def outline(self, image) -> list[dict]:
        """Books in reading order: {'quad': four corners in pixels, 'score', 'traced'}."""
        self.load()
        with self.torch.no_grad():
            books = distinct(self._find(image))
            self._trace(image, books)
        return [{"quad": in_order(b["quad"]), "score": round(b["score"], 3), "traced": b["traced"]}
                for b in reading_order(distinct(books))]

    def _find(self, image) -> list[dict]:
        parts, books = tiles(*image.size, self.config["zooms"]), []
        for start in range(0, len(parts), BATCH):
            batch = parts[start:start + BATCH]
            result = self.finder(**self.finder_input(images=[image.crop(t) for t in batch],
                                                     return_tensors="pt").to(self.device))
            scores = result.logits.sigmoid()[..., BOOK_CLASS].float().cpu().numpy()
            masks = result.pred_masks.float().cpu().numpy()
            for tile, tile_scores, tile_masks in zip(batch, scores, masks, strict=True):
                width, height = tile[2] - tile[0], tile[3] - tile[1]
                size = (MASK_WIDTH, round(MASK_WIDTH * height / width))
                for i in np.flatnonzero(tile_scores > self.config["min_score"]):
                    fitted = fit(cv2.resize(tile_masks[i], size) > 0)
                    if not fitted or fitted[1] < MIN_FILL:
                        continue
                    quad = fitted[0] * (width / MASK_WIDTH) + tile[:2]
                    if not cut_off(quad, tile, *image.size):
                        books.append({"quad": quad, "score": float(tile_scores[i]) * fitted[1], "tile": tile,
                                      "traced": False})
        return books

    def _trace(self, image, books: list[dict]) -> None:
        by_tile: dict[tuple, list[dict]] = {}
        for book in books:
            by_tile.setdefault(book["tile"], []).append(book)
        for tile, group in by_tile.items():
            part = image.crop(tile)
            points = [[self._along(book["quad"] - np.array(tile[:2]), f) for f in PROMPT_POINTS] for book in group]
            given = self.tracer_input(images=part, input_points=[points], return_tensors="pt",
                                      input_labels=[[[1] * len(PROMPT_POINTS)] * len(points)]).to(self.device)
            result = self.tracer(**given, multimask_output=True)
            for book, masks in zip(group, result.pred_masks[0].float().cpu().numpy(), strict=True):
                best = 0.0
                rough = book["quad"]
                for mask in masks:
                    fitted = fit(mask > 0)
                    if not fitted or fitted[1] < MIN_TRACED_FILL:
                        continue
                    quad = fitted[0] * [part.width / mask.shape[1], part.height / mask.shape[0]] + tile[:2]
                    agreement = overlap(quad, rough)
                    if agreement > MIN_TRACE_AGREEMENT and agreement * fitted[1] > best:
                        best = agreement * fitted[1]
                        book.update(quad=quad, traced=True)

    @staticmethod
    def _along(quad, fraction: float) -> list[float]:
        """A point on the line down the middle of a spine."""
        a, b, c, d = np.array(quad)
        if np.linalg.norm(a - b) > np.linalg.norm(b - c):
            a, b, c, d = b, c, d, a
        start, end = (a + b) / 2, (c + d) / 2
        return (start + (end - start) * fraction).tolist()
