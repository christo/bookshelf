"""Trace every book in a photo, including leaning ones.

RF-DETR knows what a book is but traces loosely, so it finds books at several zoom levels.
SAM traces edges tightly but does not know what a book is, so it only tightens what RF-DETR found.
"""

import itertools
import math
from pathlib import Path

import cv2
import numpy as np

from .setup import folder

FINDER, TRACER = "rf-detr", "sam2.1"
NAME = f"{FINDER}+{TRACER}"
METHOD = "trace-then-choose-5"  # change when better outlines are worth redoing old photos for
BOOK_CLASS = 84
CANVAS, RING_TOLERANCE, MIN_RING_AREA = 1000, 2, 20  # on the 0-1000 scale outlines use
# Measuring blur. Sizes are in pixels of a copy this long.
BLUR_LONG_SIDE = 1400
NOISE_BLUR, REBLUR = 1.0, 2.0
MIN_STEEPNESS, MIN_EDGE_PIXELS = 15, 10
RIDGE = 0.98
INNER = 0.85  # leaves out the outline's rim, which may show a sharper book in front
SHARPEST_EDGES = 25  # percentile
BATCH = 4
MASK_WIDTH = 384
MIN_FILL, MIN_TRACED_FILL = 0.6, 0.82  # how much of its fitted rectangle a mask must cover
MIN_WIDTH = 2
BORDER = 0.03  # outlines this close to an inner tile edge are cut off; a neighbouring tile has them whole
SAME_BOOK, MIN_TRACE_AGREEMENT = 0.6, 0.55
MOSTLY_COVERED = 0.4
MOSTLY_INSIDE, SMALLER = 0.8, 0.75
MIN_CORNER = 60
NUB = 0.08  # bumps thinner than this share of a traced shape's size are smoothed away
ROOM = 0.06  # clear space to leave around a book when tracing it, as a share of the view
SIMILAR_LENGTH, SIMILAR_LEAN = 0.6, 0.98
MIN_REACH, MIN_LUMP_FILL, SAME_WIDTH, MIN_PART_SCORE = 0.7, 0.5, 0.6, 0.4
PROMPT_POINTS = (0.2, 0.5, 0.8)
BARELY_MOVED = 0.85  # an outline this close to an earlier one shows the same thing
MIN_STRIP = 0.25  # as a share of the width of the outline it is left over from
# Splitting an outline that holds two books. Looser limits also cut spines from their own covers, page edges and shadows.
SPLIT_LINES = (0.15, 0.25, 0.5, 0.75, 0.85)  # where across the outline to look for a spine
MIN_SPLIT_FILL, MIN_SPLIT_COVER, MIN_SPLIT_SHARE, MIN_SPLIT_SURENESS = 0.75, 0.7, 0.36, 0.75
MAX_SPLIT_OVERLAP = 0.1


def area(quad) -> float:
    return float(cv2.contourArea(np.float32(quad)))


def shared_area(a, b) -> float:
    return float(cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0])


def overlap(a, b) -> float:
    """Shared area as a fraction of the combined area."""
    shared = shared_area(a, b)
    return shared / max(area(a) + area(b) - shared, 1e-9)


def corners_of(value: dict) -> list[list[float]]:
    """The corners in a stored outline."""
    if "quad" in value:
        return value["quad"]
    x1, y1, x2, y2 = value["box"]  # how outlines were stored before they could lean
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def moved(before, after) -> bool:
    return overlap(before, after) < BARELY_MOVED


def visible(quad, covers: list) -> list[list[list[int]]]:
    """What shows of an outline behind others: the rings of its shape, whose holes are rings too."""
    mask = np.zeros((CANVAS + 1, CANVAS + 1), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(quad)), 1)
    for cover in covers:
        cv2.fillConvexPoly(mask, np.int32(np.round(cover)), 0)
    rings = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]
    simple = (cv2.approxPolyDP(ring, RING_TOLERANCE, True)[:, 0].tolist() for ring in rings if cv2.contourArea(ring) >= MIN_RING_AREA)
    return [ring for ring in simple if len(ring) >= 3]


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


def fit_corners(mask: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Four corners around a traced book, which need not be square: a spine seen at an angle narrows with distance."""
    size = max(3, round(math.sqrt(mask.sum()) * NUB))
    smooth = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    contours, _ = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    shape = max(contours, key=cv2.contourArea)
    if len(cv2.convexHull(shape)) < 4:
        return None
    corners = cv2.approxPolyN(shape, 4, ensure_convex=True).reshape(-1, 2).astype(float)
    if len(corners) != 4 or area(corners) < MIN_WIDTH**2 or sharpest(corners) < MIN_CORNER:
        return fit(smooth)
    return corners, cv2.contourArea(shape) / area(corners)


def sharpest(quad) -> float:
    """The smallest corner angle, in degrees."""
    points = np.array(quad, dtype=float)
    before, after = np.roll(points, 1, 0) - points, np.roll(points, -1, 0) - points
    cosines = (before * after).sum(1) / np.maximum(np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).min())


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


def sides(quad) -> tuple[np.ndarray, np.ndarray]:
    """The long and short edges, as vectors."""
    first, second = np.array(quad[1]) - quad[0], np.array(quad[2]) - quad[1]
    return (first, second) if np.linalg.norm(first) >= np.linalg.norm(second) else (second, first)


def inside(part, whole) -> bool:
    return area(part) < SMALLER * area(whole) and shared_area(part, whole) > MOSTLY_INSIDE * area(part)


def pooled(books: list[dict]) -> list[dict]:
    """Merge repeats. A book seen in several tiles is likelier to be real than its best single score says."""
    groups: list[list[dict]] = []
    for book in sorted(books, key=lambda b: -b["score"]):
        group = next((g for g in groups if overlap(book["quad"], g[0]["quad"]) >= SAME_BOOK), None)
        if group is None:
            groups.append([book])
        elif all(book["tile"] != other["tile"] for other in group):
            group.append(book)
    return [g[0] | {"score": 1 - math.prod(1 - b["score"] for b in g), "tile": clearest([b["tile"] for b in g], g[0]["quad"])}
            for g in groups]


def clearest(tiles: list[tuple], quad) -> tuple:
    """The closest view with some room around the book, so its edges can be traced."""
    def room(tile):
        (x1, y1), (x2, y2) = np.min(quad, axis=0), np.max(quad, axis=0)
        return min(x1 - tile[0], y1 - tile[1], tile[2] - x2, tile[3] - y2) / (tile[2] - tile[0])
    roomy = [t for t in tiles if room(t) > ROOM]
    return min(roomy, key=lambda t: t[2] - t[0]) if roomy else max(tiles, key=room)


def close_up(quad, width: int, height: int) -> tuple[int, int, int, int]:
    """A square view around an outline, with room to trace its edges."""
    (x1, y1), (x2, y2) = np.min(quad, axis=0), np.max(quad, axis=0)
    reach = max(x2 - x1, y2 - y1) * (0.5 + 2 * ROOM)
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    return max(0, int(x - reach)), max(0, int(y - reach)), min(width, int(x + reach)), min(height, int(y + reach))


def runs_alongside(part, whole) -> bool:
    """Whether part reaches from one end of whole to the other, as one spine does within a row of them."""
    long_side = sides(part)[0]
    length = np.linalg.norm(long_side)
    along = np.array(whole) @ (long_side / length)
    return bool(length > MIN_REACH * (along.max() - along.min()))


def lump(book: dict, books: list[dict]) -> bool:
    """Whether an outline takes in several books standing side by side."""
    parts: list[dict] = []
    for other in books:
        if (other["score"] > MIN_PART_SCORE * book["score"] and inside(other["quad"], book["quad"])
                and runs_alongside(other["quad"], book["quad"])
                and all(shared_area(other["quad"], p["quad"]) < MOSTLY_COVERED / 2 * area(other["quad"]) for p in parts)):
            parts.append(other)
    return len(parts) > 1 and sum(area(p["quad"]) for p in parts) > MIN_LUMP_FILL * area(book["quad"])


def lengthwise(quad) -> np.ndarray:
    """Corners in turn, starting with a short edge."""
    a, b, c, d = np.array(quad, dtype=float)
    return np.array([b, c, d, a] if np.linalg.norm(a - b) > np.linalg.norm(b - c) else [a, b, c, d])


def leftover(part, whole) -> np.ndarray | None:
    """The strip of an outline beside a spine that takes up one side of it, if wide enough to be another spine."""
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    flatten = cv2.getPerspectiveTransform(np.float32(lengthwise(whole)), square)
    across = np.sort(cv2.perspectiveTransform(np.float32(part)[None], flatten)[0][:, 0])
    near, far = np.clip([across[:2].mean(), across[2:].mean()], 0, 1)
    left, right = (0, near) if near > 1 - far else (far, 1)
    if right - left < MIN_STRIP:
        return None
    strip = np.float32([[left, 0], [right, 0], [right, 1], [left, 1]])
    return cv2.perspectiveTransform(strip[None], np.linalg.inv(flatten))[0]


def two_spines(whole, traces: list[tuple[np.ndarray, float, float]], found: list) -> tuple | None:
    """The best two outlines, of those traced with their fill and sureness, that lie side by side and make up the whole.
    Unsure ones count only if one of the two was also found by itself."""
    spines = [t for t in traces if t[1] >= MIN_SPLIT_FILL and inside(t[0], whole) and runs_alongside(t[0], whole)]
    best, best_score = None, 0.0
    for (one, fill, sure), (other, its_fill, its_sure) in itertools.combinations(spines, 2):
        smaller, shared = min(area(one), area(other)), shared_area(one, other)
        cover = (shared_area(one, whole) + shared_area(other, whole) - shared) / area(whole)
        score = cover * min(fill, its_fill)
        if (score > best_score and cover >= MIN_SPLIT_COVER and shared <= MAX_SPLIT_OVERLAP * smaller
                and smaller >= MIN_SPLIT_SHARE * area(whole)
                and (min(sure, its_sure) >= MIN_SPLIT_SURENESS
                     or any(overlap(half, f) >= SAME_BOOK for half in (one, other) for f in found))):
            best, best_score = (one, other), score
    return best


def fragment(book: dict, books: list[dict]) -> bool:
    """Whether an outline is only a length of a book that is also outlined whole."""
    width = np.linalg.norm(sides(book["quad"])[1])
    return any(other["score"] > MIN_PART_SCORE * book["score"] and inside(book["quad"], other["quad"])
               and not runs_alongside(book["quad"], other["quad"])
               and width > SAME_WIDTH * np.linalg.norm(sides(other["quad"])[1]) for other in books)


def whole_books(books: list[dict]) -> list[dict]:
    """Drop outlines of several books at once, then outlines of part of a book."""
    books = [b for b in books if not lump(b, books)]
    return [b for b in books if not fragment(b, books)]


def like_neighbour(book: dict, others: list[dict]) -> bool:
    """Whether a book stands beside one of much the same length and lean."""
    long_side, short_side = sides(book["quad"])
    length, centre = np.linalg.norm(long_side), np.mean(book["quad"], axis=0)

    def alike(other):
        its_long, its_short = sides(other["quad"])
        its_length = np.linalg.norm(its_long)
        reach = np.linalg.norm(short_side) + np.linalg.norm(its_short)
        return (SIMILAR_LENGTH < length / its_length < 1 / SIMILAR_LENGTH
                and abs(long_side @ its_long) > SIMILAR_LEAN * length * its_length
                and np.linalg.norm(centre - np.mean(other["quad"], axis=0)) < reach + (1 - SIMILAR_LENGTH) * length)
    return any(alike(other) for other in others)


def distinct(books: list[dict], min_support: float) -> list[dict]:
    """One outline per book, best first. Faint ones count only where they fit in beside clear ones, and halves of a
    split outline only where they do not push out a book found by itself."""
    final: list[dict] = []
    for book in sorted(books, key=lambda b: (b["score"] >= min_support, not b.get("half"), b["traced"], b["score"]), reverse=True):
        if (all(shared_area(book["quad"], f["quad"]) < MOSTLY_COVERED * min(area(book["quad"]), area(f["quad"]))
                for f in final)
                and (book["score"] >= min_support or book["traced"] and like_neighbour(book, final))):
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


def blurs(image, quads: list) -> list[float | None]:
    """How wide the edges inside each outline are, in pixels. None where there are too few edges to tell.

    Blurring a photo again barely changes edges that were already soft, however faint or strong they are, so dark
    and pale books compare fairly (Zhuo and Sim, "Defocus map estimation from a single image").
    """
    scale = BLUR_LONG_SIDE / max(image.size)
    small = image.convert("L").resize((round(image.width * scale), round(image.height * scale)))
    plain = cv2.GaussianBlur(np.asarray(small, np.float32), (0, 0), NOISE_BLUR)

    def steepness(pixels):
        return np.hypot(cv2.Sobel(pixels, cv2.CV_32F, 1, 0), cv2.Sobel(pixels, cv2.CV_32F, 0, 1))
    before, after = steepness(plain), steepness(cv2.GaussianBlur(plain, (0, 0), REBLUR))
    ridges = (before > MIN_STEEPNESS) & (before >= RIDGE * cv2.dilate(before, np.ones((3, 3))))
    widths = []
    for quad in quads:
        points = np.array(quad) * scale
        inside = np.zeros(plain.shape, np.uint8)
        cv2.fillConvexPoly(inside, np.int32(points.mean(axis=0) + (points - points.mean(axis=0)) * INNER), 1)
        edges = ridges & (inside > 0)
        if edges.sum() < MIN_EDGE_PIXELS:
            widths.append(None)
            continue
        ratio = np.maximum(before[edges] / np.maximum(after[edges], 1e-3), 1.001)
        widths.append(round(float(np.percentile(REBLUR / np.sqrt(ratio**2 - 1), SHARPEST_EDGES)), 2))
    return widths


class Outliner:
    def __init__(self, settings: dict, root: Path):
        self.config = settings["find"]
        self.models = settings["outliners"]
        self.root = root
        self.ready = False

    def version(self) -> str:
        """Photos outlined by any other version are outlined again."""
        return "+".join([METHOD, *(self.models[name]["files"]["model.safetensors"] for name in (FINDER, TRACER))])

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
            books = whole_books(pooled(self._find(image)))
            self._trace(image, books)
            books += self._missed_beside(image, books)
            final = self._split(image, distinct(whole_books(books), self.config["min_support"]), books)
        return [{"quad": in_order(b["quad"]), "score": round(b["score"], 3), "traced": b["traced"]}
                for b in reading_order(final)]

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

    def _missed_beside(self, image, books: list[dict]) -> list[dict]:
        """Two thin books are often found as one, plus only one of the two. If that one and what is left over can each be
        traced by themselves, both are returned, as sure as the pair was, so that they replace it."""
        pairs = []
        for whole in (b for b in books if b["score"] >= self.config["min_support"]):
            for part in books:
                if inside(part["quad"], whole["quad"]) and runs_alongside(part["quad"], whole["quad"]):
                    strip = leftover(part["quad"], whole["quad"])
                    if strip is not None:
                        tile = close_up(whole["quad"], *image.size)
                        pairs.append((whole, part, [{"quad": quad, "score": whole["score"], "tile": tile, "traced": False, "half": True}
                                                    for quad in (part["quad"], strip)]))
        self._trace(image, [half for *_, halves in pairs for half in halves])
        split = [(part, halves) for whole, part, halves in pairs if self._make_up(halves, whole)]
        for part, _ in split:
            part["half"] = True  # traced again as one of the halves
        return [half for _, halves in split for half in halves]

    @staticmethod
    def _make_up(halves: list[dict], whole: dict) -> bool:
        """Whether two outlines are separate spines that together are the whole."""
        one, other = (half["quad"] for half in halves)
        return (all(h["traced"] and inside(h["quad"], whole["quad"]) and runs_alongside(h["quad"], whole["quad"]) for h in halves)
                and shared_area(one, other) < MOSTLY_COVERED / 2 * min(area(one), area(other)))

    def _split(self, image, books: list[dict], found: list[dict]) -> list[dict]:
        """Replace each outline that holds two books, whether or not either was found by itself."""
        final = []
        for book in books:
            a, b, c, d = lengthwise(book["quad"])
            lines = [self._between(a + (b - a) * across, d + (c - d) * across) for across in SPLIT_LINES]
            traces = [t for line in self._traces(image, close_up(book["quad"], *image.size), lines) for t in line]
            halves = two_spines(book["quad"], traces, [f["quad"] for f in found if f is not book])
            final += [book | {"quad": half, "traced": True} for half in halves] if halves else [book]
        return final

    def _traces(self, image, tile, lines: list[list]) -> list[list[tuple[np.ndarray, float, float]]]:
        """For each line of points in the photo, the outlines the tracer sees there: corners, fill and sureness."""
        part, corner = image.crop(tile), np.array(tile[:2])
        given = self.tracer_input(images=part, input_points=[[(np.array(line) - corner).tolist() for line in lines]],
                                  return_tensors="pt", input_labels=[[[1] * len(PROMPT_POINTS)] * len(lines)]).to(self.device)
        result = self.tracer(**given, multimask_output=True)
        traces = []
        for masks, sureness in zip(result.pred_masks[0].float().cpu().numpy(), result.iou_scores[0].float().cpu().numpy(),
                                   strict=True):
            seen = []
            for mask, sure in zip(masks, sureness, strict=True):
                if fitted := fit_corners(mask > 0):
                    quad = fitted[0] * [part.width / mask.shape[1], part.height / mask.shape[0]] + corner
                    if not cut_off(quad, tile, *image.size):
                        seen.append((quad, fitted[1], float(sure)))
            traces.append(seen)
        return traces

    def _trace(self, image, books: list[dict]) -> None:
        by_tile: dict[tuple, list[dict]] = {}
        for book in books:
            by_tile.setdefault(book["tile"], []).append(book)
        for tile, group in by_tile.items():
            traces = self._traces(image, tile, [self._along(book["quad"]) for book in group])
            for book, seen in zip(group, traces, strict=True):
                best, rough = 0.0, book["quad"]
                for quad, fill, _ in seen:
                    agreement = overlap(quad, rough)
                    if fill >= MIN_TRACED_FILL and agreement > MIN_TRACE_AGREEMENT and agreement * fill > best:
                        best = agreement * fill
                        book.update(quad=quad, traced=True)

    @classmethod
    def _along(cls, quad) -> list[np.ndarray]:
        """Points on the line down the middle of a spine."""
        a, b, c, d = lengthwise(quad)
        return cls._between((a + b) / 2, (c + d) / 2)

    @staticmethod
    def _between(start, end) -> list[np.ndarray]:
        return [start + (end - start) * f for f in PROMPT_POINTS]
