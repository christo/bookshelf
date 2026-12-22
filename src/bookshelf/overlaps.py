"""Line up photos of the same shelf, and find the same book in each of them.

Two photos show the same shelf when small details in many places line up under one shift, turn and change of size.
Outlines are then carried from one photo to the other: books that land on each other are the same copy.
"""

import functools
from pathlib import Path

import cv2
import numpy as np

from . import photos
from .outline import area, shared_area

NAME, VERSION = "sift", "spread-1"  # a new version compares all photos again
LONG_SIDE, MAX_FEATURES = 2000, 8000
CLEAR_WINNER = 0.8  # a detail counts only if its best match is this much closer than the next
MAX_ERROR = 25  # pixels; books stand at different depths, so a shelf never lines up exactly
MIN_MATCHES = 30
MIN_SPOTS, SPOT_SIZE = 12, 50  # places the matches must be spread over; unrelated photos sharing a logo reached 9, real links 17
LOOSE_ERROR, CLOSE_ERROR = 60, 8  # pixels, for refining an alignment already found
MIN_ANGLE_MATCHES = 60
MIN_SLANT_MATCHES = 12
MAX_LAYERS, MIN_LAYER_MATCHES, LAYER_DRIFT = 3, 15, 0.12  # further shelves must line up nearly as the first did
MIN_SCALE, MAX_SCALE, MAX_TURN = 0.4, 2.5, 30
SAME_COPY_OVERLAP = 0.3  # after allowing for colour
COLOUR_SIDE, COLOUR_SPREAD = 800, 45  # a small copy is enough to compare colours; difference that halves confidence
ROOM_FOR_LIGHT = 0.5  # how much of the usual colour difference between two photos to put down to lighting
MIN_VISIBLE = 20  # smallest part of a book, on the 0-1000 scale squared, that can be compared
FRAME = [[0, 0], [photos.OUTLINE_SCALE, 0], [photos.OUTLINE_SCALE] * 2, [0, photos.OUTLINE_SCALE]]


@functools.lru_cache(maxsize=128)
def details(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Points of fine detail on a 0-1000 scale by the photo's long side, and a description of each."""
    grey = np.array(photos.upright(path).convert("L"))
    scale = LONG_SIDE / max(grey.shape)
    points, described = cv2.SIFT_create(MAX_FEATURES).detectAndCompute(
        cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), None)
    if described is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    return (np.float32([p.pt for p in points]),
            np.sqrt(described / np.maximum(described.sum(1, keepdims=True), 1e-9)).astype(np.float32))


def align(a: Path, b: Path) -> tuple[list[np.ndarray], int]:
    """3x3 matrices taking details of a onto b, and how many agree with the first.

    Each shelf stands at its own distance from the camera, so a photo of two shelves may need a matrix for each.
    """
    (from_points, from_details), (to_points, to_details) = details(a), details(b)
    if min(len(from_points), len(to_points)) < MIN_MATCHES:
        return [], 0
    pairs = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32}).knnMatch(from_details, to_details, k=2)
    best = {}
    for first, second in pairs:
        if first.distance < CLEAR_WINNER * second.distance and (
                first.trainIdx not in best or first.distance < best[first.trainIdx].distance):
            best[first.trainIdx] = first
    start = from_points[[m.queryIdx for m in best.values()]].reshape(-1, 2)
    end = to_points[[m.trainIdx for m in best.values()]].reshape(-1, 2)
    first, agree = shift_turn_scale(start, end)
    matches = int(agree.sum())
    if matches < MIN_MATCHES or min(spots(start[agree]), spots(end[agree])) < MIN_SPOTS:
        return [], matches
    layers = [refined(first, start, end)]
    while len(layers) < MAX_LAYERS:
        near = np.linalg.norm(carry(start, first) - end, axis=1) < LAYER_DRIFT * LONG_SIDE
        unexplained = near & np.all([np.linalg.norm(carry(start, m) - end, axis=1) > MAX_ERROR for m in layers], axis=0)
        start, end = start[unexplained], end[unexplained]
        layer, agree = shift_turn_scale(start, end)
        if agree.sum() < MIN_LAYER_MATCHES:
            break
        layers.append(refined(layer, start, end))
    return layers, matches


def spots(points: np.ndarray) -> int:
    """How many separate places points fall in. A publisher's logo gives many matches, but all in one place."""
    return len(np.unique(points // SPOT_SIZE, axis=0))


def shift_turn_scale(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The simplest alignment most details agree on, and which ones do."""
    nobody = np.eye(3), np.zeros(len(start), bool)
    if len(start) < MIN_LAYER_MATCHES:
        return nobody
    matrix, agree = cv2.estimateAffinePartial2D(start, end, method=cv2.RANSAC, ransacReprojThreshold=MAX_ERROR,
                                                maxIters=10000, confidence=0.999)
    if matrix is None:
        return nobody
    scale, turn = np.hypot(matrix[0, 0], matrix[1, 0]), np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))
    if not (MIN_SCALE < scale < MAX_SCALE and abs(turn) < MAX_TURN):
        return nobody
    return np.vstack([matrix, [0, 0, 1]]), agree.ravel() > 0


def refined(matrix: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Allow for the camera's angle too, if enough details near the first alignment agree closely on it."""
    near = np.linalg.norm(carry(start, matrix) - end, axis=1) < LOOSE_ERROR
    start, end = start[near], end[near]
    if len(start) >= MIN_ANGLE_MATCHES:
        better, agree = cv2.findHomography(start, end, cv2.RANSAC, CLOSE_ERROR)
        if better is not None and agree.sum() >= MIN_ANGLE_MATCHES:
            return better
    if len(start) >= MIN_SLANT_MATCHES:
        better, agree = cv2.estimateAffine2D(start, end, method=cv2.RANSAC, ransacReprojThreshold=CLOSE_ERROR, maxIters=10000)
        if better is not None and agree.sum() >= MIN_SLANT_MATCHES:
            return np.vstack([better, [0, 0, 1]])
    return matrix


def between_outlines(matrix: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> list[list[float]]:
    """The same alignment for outlines, whose 0-1000 scale runs along each side of a photo."""
    def to_pixels(size):
        return np.diag([size[0] / photos.OUTLINE_SCALE, size[1] / photos.OUTLINE_SCALE, 1]) * [
            [LONG_SIDE / max(size)], [LONG_SIDE / max(size)], [1]]
    return (np.linalg.inv(to_pixels(b)) @ matrix @ to_pixels(a)).tolist()


def carry(quad, matrix) -> np.ndarray:
    points = np.column_stack([quad, np.ones(len(quad))]) @ np.array(matrix).T
    return points[:, :2] / points[:, 2:]


def visible(quad, frame) -> np.ndarray | None:
    """The part of an outline inside a frame."""
    shared, shape = cv2.intersectConvexConvex(np.float32(quad), np.float32(frame))
    return shape.reshape(-1, 2) if shape is not None and shared > MIN_VISIBLE else None


@functools.lru_cache(maxsize=32)
def small_copy(path: Path) -> np.ndarray:
    """A small photo in colours where distance is roughly what the eye sees, with outlines' 0-1000 scale."""
    image = np.array(photos.upright(path).resize((COLOUR_SIDE, COLOUR_SIDE)))
    return cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)


def colour(image: np.ndarray, shape) -> np.ndarray:
    points = np.clip(np.array(shape) * COLOUR_SIDE / photos.OUTLINE_SCALE, 0, COLOUR_SIDE - 1).astype(np.int32)
    (x1, y1), (x2, y2) = points.min(0), points.max(0)
    mask = np.zeros((y2 - y1 + 1, x2 - x1 + 1), np.uint8)
    cv2.fillConvexPoly(mask, points - [x1, y1], 1)
    return image[y1:y2 + 1, x1:x2 + 1][mask > 0].mean(0)


def same_books(a: dict[int, list], b: dict[int, list], matrices: list, pictures: tuple[np.ndarray, np.ndarray]) -> list[tuple[int, int]]:
    """Pairs that land on each other and look alike there. Best first, each used once, never swapping order."""
    found = [match for matrix in matrices for match in landing(a, b, matrix, pictures)]
    if not found:
        return []
    light = ROOM_FOR_LIGHT * np.median([difference for *_, difference in found], axis=0)
    scored = [(score * 0.5 ** (np.linalg.norm(difference - light) / COLOUR_SPREAD), s, t) for score, s, t, difference in found]
    pairs, used = [], set()
    for score, s, t in sorted(scored, reverse=True):
        if score >= SAME_COPY_OVERLAP and not {s, t} & used and not any(swapped(a[s], a[u], b[t], b[v]) for u, v in pairs):
            pairs.append((s, t))
            used |= {s, t}
    return pairs


def swapped(a_one, a_two, b_one, b_two) -> bool:
    """Whether two books side by side in both photos change places."""
    def order(one, two):
        one, two = np.array(one), np.array(two)
        beside = min(one[:, 1].max(), two[:, 1].max()) - max(one[:, 1].min(), two[:, 1].min())
        return np.sign(two[:, 0].mean() - one[:, 0].mean()) if beside > np.ptp(one[:, 1]) / 2 else 0
    return order(a_one, a_two) * order(b_one, b_two) < 0


def landing(a: dict[int, list], b: dict[int, list], matrix, pictures) -> list[tuple[float, int, int, np.ndarray]]:
    """How well each book of a, carried onto b, covers each book there, and how their colours differ where both show."""
    frame, back = carry(FRAME, matrix), np.linalg.inv(matrix)
    carried = {s: shape for s, quad in a.items() if (shape := visible(carry(quad, matrix), FRAME)) is not None}
    theirs = {s: shape for s, quad in b.items() if (shape := visible(quad, frame)) is not None}
    found = []
    for s, mine in carried.items():
        low, high = mine.min(0), mine.max(0)
        for t, other in theirs.items():
            if (other.max(0) > low).all() and (other.min(0) < high).all():
                shared = shared_area(mine, other)
                score = shared / (area(mine) + area(other) - shared)
                if score >= SAME_COPY_OVERLAP / 2:
                    found.append((score, s, t, colour(pictures[0], carry(mine, back)) - colour(pictures[1], other)))
    return found
