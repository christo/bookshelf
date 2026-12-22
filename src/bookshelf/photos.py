"""Store originals by hash, and read the time and place a camera recorded."""

import functools
import hashlib
import io
import uuid
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
JPEG_QUALITY = 92
MAX_ENLARGE = 2
OUTLINE_SCALE = 1000


def store(root: Path, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    path = file_path(root, digest)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{uuid.uuid4().hex}.partial")  # identical images may be stored at once
        partial.write_bytes(data)
        partial.rename(path)
    return digest


def file_path(root: Path, digest: str) -> Path:
    return root / digest[:2] / digest


@functools.lru_cache(maxsize=2)
def upright(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def jpeg(im: Image.Image, long_side: int) -> bytes:
    scale = long_side / max(im.size)
    if scale != 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def region(im: Image.Image, box: tuple[float, float, float, float], long_side: int) -> bytes:
    """Part of a photo, given as left, top, right, bottom on a 0-1000 scale. Beyond the edges is black."""
    left, top, right, bottom = (round(v / OUTLINE_SCALE * size) for v, size in zip(box, im.size * 2, strict=True))
    part = im.crop((left, top, max(right, left + 1), max(bottom, top + 1)))
    return jpeg(part, min(long_side, max(part.size) * MAX_ENLARGE))


def _degrees(parts, ref: str) -> float:
    d, m, s = (float(p) for p in parts)
    value = d + m / 60 + s / 3600
    return -value if ref in ("S", "W") else value


def metadata(data: bytes) -> dict:
    """Return {'taken_at', 'location'}; None where the file does not say."""
    found = {"taken_at": None, "location": None}
    with Image.open(io.BytesIO(data)) as im:
        exif = im.getexif()
    detail = exif.get_ifd(ExifTags.IFD.Exif)
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    try:
        taken = datetime.strptime(str(detail[ExifTags.Base.DateTimeOriginal]).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        offset = str(detail.get(ExifTags.Base.OffsetTimeOriginal, "")).strip("\0 ")
        found["taken_at"] = datetime.fromisoformat(taken.isoformat() + offset).isoformat()
    except (KeyError, ValueError):
        pass
    try:
        accuracy = gps.get(ExifTags.GPS.GPSHPositioningError)
        found["location"] = {
            "latitude": _degrees(gps[ExifTags.GPS.GPSLatitude], gps[ExifTags.GPS.GPSLatitudeRef]),
            "longitude": _degrees(gps[ExifTags.GPS.GPSLongitude], gps[ExifTags.GPS.GPSLongitudeRef]),
            "accuracy_m": float(accuracy) if accuracy is not None else None}
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        pass
    return found
