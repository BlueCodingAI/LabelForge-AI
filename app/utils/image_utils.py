"""Image loading, probing, hashing and non-destructive adjustment.

Nothing in this module ever writes to a source image. Adjustments produce new
arrays for preview only; the exporter is the sole component allowed to write
pixels, and only to the user-chosen output folder.
"""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFile, ImageOps

from app.constants import HASH_CHUNK_SIZE
from app.utils.paths import safe_long_path

__all__ = [
    "ImageInfo",
    "ImageAdjustments",
    "probe_image",
    "load_image",
    "load_thumbnail",
    "apply_adjustments",
    "encode_image_data_uri",
    "encode_pil_data_uri",
    "sha256_file",
    "average_hash",
    "difference_hash",
    "hamming_distance",
    "IMAGE_LOAD_ERROR",
]

# Tolerate slightly truncated JPEGs rather than failing an entire import.
ImageFile.LOAD_TRUNCATED_IMAGES = True

#: Pillow refuses very large images by default (decompression-bomb guard).
#: Dataset work legitimately involves big scans, so raise the ceiling but keep
#: a limit so a malicious file cannot exhaust memory.
Image.MAX_IMAGE_PIXELS = 512_000_000

IMAGE_LOAD_ERROR = "image could not be decoded"


@dataclass(slots=True, frozen=True)
class ImageInfo:
    """Cheap metadata read without decoding the full image."""

    path: Path
    width: int
    height: int
    format: str
    mode: str
    size_bytes: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.width > 0 and self.height > 0

    @property
    def megapixels(self) -> float:
        return (self.width * self.height) / 1_000_000.0


@dataclass(slots=True)
class ImageAdjustments:
    """Non-destructive preview adjustments.

    ``brightness``/``contrast``/``sharpness`` are Pillow enhancement factors
    where ``1.0`` is the untouched image.
    """

    brightness: float = 1.0
    contrast: float = 1.0
    sharpness: float = 1.0
    grayscale: bool = False
    max_preview_edge: int | None = None

    @property
    def is_identity(self) -> bool:
        return (
            abs(self.brightness - 1.0) < 1e-6
            and abs(self.contrast - 1.0) < 1e-6
            and abs(self.sharpness - 1.0) < 1e-6
            and not self.grayscale
            and self.max_preview_edge is None
        )

    def reset(self) -> None:
        self.brightness = 1.0
        self.contrast = 1.0
        self.sharpness = 1.0
        self.grayscale = False
        self.max_preview_edge = None


# ---------------------------------------------------------------------------
# Probing / loading
# ---------------------------------------------------------------------------


def probe_image(path: Path | str) -> ImageInfo:
    """Read dimensions and format without decoding pixel data.

    Never raises: a broken file comes back with ``error`` set so the dataset
    browser can flag it instead of the import aborting.
    """
    file_path = Path(path)
    try:
        size_bytes = file_path.stat().st_size
    except OSError as exc:
        return ImageInfo(file_path, 0, 0, "", "", 0, error=f"file not accessible: {exc.strerror or exc}")

    try:
        with Image.open(safe_long_path(file_path)) as image:
            image = ImageOps.exif_transpose(image) or image
            width, height = image.size
            return ImageInfo(
                path=file_path,
                width=int(width),
                height=int(height),
                format=(image.format or file_path.suffix.lstrip(".").upper()),
                mode=image.mode,
                size_bytes=size_bytes,
            )
    except FileNotFoundError:
        return ImageInfo(file_path, 0, 0, "", "", size_bytes, error="file not found")
    except OSError as exc:
        return ImageInfo(file_path, 0, 0, "", "", size_bytes, error=f"{IMAGE_LOAD_ERROR}: {exc}")
    except Exception as exc:  # noqa: BLE001 - Pillow raises assorted types
        return ImageInfo(file_path, 0, 0, "", "", size_bytes, error=f"{IMAGE_LOAD_ERROR}: {exc}")


def load_image(path: Path | str, *, mode: str = "RGB") -> Image.Image:
    """Load and EXIF-orient an image.

    Raises:
        OSError: when the file cannot be decoded.
    """
    with Image.open(safe_long_path(Path(path))) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image) or image
        if mode and oriented.mode != mode:
            oriented = oriented.convert(mode)
        else:
            oriented = oriented.copy()
        return oriented


def load_thumbnail(path: Path | str, size: int) -> Image.Image | None:
    """Load a downscaled preview using Pillow's fast draft mode.

    Returns ``None`` for unreadable files rather than raising, because this is
    called from background threads for every row in the browser.
    """
    try:
        with Image.open(safe_long_path(Path(path))) as image:
            # draft() lets the JPEG decoder skip most of the work.
            try:
                image.draft("RGB", (size * 2, size * 2))
            except (AttributeError, ValueError):
                pass
            image.load()
            oriented = ImageOps.exif_transpose(image) or image
            if oriented.mode not in ("RGB", "RGBA"):
                oriented = oriented.convert("RGB")
            else:
                oriented = oriented.copy()
            oriented.thumbnail((size, size), Image.Resampling.LANCZOS)
            return oriented
    except Exception:  # noqa: BLE001 - a bad file must not kill the worker
        return None


def apply_adjustments(image: Image.Image, adjustments: ImageAdjustments) -> Image.Image:
    """Return an adjusted copy; the input is never modified."""
    if adjustments.is_identity:
        return image

    result = image
    if adjustments.max_preview_edge:
        limit = adjustments.max_preview_edge
        if max(result.size) > limit:
            result = result.copy()
            result.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    if result is image:
        result = image.copy()

    if abs(adjustments.brightness - 1.0) > 1e-6:
        result = ImageEnhance.Brightness(result).enhance(adjustments.brightness)
    if abs(adjustments.contrast - 1.0) > 1e-6:
        result = ImageEnhance.Contrast(result).enhance(adjustments.contrast)
    if abs(adjustments.sharpness - 1.0) > 1e-6:
        result = ImageEnhance.Sharpness(result).enhance(adjustments.sharpness)
    if adjustments.grayscale:
        result = ImageOps.grayscale(result).convert("RGB")
    return result


# ---------------------------------------------------------------------------
# Encoding for model transport
# ---------------------------------------------------------------------------


def encode_pil_data_uri(
    image: Image.Image,
    *,
    max_edge: int = 1536,
    quality: int = 85,
    image_format: str = "JPEG",
) -> tuple[str, int]:
    """Encode a PIL image as a ``data:`` URI for an OpenAI-style request.

    Returns:
        ``(data_uri, byte_length)``. Downscales to ``max_edge`` so that a
        40-megapixel scan does not become a 60 MB request body.
    """
    work = image
    if work.mode not in ("RGB", "L"):
        work = work.convert("RGB")
    if max_edge and max(work.size) > max_edge:
        work = work.copy()
        work.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    fmt = image_format.upper()
    if fmt == "JPEG":
        if work.mode != "RGB":
            work = work.convert("RGB")
        work.save(buffer, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        work.save(buffer, format="PNG", optimize=True)
        mime = "image/png"

    payload = buffer.getvalue()
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime};base64,{encoded}", len(payload)


def encode_image_data_uri(
    path: Path | str,
    *,
    max_edge: int = 1536,
    quality: int = 85,
    crop: tuple[float, float, float, float] | None = None,
) -> tuple[str, int]:
    """Load ``path`` (optionally cropped) and encode it as a ``data:`` URI.

    Raises:
        OSError: when the image cannot be read.
    """
    image = load_image(path, mode="RGB")
    if crop is not None:
        x1, y1, x2, y2 = crop
        box = (
            max(0, int(x1)),
            max(0, int(y1)),
            min(image.width, int(round(x2))),
            min(image.height, int(round(y2))),
        )
        if box[2] > box[0] and box[3] > box[1]:
            image = image.crop(box)
    return encode_pil_data_uri(image, max_edge=max_edge, quality=quality)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def sha256_file(path: Path | str) -> str | None:
    """Streaming SHA-256 of a file, or ``None`` when unreadable."""
    digest = hashlib.sha256()
    try:
        with open(safe_long_path(Path(path)), "rb") as handle:
            while chunk := handle.read(HASH_CHUNK_SIZE):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _hash_grid(path: Path | str, size: int) -> list[int] | None:
    try:
        with Image.open(safe_long_path(Path(path))) as image:
            try:
                image.draft("L", (size * 4, size * 4))
            except (AttributeError, ValueError):
                pass
            image.load()
            small = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            return list(small.getdata())
    except Exception:  # noqa: BLE001
        return None


def average_hash(path: Path | str, size: int = 8) -> str | None:
    """Perceptual aHash as a hex string. Extension point for near-duplicates."""
    pixels = _hash_grid(path, size)
    if not pixels:
        return None
    mean = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel >= mean else "0" for pixel in pixels)
    return f"{int(bits, 2):0{size * size // 4}x}"


def difference_hash(path: Path | str, size: int = 8) -> str | None:
    """Perceptual dHash as a hex string."""
    pixels = _hash_grid(path, size + 1)
    if not pixels:
        return None
    width = size + 1
    bits: list[str] = []
    for row in range(size):
        for col in range(size):
            left = pixels[row * width + col]
            right = pixels[row * width + col + 1]
            bits.append("1" if left > right else "0")
    return f"{int(''.join(bits), 2):0{size * size // 4}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Bit distance between two hex hashes; ``-1`` when incomparable."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        return -1
    try:
        return bin(int(hash_a, 16) ^ int(hash_b, 16)).count("1")
    except ValueError:
        return -1


def pil_to_qimage_args(image: Image.Image) -> tuple[bytes, int, int, int, str]:
    """Raw buffer plus geometry for constructing a ``QImage``.

    Kept here (rather than in the UI) so the conversion is unit-testable
    without a Qt application instance.
    """
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA")
    data = image.tobytes("raw", image.mode)
    channels = 4 if image.mode == "RGBA" else 3
    bytes_per_line = channels * image.width
    fmt = "RGBA8888" if image.mode == "RGBA" else "RGB888"
    return data, image.width, image.height, bytes_per_line, fmt


def summarize_image(info: ImageInfo) -> dict[str, Any]:
    """Compact dict used by the statistics dashboard and tooltips."""
    return {
        "name": info.path.name,
        "width": info.width,
        "height": info.height,
        "format": info.format,
        "mode": info.mode,
        "megapixels": round(info.megapixels, 2),
        "size_bytes": info.size_bytes,
        "error": info.error,
    }
