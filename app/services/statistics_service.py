"""Dataset statistics and duplicate detection.

Spec sections 25 and 43.

Hashing is the expensive part, so results are cached both on the record and in
a persistent on-disk cache keyed by (path, size, mtime) -- rerunning duplicate
detection on an unchanged dataset should cost almost nothing.
"""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from app.constants import (
    ENUM_INFERENCE_MAX_CARDINALITY,
    AuthorKind,
    FieldType,
    ReviewState,
)
from app.models.dataset import DatasetStatistics, ImageRecord
from app.models.project import Project
from app.utils.image_utils import average_hash, difference_hash, hamming_distance, sha256_file
from app.utils.json_utils import read_json_safe, write_json_atomic
from app.utils.logging import get_logger
from app.utils.paths import cache_dir, normalise_key

logger = get_logger(__name__)

__all__ = [
    "DuplicateGroup",
    "HashCache",
    "StatisticsService",
    "label_distribution",
]

ProgressCallback = Callable[[int, int], None]

#: Distribution bars stop being informative past this many distinct values.
MAX_DISTRIBUTION_VALUES = 40


@dataclass(slots=True)
class DuplicateGroup:
    """A set of images that are byte-identical or perceptually similar."""

    kind: str  # "exact" | "perceptual"
    hash_value: str
    image_ids: list[str] = field(default_factory=list)
    image_names: list[str] = field(default_factory=list)
    distance: int = 0

    @property
    def size(self) -> int:
        return len(self.image_ids)

    def describe(self) -> str:
        kind = "identical" if self.kind == "exact" else f"similar (distance {self.distance})"
        return f"{self.size} {kind} images: " + ", ".join(self.image_names[:4]) + (
            f" (+{self.size - 4})" if self.size > 4 else ""
        )


# ---------------------------------------------------------------------------
# Persistent hash cache
# ---------------------------------------------------------------------------


class HashCache:
    """Caches computed hashes across sessions.

    Entries are keyed by path plus size and mtime, so editing or replacing a
    file invalidates its entry automatically without any explicit bookkeeping.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (cache_dir() / "hashes.json")
        self._entries: dict[str, dict[str, Any]] = {}
        self._loaded = False
        self._dirty = False
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        data, error = read_json_safe(self._path)
        if error is not None:
            # A corrupt cache is never a reason to fail; just start fresh.
            logger.debug("hash cache unavailable (%s)", error)
            return
        if isinstance(data, dict):
            entries = data.get("entries")
            if isinstance(entries, dict):
                self._entries = {
                    key: value for key, value in entries.items() if isinstance(value, dict)
                }

    @staticmethod
    def _stat_key(path: Path) -> tuple[str, int, int] | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        return normalise_key(path), stat.st_size, int(stat.st_mtime)

    def get(self, path: Path, algorithm: str) -> str | None:
        with self._lock:
            self._load()
            key = self._stat_key(path)
            if key is None:
                return None
            entry = self._entries.get(key[0])
            if not entry or entry.get("size") != key[1] or entry.get("mtime") != key[2]:
                return None
            value = entry.get(algorithm)
            return value if isinstance(value, str) else None

    def put(self, path: Path, algorithm: str, value: str) -> None:
        with self._lock:
            self._load()
            key = self._stat_key(path)
            if key is None:
                return
            entry = self._entries.get(key[0])
            if not entry or entry.get("size") != key[1] or entry.get("mtime") != key[2]:
                entry = {"size": key[1], "mtime": key[2]}
                self._entries[key[0]] = entry
            entry[algorithm] = value
            self._dirty = True

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            try:
                write_json_atomic(self._path, {"version": 1, "entries": self._entries})
                self._dirty = False
            except OSError as exc:
                logger.debug("could not persist hash cache: %s", exc)

    def clear(self) -> None:
        with self._lock:
            self._entries = {}
            self._dirty = True


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class _StatisticsRunnable(QRunnable):
    def __init__(self, service: "StatisticsService", work: Callable[[], Any]) -> None:
        super().__init__()
        self._service = service
        self._work = work
        self.setAutoDelete(True)

    def run(self) -> None:  # pragma: no cover - exercised via run_async
        try:
            result = self._work()
        except Exception as exc:  # noqa: BLE001
            logger.error("statistics failed", exc_info=exc)
            self._service.failed.emit(str(exc))
            return
        finally:
            self._service._running = False
        self._service.finished.emit(result)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class StatisticsService(QObject):
    """Aggregates dataset figures and finds duplicates."""

    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)  # DatasetStatistics
    duplicatesFound = pyqtSignal(object)  # list[DuplicateGroup]
    failed = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cancel = threading.Event()
        self._running = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._hash_cache = HashCache()

    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    def cancel(self) -> None:
        self._cancel.set()

    def run_async(self, project: Project, validation_report: Any = None) -> bool:
        if self._running:
            return False
        self._cancel.clear()
        self._running = True
        self._pool.start(
            _StatisticsRunnable(
                self, lambda: self.compute(project, validation_report=validation_report)
            )
        )
        return True

    def wait(self, timeout_ms: int = 60_000) -> bool:
        return self._pool.waitForDone(timeout_ms)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def compute(
        self,
        project: Project,
        *,
        validation_report: Any = None,
        progress_cb: ProgressCallback | None = None,
    ) -> DatasetStatistics:
        """Every figure the statistics dashboard shows, in one pass."""
        stats = DatasetStatistics()
        schema = project.schema_def
        images = list(project.dataset.images)
        total = len(images)
        stats.total_images = total

        value_counts: dict[str, Counter[str]] = defaultdict(Counter)
        numeric_values: dict[str, list[float]] = defaultdict(list)
        review_counts: Counter[str] = Counter()
        areas: list[float] = []
        relative_areas: list[float] = []
        aspects: list[float] = []
        hash_groups: Counter[str] = Counter()

        schema_types = {f.name: f.type for f in schema.fields}
        distribution_candidates = {
            name
            for name, field_type in schema_types.items()
            if field_type in (FieldType.ENUM, FieldType.BOOLEAN, FieldType.STRING)
        }

        for index, record in enumerate(images, start=1):
            if self._cancel.is_set():
                break

            review_counts[record.review_state.value] += 1
            if record.is_annotated:
                stats.annotated_images += 1
            else:
                stats.unannotated_images += 1
            if record.review_state.is_settled:
                stats.reviewed_images += 1
            if record.load_error:
                stats.missing_files += 1
            if record.error_count or record.load_error:
                stats.error_images += 1
            if record.sha256:
                hash_groups[record.sha256] += 1

            image_area = float(record.width * record.height) if record.has_dimensions else 0.0

            for annotation in record.annotations:
                stats.total_annotations += 1
                if annotation.provenance.is_ai_touched:
                    stats.ai_generated_annotations += 1
                if annotation.provenance.last_modified_by in (
                    AuthorKind.HUMAN,
                    AuthorKind.AI_THEN_HUMAN,
                ):
                    stats.human_edited_annotations += 1

                if annotation.bbox is not None:
                    box = annotation.bbox
                    areas.append(box.area)
                    if image_area > 0:
                        relative_areas.append(box.area / image_area)
                    if box.height > 0:
                        aspects.append(box.width / box.height)

                self._accumulate_fields(
                    annotation.fields,
                    schema_types,
                    distribution_candidates,
                    value_counts,
                    numeric_values,
                )

            if progress_cb is not None:
                progress_cb(index, total)

        # -- derived ----------------------------------------------------
        if total:
            stats.average_annotations_per_image = round(stats.total_annotations / total, 2)

        stats.review_distribution = dict(review_counts)
        stats.duplicate_groups = sum(1 for count in hash_groups.values() if count > 1)

        stats.field_distributions = {
            name: dict(counter.most_common(MAX_DISTRIBUTION_VALUES))
            for name, counter in sorted(value_counts.items())
            if counter and len(counter) <= MAX_DISTRIBUTION_VALUES
        }

        stats.numeric_summaries = {
            path: {
                "min": min(values),
                "max": max(values),
                "mean": round(sum(values) / len(values), 4),
                "sum": round(sum(values), 4),
                "count": float(len(values)),
            }
            for path, values in sorted(numeric_values.items())
            if values
        }

        if areas:
            stats.bbox_area_summary = {
                "min": round(min(areas), 1),
                "max": round(max(areas), 1),
                "mean": round(sum(areas) / len(areas), 1),
                "count": float(len(areas)),
            }
            if relative_areas:
                stats.bbox_area_summary["mean_relative"] = round(
                    sum(relative_areas) / len(relative_areas), 5
                )
            if aspects:
                stats.bbox_area_summary["mean_aspect"] = round(
                    sum(aspects) / len(aspects), 3
                )

        if validation_report is not None:
            stats.validation_errors = getattr(validation_report, "error_count", 0)
            stats.validation_warnings = getattr(validation_report, "warning_count", 0)
        else:
            stats.validation_errors = sum(r.error_count for r in images)
            stats.validation_warnings = sum(r.warning_count for r in images)

        return stats

    def _accumulate_fields(
        self,
        fields: dict[str, Any],
        schema_types: dict[str, FieldType],
        distribution_candidates: set[str],
        value_counts: dict[str, Counter[str]],
        numeric_values: dict[str, list[float]],
        prefix: str = "",
    ) -> None:
        """Walk one annotation's fields, bucketing values by kind.

        Nested numeric leaves (``scores.class_a_score``,
        ``checklist_reasoning.q1_feature_a``) are summarised individually,
        because those are exactly the values a dataset author wants to audit.
        """
        for key, value in fields.items():
            path = f"{prefix}.{key}" if prefix else key

            if isinstance(value, dict):
                self._accumulate_fields(
                    value, schema_types, distribution_candidates, value_counts,
                    numeric_values, path,
                )
                continue

            if isinstance(value, bool):
                value_counts[path]["true" if value else "false"] += 1
                continue

            if isinstance(value, (int, float)):
                numeric_values[path].append(float(value))
                continue

            if isinstance(value, list):
                for item in value:
                    if isinstance(item, (str, int, float)) and not isinstance(item, bool):
                        value_counts[path][str(item)] += 1
                continue

            if value is None or value == "":
                value_counts[path]["(empty)"] += 1
                continue

            text = str(value)
            declared = schema_types.get(path)
            # Only bucket things that plausibly form a vocabulary: declared
            # enums, or short unknown strings from a fresh import.
            if declared in (FieldType.ENUM, FieldType.BOOLEAN, FieldType.STRING) or (
                declared is None and len(text) <= 64
            ):
                value_counts[path][text] += 1

    # ------------------------------------------------------------------
    # Duplicate detection
    # ------------------------------------------------------------------

    def find_exact_duplicates(
        self,
        project: Project,
        *,
        compute_missing: bool = True,
        progress_cb: ProgressCallback | None = None,
    ) -> list[DuplicateGroup]:
        """Group byte-identical images by SHA-256 (spec 43).

        Hashes are cached onto the record and in the persistent cache, so a
        second run over an unchanged dataset does almost no work.
        """
        images = list(project.dataset.images)
        total = len(images)
        groups: dict[str, list[ImageRecord]] = defaultdict(list)

        for index, record in enumerate(images, start=1):
            if self._cancel.is_set():
                break
            digest = record.sha256
            if not digest and compute_missing:
                digest = self._hash_cache.get(record.file_path, "sha256")
                if not digest:
                    digest = sha256_file(record.file_path)
                    if digest:
                        self._hash_cache.put(record.file_path, "sha256", digest)
                record.sha256 = digest
            if digest:
                groups[digest].append(record)
            if progress_cb is not None:
                progress_cb(index, total)

        self._hash_cache.save()
        return [
            DuplicateGroup(
                kind="exact",
                hash_value=digest,
                image_ids=[r.id for r in records],
                image_names=[r.file_name for r in records],
            )
            for digest, records in groups.items()
            if len(records) > 1
        ]

    def find_perceptual_duplicates(
        self,
        project: Project,
        *,
        threshold: int = 6,
        algorithm: str = "dhash",
        progress_cb: ProgressCallback | None = None,
    ) -> list[DuplicateGroup]:
        """Group visually similar images by Hamming distance.

        Comparing every pair would be O(n^2). Images are first bucketed by the
        leading 16 bits of their hash and only compared inside a bucket. That
        can miss a near-duplicate whose top bits happen to differ, which is the
        accepted trade for keeping a 20,000-image scan tractable; raising the
        threshold does not change the bucketing.
        """
        compute = difference_hash if algorithm == "dhash" else average_hash
        images = list(project.dataset.images)
        total = len(images)
        hashed: list[tuple[ImageRecord, str]] = []

        for index, record in enumerate(images, start=1):
            if self._cancel.is_set():
                break
            digest = record.perceptual_hashes.get(algorithm)
            if not digest:
                digest = self._hash_cache.get(record.file_path, algorithm)
            if not digest:
                digest = compute(record.file_path)
                if digest:
                    self._hash_cache.put(record.file_path, algorithm, digest)
            if digest:
                record.perceptual_hashes[algorithm] = digest
                hashed.append((record, digest))
            if progress_cb is not None:
                progress_cb(index, total)

        self._hash_cache.save()

        buckets: dict[str, list[tuple[ImageRecord, str]]] = defaultdict(list)
        for record, digest in hashed:
            buckets[digest[:4]].append((record, digest))

        groups: list[DuplicateGroup] = []
        claimed: set[str] = set()
        for bucket in buckets.values():
            for position, (record, digest) in enumerate(bucket):
                if record.id in claimed:
                    continue
                similar = [(record, digest)]
                for other, other_digest in bucket[position + 1 :]:
                    if other.id in claimed:
                        continue
                    distance = hamming_distance(digest, other_digest)
                    if 0 <= distance <= threshold:
                        similar.append((other, other_digest))
                if len(similar) > 1:
                    for member, _ in similar:
                        claimed.add(member.id)
                    groups.append(
                        DuplicateGroup(
                            kind="perceptual",
                            hash_value=digest,
                            image_ids=[m.id for m, _ in similar],
                            image_names=[m.file_name for m, _ in similar],
                            distance=threshold,
                        )
                    )
        return groups

    def clear_hash_cache(self) -> None:
        self._hash_cache.clear()
        self._hash_cache.save()


# ---------------------------------------------------------------------------


def label_distribution(project: Project, field_name: str | None = None) -> dict[str, int]:
    """Counts per value of the schema's label field (or a named field)."""
    name = field_name or project.schema_def.label_field
    counter: Counter[str] = Counter()
    for record in project.dataset.images:
        for annotation in record.annotations:
            value = annotation.get_field(name)
            counter[str(value) if value not in (None, "") else "(empty)"] += 1
    return dict(counter.most_common())
