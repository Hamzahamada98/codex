"""Task 1: bulk creation of measurement/control points."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import data_sources

logger = logging.getLogger("arac_automation")


@dataclass
class Point:
    point_id: str
    name: str
    type: str
    nominal_value: float
    unit: str | None = None
    coordinates: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class PointValidationError(Exception):
    """Raised for a single record that fails validation (caller decides whether to skip or abort)."""


class DuplicatePointError(Exception):
    """Raised when a duplicate point id is found and ``on_duplicate`` is ``error``."""


_VALID_ON_DUPLICATE = ("error", "skip", "keep_last")


class PointManager:
    """Creates Point objects in bulk from a configured data source."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.points_cfg = config.get("points", {})
        self.id_field = self.points_cfg.get("id_column", "point_id")
        self.nominal_field = self.points_cfg.get("nominal_value_column", "nominal_value")
        self.required_fields = self._resolve_required_fields()
        self.on_duplicate = str(self.points_cfg.get("on_duplicate", "error")).lower()
        if self.on_duplicate not in _VALID_ON_DUPLICATE:
            raise ValueError(
                f"points.on_duplicate must be one of {_VALID_ON_DUPLICATE}, "
                f"got {self.on_duplicate!r}"
            )

    def _resolve_required_fields(self) -> list[str]:
        """Build required source-column names, honouring id/nominal column mapping.

        If the user changes ``id_column`` / ``nominal_value_column`` but leaves
        the example ``required_fields`` (``point_id``, ``nominal_value``), those
        legacy names are rewritten to the configured columns so mapping stays
        consistent.
        """
        default = [self.id_field, "name", "type", self.nominal_field]
        configured = self.points_cfg.get("required_fields")
        fields = list(configured) if configured else list(default)

        if self.id_field != "point_id" and "point_id" in fields and self.id_field not in fields:
            fields = [self.id_field if f == "point_id" else f for f in fields]
        if (
            self.nominal_field != "nominal_value"
            and "nominal_value" in fields
            and self.nominal_field not in fields
        ):
            fields = [self.nominal_field if f == "nominal_value" else f for f in fields]

        for mapped in (self.id_field, self.nominal_field):
            if mapped not in fields:
                fields.append(mapped)
        return fields

    def _build_point(self, record: dict[str, Any]) -> Point:
        missing = [f for f in self.required_fields if not str(record.get(f, "")).strip()]
        if missing:
            raise PointValidationError(
                f"record missing required field(s) {missing}: {record}"
            )

        try:
            nominal_value = float(record[self.nominal_field])
        except (KeyError, TypeError, ValueError) as exc:
            raise PointValidationError(
                f"invalid {self.nominal_field} in record {record}: {exc}"
            ) from exc

        coordinates = None
        x, y, z = record.get("x"), record.get("y"), record.get("z")
        if x is not None or y is not None:
            coordinates = {"x": x, "y": y, "z": z}

        known_fields = {
            self.id_field,
            self.nominal_field,
            "point_id",
            "name",
            "type",
            "nominal_value",
            "unit",
            "x",
            "y",
            "z",
        }
        extra = {k: v for k, v in record.items() if k not in known_fields}

        return Point(
            point_id=str(record[self.id_field]).strip(),
            name=str(record.get("name", "")).strip(),
            type=str(record.get("type", "")).strip(),
            nominal_value=nominal_value,
            unit=record.get("unit"),
            coordinates=coordinates,
            extra=extra,
        )

    def create_points(self) -> list[Point]:
        """Load raw records and turn each into a validated, de-duplicated Point.

        Duplicate ``point_id`` values are governed by ``points.on_duplicate``:
        ``error`` (default) aborts the import, ``skip`` keeps the first
        occurrence, ``keep_last`` replaces with the last occurrence.
        """
        records = data_sources.load_records(self.config)

        points: dict[str, Point] = {}
        errors = 0
        duplicates: list[str] = []
        for record in records:
            try:
                point = self._build_point(record)
            except PointValidationError as exc:
                errors += 1
                logger.warning("Skipping invalid point record: %s", exc)
                continue

            if point.point_id in points:
                if self.on_duplicate == "keep_last":
                    logger.warning(
                        "Duplicate point_id '%s'; replacing previous occurrence "
                        "with this one (on_duplicate=keep_last)",
                        point.point_id,
                    )
                    points[point.point_id] = point
                elif self.on_duplicate == "skip":
                    logger.warning(
                        "Duplicate point_id '%s'; keeping the first occurrence "
                        "(on_duplicate=skip)",
                        point.point_id,
                    )
                else:
                    logger.error(
                        "Duplicate point_id '%s' encountered (on_duplicate=error)",
                        point.point_id,
                    )
                    duplicates.append(point.point_id)
                continue

            points[point.point_id] = point

        if duplicates:
            unique = sorted(set(duplicates))
            raise DuplicatePointError(
                f"Duplicate point_id(s) in source: {unique}. "
                "Set points.on_duplicate to 'skip' (keep first) or "
                "'keep_last' to allow them."
            )

        logger.info(
            "Point creation complete: %d created, %d skipped (validation errors)",
            len(points), errors,
        )
        return list(points.values())

    @staticmethod
    def export(points: list[Point], path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump([asdict(p) for p in points], fh, ensure_ascii=False, indent=2)
        logger.info("Exported %d point(s) to %s", len(points), out_path)
