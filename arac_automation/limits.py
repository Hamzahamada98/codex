"""Task 2: bulk adjustment of limits (thresholds/tolerances) per point or group."""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .points import Point

logger = logging.getLogger("arac_automation")


@dataclass
class PointLimits:
    point_id: str
    nominal_value: float
    low_limit: float
    high_limit: float
    tolerance_percent: float
    rule_matched: str


class LimitAdjuster:
    """Computes and (optionally) applies low/high limits from configurable rules.

    Rules are evaluated in order; the first rule whose ``match`` criteria are a
    subset of the point's attributes (comparing point.type, or any key in
    point.extra) wins. A rule with an empty ``match: {}`` acts as the default
    / catch-all and should normally be listed last.
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.limits_cfg = config.get("limits", {})
        self.rules: list[dict[str, Any]] = self.limits_cfg.get("rules", [])
        self.round_decimals = self.limits_cfg.get("round_decimals", 2)
        if not self.rules:
            raise ValueError("limits.rules must contain at least one rule")

    def _point_attr(self, point: Point, field_name: str) -> Any:
        if field_name == "type":
            return point.type
        if field_name == "point_id":
            return point.point_id
        return point.extra.get(field_name)

    def _match_rule(self, point: Point) -> dict[str, Any]:
        for rule in self.rules:
            criteria = rule.get("match", {})
            if all(self._point_attr(point, k) == v for k, v in criteria.items()):
                return rule
        raise ValueError(
            f"No matching limit rule (including default) for point '{point.point_id}'"
        )

    def compute_limits(self, point: Point) -> PointLimits:
        rule = self._match_rule(point)

        if "low_limit" in rule and "high_limit" in rule:
            low, high = float(rule["low_limit"]), float(rule["high_limit"])
            tolerance_percent = rule.get("tolerance_percent", 0.0)
        else:
            tolerance_percent = float(rule.get("tolerance_percent", 0))
            delta = point.nominal_value * (tolerance_percent / 100.0)
            low, high = point.nominal_value - delta, point.nominal_value + delta

        return PointLimits(
            point_id=point.point_id,
            nominal_value=point.nominal_value,
            low_limit=round(low, self.round_decimals),
            high_limit=round(high, self.round_decimals),
            tolerance_percent=tolerance_percent,
            rule_matched=rule.get("name", str(rule.get("match", {}))),
        )

    def adjust_limits(self, points: list[Point]) -> list[PointLimits]:
        results = []
        errors = 0
        for point in points:
            try:
                results.append(self.compute_limits(point))
            except ValueError as exc:
                errors += 1
                logger.warning("Could not compute limits for point: %s", exc)

        logger.info(
            "Limit adjustment complete: %d point(s) updated, %d skipped",
            len(results), errors,
        )
        return results

    @staticmethod
    def export(results: list[PointLimits], path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "point_id", "nominal_value", "low_limit", "high_limit",
            "tolerance_percent", "rule_matched",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                writer.writerow(asdict(row))
        logger.info("Exported %d limit record(s) to %s", len(results), out_path)
