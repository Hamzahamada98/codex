"""Command-line entry point orchestrating the three ARAC automation tasks.

Usage:
    python -m arac_automation.cli create-points   --config config.example.yaml
    python -m arac_automation.cli adjust-limits    --config config.example.yaml
    python -m arac_automation.cli process-alerts   --config config.example.yaml --values values.csv
    python -m arac_automation.cli run-all          --config config.example.yaml --values values.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from . import config as config_module
from .alerts import AlertProcessor
from .limits import LimitAdjuster
from .logging_setup import setup_logging
from .points import PointManager


def _load_latest_values(path: str) -> dict[str, float]:
    """Read a simple 'point_id,value' CSV of the latest measured values."""
    values: dict[str, float] = {}
    with Path(path).open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            values[row["point_id"].strip()] = float(row["value"])
    return values


def cmd_create_points(cfg: dict, args: argparse.Namespace) -> list:
    manager = PointManager(cfg)
    points = manager.create_points()
    if args.export:
        manager.export(points, args.export)
    return points


def cmd_adjust_limits(cfg: dict, args: argparse.Namespace, points=None) -> list:
    points = points if points is not None else PointManager(cfg).create_points()
    adjuster = LimitAdjuster(cfg)
    results = adjuster.adjust_limits(points)
    if args.export:
        adjuster.export(results, args.export)
    return results


def cmd_process_alerts(cfg: dict, args: argparse.Namespace, limits_results=None) -> list:
    if limits_results is None:
        points = PointManager(cfg).create_points()
        limits_results = LimitAdjuster(cfg).adjust_limits(points)
    limits_by_point = {r.point_id: r for r in limits_results}

    if not args.values:
        raise SystemExit("process-alerts requires --values <path-to-latest-values.csv>")
    latest_values = _load_latest_values(args.values)

    processor = AlertProcessor(cfg)
    return processor.process(limits_by_point, latest_values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ARAC recurring-task automation")
    parser.add_argument("--config", required=True, help="Path to the YAML config file")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_create = subparsers.add_parser("create-points", help="Bulk-create measurement points")
    p_create.add_argument("--export", help="Optional path to export created points as JSON")

    p_limits = subparsers.add_parser("adjust-limits", help="Bulk-adjust thresholds/tolerances")
    p_limits.add_argument("--export", help="Optional path to export computed limits as CSV")

    p_alerts = subparsers.add_parser("process-alerts", help="Detect, classify and notify alerts")
    p_alerts.add_argument("--values", required=True, help="CSV of latest values: point_id,value")

    p_all = subparsers.add_parser("run-all", help="Run all three tasks in sequence")
    p_all.add_argument("--values", required=True, help="CSV of latest values: point_id,value")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = config_module.load_config(args.config)
    logger = setup_logging(cfg)

    try:
        if args.command == "create-points":
            cmd_create_points(cfg, args)
        elif args.command == "adjust-limits":
            cmd_adjust_limits(cfg, args)
        elif args.command == "process-alerts":
            cmd_process_alerts(cfg, args)
        elif args.command == "run-all":
            points = PointManager(cfg).create_points()
            limits_results = LimitAdjuster(cfg).adjust_limits(points)
            latest_values = _load_latest_values(args.values)
            AlertProcessor(cfg).process(
                {r.point_id: r for r in limits_results}, latest_values
            )
    except Exception:
        logger.exception("ARAC automation run failed")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
