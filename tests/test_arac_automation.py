"""Automated tests for the ARAC automation toolkit.

Covers sample-data end-to-end, alert detect/classify, config env placeholders,
dashboard clear on zero alerts, column mapping, duplicates, and email config.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from arac_automation.alerts import Alert, AlertProcessor, EmailConfigError
from arac_automation.cli import main
from arac_automation.config import load_config
from arac_automation.limits import LimitAdjuster, PointLimits
from arac_automation.points import DuplicatePointError, PointManager

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_POINTS = REPO_ROOT / "arac_automation" / "sample_data" / "points_sample.csv"
SAMPLE_VALUES = REPO_ROOT / "arac_automation" / "sample_data" / "values_sample.csv"
EXAMPLE_CONFIG = REPO_ROOT / "config.example.yaml"


def _limits_section() -> dict:
    return {
        "round_decimals": 2,
        "rules": [
            {"name": "temperature", "match": {"type": "temperature"}, "tolerance_percent": 5},
            {"name": "pressure", "match": {"type": "pressure"}, "tolerance_percent": 15},
            {"name": "flow", "match": {"type": "flow"}, "tolerance_percent": 8},
            {"name": "default", "match": {}, "tolerance_percent": 10},
        ],
    }


def _alerts_section(tmp_path: Path, email: dict | None = None) -> dict:
    email_cfg = {
        "enabled": False,
        "smtp_host": "smtp.example.com",
        "smtp_port": 587,
        "encryption": "starttls",
        "from_addr": "arac-automation@example.com",
        "to_addrs": ["supervisor@example.com"],
        "min_severity": "major",
    }
    if email:
        email_cfg.update(email)
    return {
        "severity_thresholds": {"critical": 20, "major": 10, "minor": 0},
        "output": {
            "report_csv": str(tmp_path / "alerts_report.csv"),
            "dashboard_json": str(tmp_path / "dashboard_alerts.json"),
            "email": email_cfg,
        },
    }


def _config(tmp_path: Path, **overrides) -> dict:
    cfg = {
        "data_source": {"type": "csv", "path": str(SAMPLE_POINTS)},
        "points": {
            "id_column": "point_id",
            "nominal_value_column": "nominal_value",
            "required_fields": ["point_id", "name", "type", "nominal_value"],
            "on_duplicate": "error",
        },
        "limits": _limits_section(),
        "alerts": _alerts_section(tmp_path),
        "logging": {"level": "WARNING", "file": str(tmp_path / "arac.log")},
    }
    cfg.update(overrides)
    return cfg


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _in_range_values() -> dict[str, float]:
    """Values inside the sample-data limits so detection raises nothing."""
    return {
        "PT-001": 85.0,
        "PT-002": 4.2,
        "PT-003": 120.0,
        "PT-004": 90.0,
        "PT-005": 60.0,
    }


class TestSampleEndToEnd:
    def test_run_against_sample_data(self, tmp_path: Path) -> None:
        cfg = _config(tmp_path)
        points = PointManager(cfg).create_points()
        assert {p.point_id for p in points} == {
            "PT-001", "PT-002", "PT-003", "PT-004", "PT-005"
        }

        limits = LimitAdjuster(cfg).adjust_limits(points)
        limits_by_point = {r.point_id: r for r in limits}
        assert limits_by_point["PT-001"].rule_matched == "temperature"
        assert limits_by_point["PT-001"].low_limit == 80.75
        assert limits_by_point["PT-001"].high_limit == 89.25

        latest = {
            "PT-001": 86.5,
            "PT-002": 5.1,
            "PT-003": 119.0,
            "PT-004": 110.0,
            "PT-005": 15.0,
        }
        alerts = AlertProcessor(cfg).process(limits_by_point, latest)
        assert [a.point_id for a in alerts] == ["PT-002", "PT-004", "PT-005"]
        assert all(a.severity == "critical" for a in alerts)

        dashboard = json.loads((tmp_path / "dashboard_alerts.json").read_text())
        assert len(dashboard) == 3
        report_rows = list(csv.DictReader((tmp_path / "alerts_report.csv").open()))
        assert len(report_rows) == 3

    def test_cli_run_all_sample_data(self, tmp_path: Path) -> None:
        cfg = yaml.safe_load(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
        cfg["alerts"]["output"]["report_csv"] = str(tmp_path / "alerts_report.csv")
        cfg["alerts"]["output"]["dashboard_json"] = str(tmp_path / "dashboard_alerts.json")
        cfg["logging"]["file"] = str(tmp_path / "arac.log")
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        rc = main([
            "--config", str(config_path),
            "run-all",
            "--values", str(SAMPLE_VALUES),
        ])
        assert rc == 0
        dashboard = json.loads((tmp_path / "dashboard_alerts.json").read_text())
        assert len(dashboard) == 3


class TestDetectClassify:
    def _processor(self, tmp_path: Path) -> AlertProcessor:
        return AlertProcessor(_config(tmp_path))

    def _limits(self) -> dict[str, PointLimits]:
        return {
            "P1": PointLimits(
                point_id="P1",
                nominal_value=50.0,
                low_limit=0.0,
                high_limit=100.0,
                tolerance_percent=10.0,
                rule_matched="default",
            )
        }

    def test_classify_severity_tiers(self, tmp_path: Path) -> None:
        processor = self._processor(tmp_path)
        limits = self._limits()

        critical = processor.detect(limits, {"P1": 130.0})
        assert len(critical) == 1
        assert critical[0].severity == "critical"
        assert critical[0].deviation_percent == 30.0

        major = processor.detect(limits, {"P1": 115.0})
        assert major[0].severity == "major"
        assert major[0].deviation_percent == 15.0

        minor = processor.detect(limits, {"P1": 105.0})
        assert minor[0].severity == "minor"
        assert minor[0].deviation_percent == 5.0

        none = processor.detect(limits, {"P1": 50.0})
        assert none == []

    def test_below_low_limit(self, tmp_path: Path) -> None:
        processor = self._processor(tmp_path)
        alerts = processor.detect(self._limits(), {"P1": -20.0})
        assert len(alerts) == 1
        assert alerts[0].deviation_percent == 20.0
        assert alerts[0].severity == "critical"

    def test_unknown_point_skipped(self, tmp_path: Path) -> None:
        processor = self._processor(tmp_path)
        alerts = processor.detect(self._limits(), {"UNKNOWN": 999.0})
        assert alerts == []


class TestConfigEnvPlaceholder:
    def test_missing_env_placeholder_becomes_none(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ARAC_TEST_UNSET_SECRET", raising=False)
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            yaml.safe_dump({
                "data_source": {"type": "csv", "path": str(SAMPLE_POINTS)},
                "points": {"id_column": "point_id"},
                "limits": {"rules": [{"name": "default", "match": {}, "tolerance_percent": 10}]},
                "alerts": {
                    "output": {
                        "email": {
                            "enabled": False,
                            "username": "${ENV:ARAC_TEST_UNSET_SECRET}",
                            "password": "${ENV:ARAC_TEST_UNSET_SECRET}",
                        }
                    }
                },
            }),
            encoding="utf-8",
        )
        loaded = load_config(cfg_path)
        assert loaded["alerts"]["output"]["email"]["username"] is None
        assert loaded["alerts"]["output"]["email"]["password"] is None

    def test_set_env_placeholder_is_resolved(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARAC_TEST_SET_SECRET", "s3cret")
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            yaml.safe_dump({
                "data_source": {"type": "csv", "path": "x.csv"},
                "points": {},
                "limits": {"rules": []},
                "alerts": {"token": "${ENV:ARAC_TEST_SET_SECRET}"},
            }),
            encoding="utf-8",
        )
        loaded = load_config(cfg_path)
        assert loaded["alerts"]["token"] == "s3cret"


class TestDashboardClear:
    def test_zero_alerts_clears_stale_dashboard_and_report(self, tmp_path: Path) -> None:
        cfg = _config(tmp_path)
        dashboard = tmp_path / "dashboard_alerts.json"
        report = tmp_path / "alerts_report.csv"
        dashboard.write_text(
            json.dumps([{"point_id": "STALE", "severity": "critical"}]),
            encoding="utf-8",
        )
        report.write_text("point_id,value\nSTALE,1\n", encoding="utf-8")

        points = PointManager(cfg).create_points()
        limits_by_point = {r.point_id: r for r in LimitAdjuster(cfg).adjust_limits(points)}
        alerts = AlertProcessor(cfg).process(limits_by_point, _in_range_values())
        assert alerts == []

        assert json.loads(dashboard.read_text()) == []
        report_rows = list(csv.DictReader(report.open()))
        assert report_rows == []


class TestIdColumnMapping:
    def test_custom_id_and_nominal_columns(self, tmp_path: Path) -> None:
        csv_path = _write_csv(
            tmp_path / "custom_points.csv",
            [
                {
                    "id": "S-1",
                    "name": "Sensor 1",
                    "type": "temperature",
                    "setpoint": "100.0",
                    "unit": "C",
                }
            ],
            ["id", "name", "type", "setpoint", "unit"],
        )
        cfg = _config(
            tmp_path,
            data_source={"type": "csv", "path": str(csv_path)},
            points={
                "id_column": "id",
                "nominal_value_column": "setpoint",
                # Legacy required_fields names: must be rewritten to mapped columns.
                "required_fields": ["point_id", "name", "type", "nominal_value"],
                "on_duplicate": "error",
            },
        )
        points = PointManager(cfg).create_points()
        assert len(points) == 1
        assert points[0].point_id == "S-1"
        assert points[0].nominal_value == 100.0
        assert points[0].type == "temperature"

    def test_sample_csv_defaults_still_work(self, tmp_path: Path) -> None:
        points = PointManager(_config(tmp_path)).create_points()
        assert len(points) == 5
        assert points[0].point_id.startswith("PT-")


class TestDuplicatePolicy:
    def _dup_config(self, tmp_path: Path, on_duplicate: str) -> dict:
        csv_path = _write_csv(
            tmp_path / "dups.csv",
            [
                {"point_id": "P1", "name": "First", "type": "level", "nominal_value": "10"},
                {"point_id": "P1", "name": "Second", "type": "level", "nominal_value": "99"},
                {"point_id": "P2", "name": "Other", "type": "level", "nominal_value": "5"},
            ],
            ["point_id", "name", "type", "nominal_value"],
        )
        return _config(
            tmp_path,
            data_source={"type": "csv", "path": str(csv_path)},
            points={
                "id_column": "point_id",
                "required_fields": ["point_id", "name", "type", "nominal_value"],
                "on_duplicate": on_duplicate,
            },
        )

    def test_error_is_default_and_aborts(self, tmp_path: Path) -> None:
        cfg = self._dup_config(tmp_path, "error")
        with pytest.raises(DuplicatePointError, match="P1"):
            PointManager(cfg).create_points()

    def test_skip_keeps_first(self, tmp_path: Path) -> None:
        points = PointManager(self._dup_config(tmp_path, "skip")).create_points()
        by_id = {p.point_id: p for p in points}
        assert set(by_id) == {"P1", "P2"}
        assert by_id["P1"].name == "First"
        assert by_id["P1"].nominal_value == 10.0

    def test_keep_last_replaces(self, tmp_path: Path) -> None:
        points = PointManager(self._dup_config(tmp_path, "keep_last")).create_points()
        by_id = {p.point_id: p for p in points}
        assert by_id["P1"].name == "Second"
        assert by_id["P1"].nominal_value == 99.0

    def test_invalid_policy_rejected(self, tmp_path: Path) -> None:
        cfg = _config(tmp_path, points={"on_duplicate": "whatever"})
        with pytest.raises(ValueError, match="on_duplicate"):
            PointManager(cfg)


class TestEmailConfig:
    def test_enabled_without_credentials_fails_early(self, tmp_path: Path) -> None:
        cfg = _config(
            tmp_path,
            alerts=_alerts_section(
                tmp_path,
                {
                    "enabled": True,
                    "username": None,
                    "password": None,
                },
            ),
        )
        with pytest.raises(EmailConfigError, match="username"):
            AlertProcessor(cfg)

    def test_enabled_unauthenticated_smtp_is_allowed(self, tmp_path: Path) -> None:
        cfg = _config(
            tmp_path,
            alerts=_alerts_section(
                tmp_path,
                {
                    "enabled": True,
                    "auth": False,
                    "username": None,
                    "password": None,
                    "encryption": "none",
                },
            ),
        )
        AlertProcessor(cfg)  # must not raise

    def test_invalid_encryption_rejected(self, tmp_path: Path) -> None:
        cfg = _config(
            tmp_path,
            alerts=_alerts_section(
                tmp_path,
                {
                    "enabled": True,
                    "auth": False,
                    "encryption": "tls1.3",
                },
            ),
        )
        with pytest.raises(EmailConfigError, match="encryption"):
            AlertProcessor(cfg)

    def test_open_smtp_uses_ssl_or_plain(self, tmp_path: Path) -> None:
        processor = AlertProcessor(_config(tmp_path))
        email_ssl = {"smtp_host": "smtp.example.com", "smtp_port": 465, "encryption": "ssl"}
        email_plain = {"smtp_host": "smtp.example.com", "smtp_port": 25, "encryption": "none"}

        with patch("arac_automation.alerts.smtplib.SMTP_SSL") as ssl_ctor:
            processor._open_smtp(email_ssl)
            ssl_ctor.assert_called_once_with("smtp.example.com", 465)

        with patch("arac_automation.alerts.smtplib.SMTP") as smtp_ctor:
            processor._open_smtp(email_plain)
            smtp_ctor.assert_called_once_with("smtp.example.com", 25)

    def test_starttls_called_when_sending(self, tmp_path: Path) -> None:
        cfg = _config(
            tmp_path,
            alerts=_alerts_section(
                tmp_path,
                {
                    "enabled": True,
                    "auth": True,
                    "username": "user",
                    "password": "pass",
                    "encryption": "starttls",
                },
            ),
        )
        processor = AlertProcessor(cfg)
        alert = Alert(
            point_id="P1",
            value=1.0,
            low_limit=0.0,
            high_limit=0.5,
            deviation_percent=25.0,
            severity="critical",
        )
        server = MagicMock()
        with patch.object(processor, "_open_smtp", return_value=server):
            server.__enter__.return_value = server
            server.__exit__.return_value = False
            processor._send_email([alert])
        server.starttls.assert_called_once()
        server.login.assert_called_once_with("user", "pass")
        server.send_message.assert_called_once()
