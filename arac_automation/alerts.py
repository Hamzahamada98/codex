"""Task 3: detection, classification, reporting and notification of alerts."""

from __future__ import annotations

import csv
import json
import logging
import smtplib
from dataclasses import asdict, dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from .limits import PointLimits

logger = logging.getLogger("arac_automation")

_SEVERITY_ORDER = ["critical", "major", "minor"]
_VALID_ENCRYPTION = ("starttls", "ssl", "none")


class EmailConfigError(Exception):
    """Raised when email is enabled but SMTP settings or credentials are incomplete."""


@dataclass
class Alert:
    point_id: str
    value: float
    low_limit: float
    high_limit: float
    deviation_percent: float
    severity: str


class AlertProcessor:
    """Detects out-of-limit values, classifies severity and dispatches notifications."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.alerts_cfg = config.get("alerts", {})
        self.severity_thresholds = self.alerts_cfg.get(
            "severity_thresholds", {"critical": 20, "major": 10, "minor": 0}
        )
        self.output_cfg = self.alerts_cfg.get("output", {})
        self._validate_email_config()

    def _email_cfg(self) -> dict[str, Any]:
        return self.output_cfg.get("email", {}) or {}

    def _validate_email_config(self) -> None:
        """Fail early when email is on but required SMTP fields/credentials are missing."""
        email_cfg = self._email_cfg()
        if not email_cfg.get("enabled"):
            return

        missing: list[str] = []
        if not email_cfg.get("smtp_host"):
            missing.append("smtp_host")
        if not email_cfg.get("from_addr"):
            missing.append("from_addr")
        to_addrs = email_cfg.get("to_addrs") or []
        if not to_addrs:
            missing.append("to_addrs")

        auth_required = email_cfg.get("auth", True)
        if auth_required:
            if not email_cfg.get("username"):
                missing.append("username")
            if not email_cfg.get("password"):
                missing.append("password")

        encryption = str(email_cfg.get("encryption", "starttls")).lower()
        if encryption not in _VALID_ENCRYPTION:
            raise EmailConfigError(
                f"alerts.output.email.encryption must be one of {_VALID_ENCRYPTION}, "
                f"got {encryption!r}"
            )

        if missing:
            raise EmailConfigError(
                "alerts.output.email.enabled is true but required field(s) are "
                f"missing or unresolved: {missing}. Set the matching environment "
                "variables (or config values), set email.auth to false for "
                "unauthenticated SMTP, or disable email."
            )

    def _classify_severity(self, deviation_percent: float) -> str:
        for severity in _SEVERITY_ORDER:
            threshold = self.severity_thresholds.get(severity)
            if threshold is not None and deviation_percent >= threshold:
                return severity
        return "minor"

    def detect(
        self,
        limits_by_point: dict[str, PointLimits],
        latest_values: dict[str, float],
    ) -> list[Alert]:
        """Compare latest_values against each point's computed limits."""
        alerts: list[Alert] = []
        for point_id, value in latest_values.items():
            limits = limits_by_point.get(point_id)
            if limits is None:
                logger.warning(
                    "No limits configured for point '%s'; skipping alert check", point_id
                )
                continue

            if limits.low_limit <= value <= limits.high_limit:
                continue

            span = (limits.high_limit - limits.low_limit) or 1.0
            if value > limits.high_limit:
                deviation_percent = (value - limits.high_limit) / span * 100.0
            else:
                deviation_percent = (limits.low_limit - value) / span * 100.0

            severity = self._classify_severity(deviation_percent)
            alerts.append(
                Alert(
                    point_id=point_id,
                    value=value,
                    low_limit=limits.low_limit,
                    high_limit=limits.high_limit,
                    deviation_percent=round(deviation_percent, 2),
                    severity=severity,
                )
            )

        severity_rank = {s: i for i, s in enumerate(_SEVERITY_ORDER)}
        alerts.sort(key=lambda a: severity_rank.get(a.severity, len(_SEVERITY_ORDER)))
        logger.info("Alert detection complete: %d alert(s) raised", len(alerts))
        return alerts

    def generate_report(self, alerts: list[Alert]) -> Path | None:
        report_path = self.output_cfg.get("report_csv")
        if not report_path:
            return None
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "point_id", "value", "low_limit", "high_limit",
            "deviation_percent", "severity",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for alert in alerts:
                writer.writerow(asdict(alert))
        logger.info("Alert report written to %s (%d alert(s))", out_path, len(alerts))
        return out_path

    def _write_dashboard_feed(self, alerts: list[Alert]) -> None:
        dashboard_path = self.output_cfg.get("dashboard_json")
        if not dashboard_path:
            return
        out_path = Path(dashboard_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump([asdict(a) for a in alerts], fh, ensure_ascii=False, indent=2)
        logger.info("Dashboard feed updated: %s (%d alert(s))", out_path, len(alerts))

    def _open_smtp(self, email_cfg: dict[str, Any]):
        """Return an SMTP connection using ssl, STARTTLS, or plain TCP."""
        encryption = str(email_cfg.get("encryption", "starttls")).lower()
        host = email_cfg["smtp_host"]
        default_port = 465 if encryption == "ssl" else 587
        port = email_cfg.get("smtp_port", default_port)

        if encryption == "ssl":
            return smtplib.SMTP_SSL(host, port)
        return smtplib.SMTP(host, port)

    def _send_email(self, alerts: list[Alert]) -> None:
        email_cfg = self._email_cfg()
        if not email_cfg.get("enabled"):
            return

        min_severity = email_cfg.get("min_severity", "minor")
        min_rank = _SEVERITY_ORDER.index(min_severity) if min_severity in _SEVERITY_ORDER else len(_SEVERITY_ORDER)
        to_send = [
            a for a in alerts
            if _SEVERITY_ORDER.index(a.severity) <= min_rank
        ]
        if not to_send:
            return

        body_lines = [
            f"{a.severity.upper():8} | point={a.point_id} value={a.value} "
            f"limits=[{a.low_limit}, {a.high_limit}] deviation={a.deviation_percent}%"
            for a in to_send
        ]
        message = EmailMessage()
        message["Subject"] = f"[ARAC] {len(to_send)} alert(s) detected"
        message["From"] = email_cfg["from_addr"]
        message["To"] = ", ".join(email_cfg["to_addrs"])
        message.set_content("\n".join(body_lines))

        encryption = str(email_cfg.get("encryption", "starttls")).lower()
        try:
            with self._open_smtp(email_cfg) as server:
                if encryption == "starttls":
                    server.starttls()
                username = email_cfg.get("username")
                password = email_cfg.get("password")
                if username and password:
                    server.login(username, password)
                server.send_message(message)
            logger.info("Alert email sent to %s", message["To"])
        except (smtplib.SMTPException, OSError) as exc:
            logger.error("Failed to send alert email: %s", exc)

    def notify(self, alerts: list[Alert]) -> None:
        # Always refresh the dashboard feed, including an all-clear (empty list),
        # so a previous run cannot leave stale alerts on the dashboard.
        if alerts:
            for alert in alerts:
                log_fn = logger.error if alert.severity == "critical" else logger.warning
                log_fn(
                    "ALERT [%s] point=%s value=%s limits=[%s, %s] deviation=%s%%",
                    alert.severity, alert.point_id, alert.value,
                    alert.low_limit, alert.high_limit, alert.deviation_percent,
                )
        else:
            logger.info("No alerts to notify; writing cleared dashboard feed.")
        self._write_dashboard_feed(alerts)
        if alerts:
            self._send_email(alerts)

    def process(
        self,
        limits_by_point: dict[str, PointLimits],
        latest_values: dict[str, float],
    ) -> list[Alert]:
        alerts = self.detect(limits_by_point, latest_values)
        self.generate_report(alerts)
        self.notify(alerts)
        return alerts
