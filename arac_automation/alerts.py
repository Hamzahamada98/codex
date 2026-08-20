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
        if not report_path or not alerts:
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
        logger.info("Alert report written to %s", out_path)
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

    def _send_email(self, alerts: list[Alert]) -> None:
        email_cfg = self.output_cfg.get("email", {})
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

        try:
            with smtplib.SMTP(email_cfg["smtp_host"], email_cfg.get("smtp_port", 587)) as server:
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
        if not alerts:
            logger.info("No alerts to notify.")
            return
        for alert in alerts:
            log_fn = logger.error if alert.severity == "critical" else logger.warning
            log_fn(
                "ALERT [%s] point=%s value=%s limits=[%s, %s] deviation=%s%%",
                alert.severity, alert.point_id, alert.value,
                alert.low_limit, alert.high_limit, alert.deviation_percent,
            )
        self._write_dashboard_feed(alerts)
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
