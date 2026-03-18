"""Alerting system — threshold-based alerts for model and data metrics.

Supports configurable alert rules, severity levels, and alert history.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable
import time
from loguru import logger


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class AlertRule:
    """A single alert rule definition."""
    name: str
    metric: str
    condition: str  # "gt" | "lt" | "eq" | "gte" | "lte"
    threshold: float
    severity: AlertSeverity = AlertSeverity.WARNING
    description: str = ""

    def evaluate(self, value: float) -> bool:
        """Check if the alert condition is met."""
        ops = {"gt": value > self.threshold, "lt": value < self.threshold,
               "eq": value == self.threshold, "gte": value >= self.threshold,
               "lte": value <= self.threshold}
        return ops.get(self.condition, False)


@dataclass
class Alert:
    """A triggered alert instance."""
    rule_name: str
    metric: str
    value: float
    threshold: float
    severity: str
    message: str
    timestamp: float = 0.0


class AlertManager:
    """Manages alert rules, evaluation, and history."""

    def __init__(self) -> None:
        self.rules: list[AlertRule] = []
        self.history: list[Alert] = []
        self._callbacks: list[Callable[[Alert], None]] = []

    def add_rule(self, rule: AlertRule) -> None:
        self.rules.append(rule)
        logger.info("Added alert rule: {} ({} {} {})", rule.name, rule.metric, rule.condition, rule.threshold)

    def add_callback(self, callback: Callable[[Alert], None]) -> None:
        """Register a callback for triggered alerts (e.g., Slack, email)."""
        self._callbacks.append(callback)

    def evaluate(self, metrics: dict[str, float]) -> list[Alert]:
        """Evaluate all rules against provided metrics."""
        triggered = []
        for rule in self.rules:
            if rule.metric in metrics and rule.evaluate(metrics[rule.metric]):
                alert = Alert(
                    rule_name=rule.name, metric=rule.metric,
                    value=metrics[rule.metric], threshold=rule.threshold,
                    severity=rule.severity.value,
                    message=f"{rule.name}: {rule.metric}={metrics[rule.metric]:.4f} "
                            f"({rule.condition} {rule.threshold})",
                    timestamp=time.time(),
                )
                triggered.append(alert)
                self.history.append(alert)
                logger.warning("🚨 Alert: {}", alert.message)
                for cb in self._callbacks:
                    try:
                        cb(alert)
                    except Exception as exc:
                        logger.error("Alert callback failed: {}", exc)
        return triggered

    def get_history(self, severity: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """Get alert history, optionally filtered by severity."""
        alerts = self.history
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        return [
            {"rule": a.rule_name, "metric": a.metric, "value": round(a.value, 4),
             "threshold": a.threshold, "severity": a.severity, "message": a.message,
             "timestamp": a.timestamp}
            for a in alerts[-limit:]
        ]


def create_default_alert_rules() -> list[AlertRule]:
    """Create a standard set of MLOps alert rules."""
    return [
        AlertRule("high_drift", "drift_fraction", "gt", 0.3, AlertSeverity.CRITICAL,
                  "More than 30% of features have drifted"),
        AlertRule("accuracy_drop", "accuracy", "lt", 0.8, AlertSeverity.WARNING,
                  "Model accuracy dropped below 80%"),
        AlertRule("latency_spike", "p99_latency_ms", "gt", 500, AlertSeverity.WARNING,
                  "P99 latency exceeded 500ms"),
        AlertRule("error_rate", "error_rate", "gt", 0.05, AlertSeverity.CRITICAL,
                  "Error rate exceeded 5%"),
        AlertRule("low_f1", "f1_score", "lt", 0.7, AlertSeverity.WARNING,
                  "F1 score dropped below 0.7"),
    ]
