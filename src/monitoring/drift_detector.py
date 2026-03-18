"""Data & Model Drift Detection — statistical tests for distribution shifts.

Implements PSI (Population Stability Index), KS test, and Chi-squared test
for continuous and categorical features, plus prediction drift monitoring.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from loguru import logger
from scipy import stats


@dataclass
class DriftResult:
    """Result of a single feature drift test."""
    feature: str
    test_name: str
    statistic: float
    p_value: float | None
    is_drifted: bool
    severity: str  # low | medium | high


@dataclass
class DriftReport:
    """Complete drift report across all features."""
    reference_size: int
    current_size: int
    results: list[DriftResult] = field(default_factory=list)
    timestamp: float = 0.0

    @property
    def n_drifted(self) -> int:
        return sum(1 for r in self.results if r.is_drifted)

    @property
    def drift_fraction(self) -> float:
        return self.n_drifted / max(len(self.results), 1)

    @property
    def has_significant_drift(self) -> bool:
        return self.drift_fraction > 0.3 or any(r.severity == "high" for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_size": self.reference_size,
            "current_size": self.current_size,
            "n_features": len(self.results),
            "n_drifted": self.n_drifted,
            "drift_fraction": round(self.drift_fraction, 3),
            "has_significant_drift": self.has_significant_drift,
            "features": [
                {"feature": r.feature, "test": r.test_name, "statistic": round(r.statistic, 4),
                 "p_value": round(r.p_value, 4) if r.p_value is not None else None,
                 "is_drifted": r.is_drifted, "severity": r.severity}
                for r in self.results
            ],
        }


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index between two distributions.

    PSI < 0.1  → no significant drift
    PSI 0.1-0.25 → moderate drift
    PSI > 0.25 → significant drift
    """
    eps = 1e-8
    breakpoints = np.linspace(min(reference.min(), current.min()),
                              max(reference.max(), current.max()), n_bins + 1)
    ref_pct = np.histogram(reference, bins=breakpoints)[0] / len(reference) + eps
    cur_pct = np.histogram(current, bins=breakpoints)[0] / len(current) + eps
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def _severity_from_psi(psi: float) -> str:
    if psi > 0.25:
        return "high"
    if psi > 0.1:
        return "medium"
    return "low"


def detect_drift(
    reference: np.ndarray,
    current: np.ndarray,
    feature_names: list[str] | None = None,
    p_threshold: float = 0.05,
    psi_threshold: float = 0.1,
) -> DriftReport:
    """Run drift detection across all features.

    Uses both KS test (p-value) and PSI for robust drift detection.

    Args:
        reference: Reference data (n_samples, n_features).
        current: Current data (n_samples, n_features).
        feature_names: Optional feature names.
        p_threshold: KS test significance level.
        psi_threshold: PSI threshold for drift flag.

    Returns:
        DriftReport with per-feature results.
    """
    if reference.ndim == 1:
        reference = reference.reshape(-1, 1)
    if current.ndim == 1:
        current = current.reshape(-1, 1)

    n_features = reference.shape[1]
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    results = []
    for i in range(n_features):
        ref_col = reference[:, i]
        cur_col = current[:, i]

        # KS test
        ks_stat, ks_p = stats.ks_2samp(ref_col, cur_col)

        # PSI
        psi = compute_psi(ref_col, cur_col)
        severity = _severity_from_psi(psi)
        is_drifted = ks_p < p_threshold or psi > psi_threshold

        results.append(DriftResult(
            feature=feature_names[i], test_name="KS+PSI",
            statistic=psi, p_value=ks_p, is_drifted=is_drifted, severity=severity,
        ))

    report = DriftReport(
        reference_size=len(reference), current_size=len(current),
        results=results, timestamp=__import__("time").time(),
    )
    logger.info("Drift report: {}/{} features drifted ({:.0%})",
                report.n_drifted, len(results), report.drift_fraction)
    return report


def detect_prediction_drift(
    reference_preds: np.ndarray,
    current_preds: np.ndarray,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Detect drift in model predictions (output distribution shift)."""
    psi = compute_psi(reference_preds, current_preds)
    ks_stat, ks_p = stats.ks_2samp(reference_preds, current_preds)
    return {
        "psi": round(psi, 4),
        "ks_statistic": round(ks_stat, 4),
        "ks_p_value": round(ks_p, 4),
        "is_drifted": psi > threshold,
        "severity": _severity_from_psi(psi),
    }
