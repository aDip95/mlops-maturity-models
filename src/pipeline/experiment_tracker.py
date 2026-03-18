"""Experiment tracking — lightweight MLflow-compatible tracker.

Logs experiments, parameters, metrics, and artifacts to a local JSON store
for reproducibility and comparison.
"""
from __future__ import annotations
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from loguru import logger


@dataclass
class ExperimentRun:
    """Single experiment run with params, metrics, and artifacts."""
    run_id: str
    experiment_name: str
    timestamp: float
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    tags: dict[str, str] = field(default_factory=dict)
    status: str = "running"  # running | completed | failed
    duration_sec: float = 0.0


class ExperimentTracker:
    """Local experiment tracker with JSON-based persistence.

    Stores runs as individual JSON files in a directory, supports
    comparison, filtering, and best-run retrieval.
    """

    def __init__(self, store_dir: str = "experiments") -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._active_runs: dict[str, ExperimentRun] = {}

    def start_run(self, experiment_name: str, params: dict[str, Any] | None = None,
                  tags: dict[str, str] | None = None) -> str:
        """Start a new experiment run."""
        run_id = hashlib.sha256(f"{experiment_name}-{time.time()}".encode()).hexdigest()[:12]
        run = ExperimentRun(
            run_id=run_id, experiment_name=experiment_name,
            timestamp=time.time(), params=params or {}, tags=tags or {},
        )
        self._active_runs[run_id] = run
        logger.info("Started run {} for experiment '{}'", run_id, experiment_name)
        return run_id

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        """Log parameters to an active run."""
        if run_id in self._active_runs:
            self._active_runs[run_id].params.update(params)

    def log_metrics(self, run_id: str, metrics: dict[str, float]) -> None:
        """Log metrics to an active run."""
        if run_id in self._active_runs:
            self._active_runs[run_id].metrics.update(metrics)

    def log_artifact(self, run_id: str, artifact_path: str) -> None:
        """Register an artifact path for an active run."""
        if run_id in self._active_runs:
            self._active_runs[run_id].artifacts.append(artifact_path)

    def end_run(self, run_id: str, status: str = "completed") -> ExperimentRun | None:
        """End an active run and persist to disk."""
        run = self._active_runs.pop(run_id, None)
        if run is None:
            logger.warning("Run {} not found", run_id)
            return None
        run.status = status
        run.duration_sec = round(time.time() - run.timestamp, 2)
        self._save_run(run)
        logger.info("Ended run {} — status={}, duration={:.1f}s", run_id, status, run.duration_sec)
        return run

    def _save_run(self, run: ExperimentRun) -> None:
        """Save run to JSON file."""
        path = self.store_dir / f"{run.run_id}.json"
        with open(path, "w") as f:
            json.dump(asdict(run), f, indent=2, default=str)

    def list_runs(self, experiment_name: str | None = None) -> list[ExperimentRun]:
        """List all persisted runs, optionally filtered by experiment name."""
        runs = []
        for path in self.store_dir.glob("*.json"):
            with open(path) as f:
                data = json.load(f)
                run = ExperimentRun(**data)
                if experiment_name is None or run.experiment_name == experiment_name:
                    runs.append(run)
        return sorted(runs, key=lambda r: r.timestamp, reverse=True)

    def get_best_run(self, experiment_name: str, metric: str, minimize: bool = False) -> ExperimentRun | None:
        """Get the best run for a given experiment and metric."""
        runs = [r for r in self.list_runs(experiment_name) if metric in r.metrics and r.status == "completed"]
        if not runs:
            return None
        return min(runs, key=lambda r: r.metrics[metric]) if minimize else max(runs, key=lambda r: r.metrics[metric])

    def compare_runs(self, run_ids: list[str]) -> list[dict[str, Any]]:
        """Compare multiple runs side by side."""
        results = []
        for run_id in run_ids:
            path = self.store_dir / f"{run_id}.json"
            if path.exists():
                with open(path) as f:
                    results.append(json.load(f))
        return results
