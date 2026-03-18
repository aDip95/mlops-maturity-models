"""Tests for MLOps Maturity Model — assessment, drift, registry, alerts, API."""
from __future__ import annotations
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.assessment.maturity_model import (
    CAPABILITY_DIMENSIONS, DimensionScore, MaturityLevel, run_assessment,
)
from src.monitoring.drift_detector import compute_psi, detect_drift, detect_prediction_drift
from src.monitoring.alerts import AlertManager, AlertRule, AlertSeverity, create_default_alert_rules
from src.pipeline.experiment_tracker import ExperimentTracker
from src.pipeline.model_registry import ModelRegistry, ModelStage


# --- Maturity Assessment ---

class TestMaturityModel:
    def test_dimension_score_gap(self) -> None:
        ds = DimensionScore(dimension="monitoring", current_score=1, target_score=3)
        assert ds.gap == 2

    def test_overall_score(self) -> None:
        scores = {"monitoring": {"current": 2, "target": 4}, "governance": {"current": 1, "target": 3}}
        a = run_assessment("TestOrg", "tester", scores)
        assert 1.0 <= a.overall_score <= 2.0
        assert a.overall_level in list(MaturityLevel)

    def test_all_dimensions_valid(self) -> None:
        scores = {dim: {"current": 2, "target": 4} for dim in CAPABILITY_DIMENSIONS}
        a = run_assessment("Org", "tester", scores)
        assert len(a.dimension_scores) == 8
        assert a.overall_score == 2.0

    def test_priority_actions_sorted(self) -> None:
        scores = {"monitoring": {"current": 0, "target": 4}, "governance": {"current": 2, "target": 3}}
        a = run_assessment("Org", "t", scores)
        actions = a.priority_actions
        assert len(actions) == 2
        assert actions[0]["gap"] >= actions[1]["gap"]

    def test_to_dict(self) -> None:
        scores = {"monitoring": {"current": 1, "target": 3}}
        a = run_assessment("Org", "t", scores)
        d = a.to_dict()
        assert "organization" in d
        assert "dimensions" in d
        assert "priority_actions" in d

    def test_score_clamping(self) -> None:
        scores = {"monitoring": {"current": -1, "target": 10}}
        a = run_assessment("Org", "t", scores)
        ds = a.dimension_scores[0]
        assert ds.current_score == 0
        assert ds.target_score == 4


# --- Drift Detection ---

class TestDriftDetection:
    def test_psi_no_drift(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.normal(0, 1, 1000)
        b = rng.normal(0, 1, 1000)
        psi = compute_psi(a, b)
        assert psi < 0.1

    def test_psi_with_drift(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.normal(0, 1, 1000)
        b = rng.normal(3, 1, 1000)  # shifted mean
        psi = compute_psi(a, b)
        assert psi > 0.25

    def test_detect_drift_report(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, (500, 3))
        cur = rng.normal(0, 1, (500, 3))
        report = detect_drift(ref, cur, ["f1", "f2", "f3"])
        assert report.reference_size == 500
        assert len(report.results) == 3

    def test_detect_drift_shifted(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, (500, 2))
        cur = np.column_stack([rng.normal(5, 1, 500), rng.normal(0, 1, 500)])
        report = detect_drift(ref, cur)
        assert report.n_drifted >= 1

    def test_prediction_drift(self) -> None:
        rng = np.random.default_rng(42)
        ref_preds = rng.uniform(0, 1, 500)
        cur_preds = rng.uniform(0.3, 1.0, 500)
        result = detect_prediction_drift(ref_preds, cur_preds)
        assert "psi" in result
        assert "is_drifted" in result


# --- Alerts ---

class TestAlerts:
    def test_rule_evaluation(self) -> None:
        rule = AlertRule("test", "accuracy", "lt", 0.8, AlertSeverity.WARNING)
        assert rule.evaluate(0.7) is True
        assert rule.evaluate(0.9) is False

    def test_alert_manager(self) -> None:
        mgr = AlertManager()
        mgr.add_rule(AlertRule("test", "accuracy", "lt", 0.8, AlertSeverity.WARNING))
        alerts = mgr.evaluate({"accuracy": 0.6})
        assert len(alerts) == 1
        assert alerts[0].severity == "warning"

    def test_no_alerts(self) -> None:
        mgr = AlertManager()
        mgr.add_rule(AlertRule("test", "accuracy", "lt", 0.5))
        assert len(mgr.evaluate({"accuracy": 0.9})) == 0

    def test_default_rules(self) -> None:
        rules = create_default_alert_rules()
        assert len(rules) >= 4


# --- Experiment Tracker ---

class TestExperimentTracker:
    def test_start_end_run(self, tmp_path) -> None:
        tracker = ExperimentTracker(store_dir=str(tmp_path / "exp"))
        run_id = tracker.start_run("test_exp", params={"lr": 0.01})
        tracker.log_metrics(run_id, {"accuracy": 0.95})
        run = tracker.end_run(run_id)
        assert run is not None
        assert run.status == "completed"
        assert run.metrics["accuracy"] == 0.95

    def test_list_runs(self, tmp_path) -> None:
        tracker = ExperimentTracker(store_dir=str(tmp_path / "exp"))
        for i in range(3):
            rid = tracker.start_run("exp", params={"i": i})
            tracker.log_metrics(rid, {"acc": 0.8 + i * 0.05})
            tracker.end_run(rid)
        runs = tracker.list_runs("exp")
        assert len(runs) == 3

    def test_best_run(self, tmp_path) -> None:
        tracker = ExperimentTracker(store_dir=str(tmp_path / "exp"))
        for acc in [0.8, 0.95, 0.9]:
            rid = tracker.start_run("exp")
            tracker.log_metrics(rid, {"acc": acc})
            tracker.end_run(rid)
        best = tracker.get_best_run("exp", "acc")
        assert best is not None
        assert best.metrics["acc"] == 0.95


# --- Model Registry ---

class TestModelRegistry:
    def test_register_and_list(self, tmp_path) -> None:
        reg = ModelRegistry(registry_dir=str(tmp_path / "reg"))
        reg.register_model("fraud_detector", "", metrics={"auc": 0.9})
        reg.register_model("fraud_detector", "", metrics={"auc": 0.92})
        versions = reg.list_versions("fraud_detector")
        assert len(versions) == 2
        assert versions[1].version == 2

    def test_stage_transition(self, tmp_path) -> None:
        reg = ModelRegistry(registry_dir=str(tmp_path / "reg"))
        reg.register_model("model_a", "")
        mv = reg.transition_stage("model_a", 1, ModelStage.PRODUCTION)
        assert mv is not None
        assert mv.stage == "production"
        prod = reg.get_production_model("model_a")
        assert prod is not None

    def test_auto_archive_on_promote(self, tmp_path) -> None:
        reg = ModelRegistry(registry_dir=str(tmp_path / "reg"))
        reg.register_model("m", "")
        reg.register_model("m", "")
        reg.transition_stage("m", 1, ModelStage.PRODUCTION)
        reg.transition_stage("m", 2, ModelStage.PRODUCTION)
        versions = reg.list_versions("m")
        assert versions[0].stage == "archived"
        assert versions[1].stage == "production"


# --- API ---

class TestAPI:
    @pytest.fixture
    def client(self) -> TestClient:
        from src.api.main import app
        return TestClient(app)

    def test_health(self, client) -> None:
        assert client.get("/health").status_code == 200

    def test_assess(self, client) -> None:
        r = client.post("/assess", json={
            "organization": "TestCo", "assessor": "tester",
            "scores": {"monitoring": {"current": 1, "target": 3},
                       "governance": {"current": 2, "target": 4}}
        })
        assert r.status_code == 200
        data = r.json()
        assert "overall_score" in data
        assert "priority_actions" in data

    def test_assess_invalid_dim(self, client) -> None:
        r = client.post("/assess", json={
            "organization": "X", "scores": {"fake_dim": {"current": 1, "target": 2}}
        })
        assert r.status_code == 400

    def test_drift_detect(self, client) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, (100, 2)).tolist()
        cur = rng.normal(0, 1, (100, 2)).tolist()
        r = client.post("/drift/detect", json={"reference": ref, "current": cur})
        assert r.status_code == 200
        assert "n_drifted" in r.json()

    def test_registry_flow(self, client) -> None:
        r = client.post("/registry/register", json={"model_name": "test_model", "metrics": {"acc": 0.9}})
        assert r.status_code == 200
        r2 = client.get("/registry/models")
        assert "test_model" in r2.json()["models"]

    def test_alerts_history(self, client) -> None:
        r = client.get("/alerts/history")
        assert r.status_code == 200
