"""FastAPI application for MLOps Maturity Model.

Endpoints:
    POST /assess           — Run maturity assessment
    POST /drift/detect     — Detect data drift
    GET  /registry/models  — List registered models
    POST /registry/register — Register a model
    GET  /alerts/history   — Get alert history
    GET  /health           — Liveness check
"""
from __future__ import annotations
from typing import Any
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.assessment.maturity_model import CAPABILITY_DIMENSIONS, run_assessment
from src.monitoring.drift_detector import detect_drift
from src.monitoring.alerts import AlertManager, create_default_alert_rules
from src.pipeline.model_registry import ModelRegistry, ModelStage

app = FastAPI(title="MLOps Maturity Model", version="1.0.0")
_registry = ModelRegistry(registry_dir="/tmp/mlops_registry")
_alert_mgr = AlertManager()
for rule in create_default_alert_rules():
    _alert_mgr.add_rule(rule)


# --- Schemas ---

class AssessmentRequest(BaseModel):
    organization: str = Field(..., min_length=1)
    assessor: str = Field(default="anonymous")
    scores: dict[str, dict[str, int]] = Field(
        ..., description="Dict of dimension -> {current: int, target: int}")
    evidence: dict[str, str] | None = None


class DriftRequest(BaseModel):
    reference: list[list[float]] = Field(..., min_length=1)
    current: list[list[float]] = Field(..., min_length=1)
    feature_names: list[str] | None = None


class RegisterModelRequest(BaseModel):
    model_name: str = Field(..., min_length=1)
    artifact_path: str = ""
    run_id: str = ""
    metrics: dict[str, float] | None = None
    description: str = ""


class TransitionRequest(BaseModel):
    model_name: str
    version: int
    stage: str = Field(..., pattern="^(staging|production|archived)$")


# --- Endpoints ---

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy", "version": "1.0.0"}


@app.post("/assess")
async def assess(request: AssessmentRequest) -> dict[str, Any]:
    """Run maturity assessment."""
    valid_dims = set(CAPABILITY_DIMENSIONS)
    invalid = set(request.scores.keys()) - valid_dims
    if invalid:
        raise HTTPException(400, f"Invalid dimensions: {invalid}. Valid: {valid_dims}")
    assessment = run_assessment(
        request.organization, request.assessor,
        request.scores, request.evidence,
    )
    return assessment.to_dict()


@app.post("/drift/detect")
async def drift_detect(request: DriftRequest) -> dict[str, Any]:
    """Detect data drift between reference and current data."""
    try:
        ref = np.array(request.reference)
        cur = np.array(request.current)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f"Invalid data: {exc}") from exc
    report = detect_drift(ref, cur, request.feature_names)
    # Evaluate alerts
    _alert_mgr.evaluate({"drift_fraction": report.drift_fraction})
    return report.to_dict()


@app.get("/registry/models")
async def list_models() -> dict[str, Any]:
    return {"models": _registry.list_models()}


@app.post("/registry/register")
async def register_model(request: RegisterModelRequest) -> dict[str, Any]:
    mv = _registry.register_model(
        request.model_name, request.artifact_path,
        request.run_id, request.metrics, description=request.description,
    )
    return {"model_name": mv.model_name, "version": mv.version, "stage": mv.stage}


@app.post("/registry/transition")
async def transition_model(request: TransitionRequest) -> dict[str, Any]:
    stage = ModelStage(request.stage)
    mv = _registry.transition_stage(request.model_name, request.version, stage)
    if mv is None:
        raise HTTPException(404, "Model version not found")
    return {"model_name": mv.model_name, "version": mv.version, "stage": mv.stage}


@app.get("/alerts/history")
async def alerts_history(severity: str | None = None) -> dict[str, Any]:
    return {"alerts": _alert_mgr.get_history(severity)}
