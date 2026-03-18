"""MLOps Maturity Model — Assessment framework based on Google/Microsoft maturity levels.

Defines 5 maturity levels (0-4) across 8 capability dimensions, with scoring
logic and gap analysis for actionable recommendations.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any
from loguru import logger


class MaturityLevel(IntEnum):
    """MLOps maturity levels (aligned with Google MLOps maturity model)."""
    LEVEL_0_MANUAL = 0       # No MLOps — manual, script-based
    LEVEL_1_DEVOPS = 1       # DevOps but no MLOps — CI/CD for code only
    LEVEL_2_AUTOMATED = 2    # Automated training pipeline
    LEVEL_3_CI_CD_ML = 3     # CI/CD for ML — automated testing + deployment
    LEVEL_4_FULL_MLOPS = 4   # Full MLOps — continuous monitoring + retraining


CAPABILITY_DIMENSIONS = [
    "data_management",
    "feature_engineering",
    "model_training",
    "model_evaluation",
    "model_deployment",
    "monitoring",
    "governance",
    "collaboration",
]

DIMENSION_DESCRIPTIONS = {
    "data_management": "Data versioning, lineage tracking, quality checks",
    "feature_engineering": "Feature stores, automated pipelines, reusability",
    "model_training": "Reproducibility, experiment tracking, hyperparameter tuning",
    "model_evaluation": "Automated testing, bias detection, performance benchmarks",
    "model_deployment": "CI/CD for models, canary/blue-green, rollback",
    "monitoring": "Data drift, model drift, alerting, SLOs",
    "governance": "Model registry, audit trails, access control, compliance",
    "collaboration": "Cross-team workflows, documentation, knowledge sharing",
}

# Rubric: what each score means per dimension
RUBRIC: dict[str, dict[int, str]] = {
    "data_management": {
        0: "Ad-hoc scripts, no versioning",
        1: "Basic version control for data scripts",
        2: "Data versioning (DVC/LakeFS), automated quality checks",
        3: "Full lineage tracking, automated schema validation",
        4: "Data contracts, real-time quality monitoring, self-healing pipelines",
    },
    "feature_engineering": {
        0: "Inline feature code in notebooks",
        1: "Shared utility functions",
        2: "Centralized feature pipelines",
        3: "Feature store with versioning and discovery",
        4: "Real-time + batch feature serving, automated feature selection",
    },
    "model_training": {
        0: "Manual training in notebooks",
        1: "Scripts with basic logging",
        2: "Experiment tracking (MLflow/W&B), reproducible runs",
        3: "Automated HPO, distributed training",
        4: "Continuous training triggers, auto-scaling compute",
    },
    "model_evaluation": {
        0: "Manual metric checks",
        1: "Scripted evaluation on hold-out",
        2: "Automated test suites, threshold gates",
        3: "Bias/fairness checks, data slice analysis",
        4: "Shadow scoring, A/B testing in production",
    },
    "model_deployment": {
        0: "Manual deployment (copy files)",
        1: "Scripted deployment to single env",
        2: "CI/CD pipeline for model artifacts",
        3: "Canary/blue-green, automated rollback",
        4: "Multi-model serving, feature flags, progressive rollout",
    },
    "monitoring": {
        0: "No monitoring",
        1: "Basic uptime/latency checks",
        2: "Prediction logging, manual drift checks",
        3: "Automated drift detection, alerting",
        4: "SLO-based monitoring, auto-retraining triggers",
    },
    "governance": {
        0: "No model registry",
        1: "Manual model inventory",
        2: "Model registry with metadata",
        3: "Audit trails, approval workflows",
        4: "Automated compliance checks, model cards, reproducibility proofs",
    },
    "collaboration": {
        0: "Siloed work, no documentation",
        1: "Shared notebooks/repos",
        2: "Documented APIs, code reviews",
        3: "Cross-functional teams, shared dashboards",
        4: "Self-service ML platform, internal ML community",
    },
}


@dataclass
class DimensionScore:
    """Score for a single capability dimension."""
    dimension: str
    current_score: int
    target_score: int
    evidence: str = ""
    recommendations: list[str] = field(default_factory=list)

    @property
    def gap(self) -> int:
        return self.target_score - self.current_score

    @property
    def current_description(self) -> str:
        return RUBRIC.get(self.dimension, {}).get(self.current_score, "Unknown")

    @property
    def target_description(self) -> str:
        return RUBRIC.get(self.dimension, {}).get(self.target_score, "Unknown")


@dataclass
class MaturityAssessment:
    """Complete MLOps maturity assessment for an organization."""
    organization: str
    assessor: str
    dimension_scores: list[DimensionScore] = field(default_factory=list)

    @property
    def overall_score(self) -> float:
        if not self.dimension_scores:
            return 0.0
        return sum(d.current_score for d in self.dimension_scores) / len(self.dimension_scores)

    @property
    def overall_level(self) -> MaturityLevel:
        return MaturityLevel(int(self.overall_score))

    @property
    def overall_target(self) -> float:
        if not self.dimension_scores:
            return 0.0
        return sum(d.target_score for d in self.dimension_scores) / len(self.dimension_scores)

    @property
    def gap_summary(self) -> dict[str, int]:
        return {d.dimension: d.gap for d in self.dimension_scores if d.gap > 0}

    @property
    def priority_actions(self) -> list[dict[str, Any]]:
        """Return dimensions sorted by gap (highest first) with recommendations."""
        actions = []
        for d in sorted(self.dimension_scores, key=lambda x: -x.gap):
            if d.gap > 0:
                actions.append({
                    "dimension": d.dimension,
                    "gap": d.gap,
                    "current": d.current_score,
                    "target": d.target_score,
                    "recommendations": d.recommendations or _default_recommendations(d.dimension, d.current_score),
                })
        return actions

    def to_dict(self) -> dict[str, Any]:
        return {
            "organization": self.organization,
            "assessor": self.assessor,
            "overall_score": round(self.overall_score, 2),
            "overall_level": self.overall_level.name,
            "overall_target": round(self.overall_target, 2),
            "dimensions": [
                {
                    "dimension": d.dimension,
                    "description": DIMENSION_DESCRIPTIONS.get(d.dimension, ""),
                    "current_score": d.current_score,
                    "current_description": d.current_description,
                    "target_score": d.target_score,
                    "target_description": d.target_description,
                    "gap": d.gap,
                    "evidence": d.evidence,
                }
                for d in self.dimension_scores
            ],
            "priority_actions": self.priority_actions,
        }


def _default_recommendations(dimension: str, current_score: int) -> list[str]:
    """Generate default recommendations based on current score."""
    recs: dict[str, dict[int, list[str]]] = {
        "data_management": {
            0: ["Adopt DVC or LakeFS for data versioning", "Implement Great Expectations for data quality"],
            1: ["Set up automated data validation in CI/CD", "Create data documentation standards"],
            2: ["Implement full data lineage tracking", "Add schema evolution management"],
            3: ["Deploy data contracts between teams", "Set up real-time quality monitoring"],
        },
        "monitoring": {
            0: ["Set up basic model endpoint health checks", "Log predictions to a database"],
            1: ["Implement Evidently AI or NannyML for drift detection", "Set up alerting"],
            2: ["Define SLOs for model performance", "Automate drift reports"],
            3: ["Configure auto-retraining triggers", "Implement shadow scoring"],
        },
        "model_deployment": {
            0: ["Containerize models with Docker", "Create a basic deployment script"],
            1: ["Set up CI/CD for model artifacts (GitHub Actions)", "Use model registry"],
            2: ["Implement canary deployments", "Add automated rollback"],
            3: ["Multi-model serving with feature flags", "Progressive rollout strategies"],
        },
    }
    return recs.get(dimension, {}).get(current_score, ["Consult MLOps best practices for next steps"])


def run_assessment(
    organization: str,
    assessor: str,
    scores: dict[str, dict[str, int]],
    evidence: dict[str, str] | None = None,
) -> MaturityAssessment:
    """Run a maturity assessment from score inputs.

    Args:
        organization: Organization name.
        assessor: Person performing the assessment.
        scores: Dict of dimension -> {"current": int, "target": int}.
        evidence: Optional dict of dimension -> evidence text.

    Returns:
        MaturityAssessment with gap analysis.
    """
    logger.info("Running maturity assessment for '{}'", organization)
    evidence = evidence or {}
    dimension_scores = []

    for dim in CAPABILITY_DIMENSIONS:
        if dim in scores:
            ds = DimensionScore(
                dimension=dim,
                current_score=min(max(scores[dim].get("current", 0), 0), 4),
                target_score=min(max(scores[dim].get("target", 4), 0), 4),
                evidence=evidence.get(dim, ""),
            )
            dimension_scores.append(ds)

    assessment = MaturityAssessment(
        organization=organization,
        assessor=assessor,
        dimension_scores=dimension_scores,
    )
    logger.info("Assessment complete: overall={:.1f} ({})", assessment.overall_score, assessment.overall_level.name)
    return assessment
