# 📊 MLOps Maturity Model

[![CI](https://github.com/yourusername/mlops-maturity-model/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/mlops-maturity-model/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Comprehensive MLOps maturity assessment framework with drift detection, model registry, experiment tracking, and alerting — all via REST API.

## Problem

Organizations adopting ML lack a structured way to assess their MLOps maturity, identify gaps, and prioritize improvements. Production ML systems need monitoring, versioning, and governance that most teams implement ad-hoc.

## Solution

A unified framework that provides:
- **Maturity Assessment** across 8 dimensions (Level 0-4, aligned with Google's MLOps model)
- **Model Registry** with versioning and lifecycle management (staging → production → archived)
- **Experiment Tracking** with comparison and best-run retrieval
- **Data Drift Detection** using PSI + KS tests with automated alerting
- **Alert Management** with configurable rules and severity levels

## Architecture

```mermaid
graph TD
    A[Assessment Engine] --> B[8 Dimensions<br>Level 0-4]
    B --> C[Gap Analysis<br>Priority Actions]
    D[Experiment Tracker] --> E[Run History<br>Comparison]
    F[Model Registry] --> G[Versioning<br>Stage Transitions]
    H[Drift Detector] --> I[PSI + KS Test<br>Per-Feature]
    I --> J[Alert Manager]
    J --> K[History + Callbacks]
    A --> L[FastAPI]
    D --> L
    F --> L
    H --> L
```

## Maturity Dimensions

| Dimension | Description |
|-----------|------------|
| Data Management | Versioning, lineage, quality checks |
| Feature Engineering | Feature stores, reusability |
| Model Training | Experiment tracking, reproducibility |
| Model Evaluation | Automated testing, bias detection |
| Model Deployment | CI/CD, canary, rollback |
| Monitoring | Drift detection, alerting, SLOs |
| Governance | Registry, audit trails, compliance |
| Collaboration | Cross-team workflows, documentation |

## Quickstart

```bash
git clone https://github.com/yourusername/mlops-maturity-model.git
cd mlops-maturity-model
pip install -r requirements.txt
pytest tests/ --cov=src -v
uvicorn src.api.main:app --reload

# Run assessment
curl -X POST http://localhost:8000/assess \
  -H "Content-Type: application/json" \
  -d '{"organization":"MyOrg","scores":{"monitoring":{"current":1,"target":3},"governance":{"current":2,"target":4}}}'
```

## Docker

```bash
cd docker && docker-compose up --build
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Assessment | Custom maturity model (Google-aligned) |
| Drift Detection | SciPy (KS test), PSI |
| Registry | JSON-based local store |
| API | FastAPI |
| Testing | pytest (>70% coverage) |
