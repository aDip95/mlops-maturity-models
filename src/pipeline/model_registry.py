"""Model Registry — versioned model storage with lifecycle management.

Handles model registration, versioning, stage transitions (staging/production/archived),
and metadata tracking.
"""
from __future__ import annotations
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from loguru import logger


class ModelStage(str, Enum):
    NONE = "none"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    """A single model version in the registry."""
    model_name: str
    version: int
    run_id: str
    artifact_path: str
    stage: str = ModelStage.NONE.value
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    created_at: float = 0.0
    description: str = ""


class ModelRegistry:
    """Local model registry with versioning and lifecycle management.

    Features:
        - Automatic version incrementing
        - Stage transitions (none → staging → production → archived)
        - Metadata & metrics storage
        - Production model retrieval
    """

    def __init__(self, registry_dir: str = "model_registry") -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.registry_dir / "index.json"
        self._index: dict[str, list[dict]] = self._load_index()

    def _load_index(self) -> dict[str, list[dict]]:
        if self._index_path.exists():
            with open(self._index_path) as f:
                return json.load(f)
        return {}

    def _save_index(self) -> None:
        with open(self._index_path, "w") as f:
            json.dump(self._index, f, indent=2, default=str)

    def register_model(
        self, model_name: str, artifact_path: str, run_id: str = "",
        metrics: dict[str, float] | None = None, params: dict[str, Any] | None = None,
        description: str = "",
    ) -> ModelVersion:
        """Register a new model version."""
        versions = self._index.get(model_name, [])
        new_version = len(versions) + 1

        mv = ModelVersion(
            model_name=model_name, version=new_version, run_id=run_id,
            artifact_path=artifact_path, metrics=metrics or {},
            params=params or {}, created_at=time.time(), description=description,
        )

        # Copy artifact to registry
        dest_dir = self.registry_dir / model_name / f"v{new_version}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        if artifact_path:
            artifact = Path(artifact_path)
            if artifact.is_file():
                dest = dest_dir / artifact.name
                shutil.copy2(artifact, dest)
                mv.artifact_path = str(dest)

        if model_name not in self._index:
            self._index[model_name] = []
        self._index[model_name].append(asdict(mv))
        self._save_index()
        logger.info("Registered {} v{}", model_name, new_version)
        return mv

    def transition_stage(self, model_name: str, version: int, stage: ModelStage) -> ModelVersion | None:
        """Transition a model version to a new stage."""
        versions = self._index.get(model_name, [])
        for v in versions:
            if v["version"] == version:
                # If promoting to production, archive current production
                if stage == ModelStage.PRODUCTION:
                    for other in versions:
                        if other["stage"] == ModelStage.PRODUCTION.value and other["version"] != version:
                            other["stage"] = ModelStage.ARCHIVED.value
                v["stage"] = stage.value
                self._save_index()
                logger.info("{} v{} → {}", model_name, version, stage.value)
                return ModelVersion(**v)
        return None

    def get_production_model(self, model_name: str) -> ModelVersion | None:
        """Get the current production model version."""
        for v in self._index.get(model_name, []):
            if v["stage"] == ModelStage.PRODUCTION.value:
                return ModelVersion(**v)
        return None

    def get_latest_version(self, model_name: str) -> ModelVersion | None:
        """Get the latest version of a model."""
        versions = self._index.get(model_name, [])
        if versions:
            return ModelVersion(**versions[-1])
        return None

    def list_models(self) -> list[str]:
        """List all registered model names."""
        return list(self._index.keys())

    def list_versions(self, model_name: str) -> list[ModelVersion]:
        """List all versions of a model."""
        return [ModelVersion(**v) for v in self._index.get(model_name, [])]
