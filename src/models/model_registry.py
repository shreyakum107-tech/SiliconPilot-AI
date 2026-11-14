"""
Model Registry — SiliconPilot AI
Handles saving, loading, versioning, and metadata tracking of trained models and preprocessors.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from config.settings import MODEL_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """
    Manages persistence and versioning of trained model artifacts and evaluation metadata.
    """

    def __init__(self, registry_dir: Path | None = None) -> None:
        self.registry_dir = Path(registry_dir or MODEL_DIR)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.registry_dir / "models_manifest.json"
        self._manifest = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Any]:
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load manifest ({e}); starting fresh.")
        return {}

    def _save_manifest(self) -> None:
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(self._manifest, f, indent=2)

    def save_model(
        self,
        model_name: str,
        model_obj: Any,
        preprocessor: Any = None,
        feature_names: list[str] | None = None,
        target_names: list[str] | None = None,
        metrics: Dict[str, Any] | None = None,
        dataset_name: str = "Unknown",
        description: str = "",
    ) -> Path:
        """
        Serializes the model, preprocessor, and saves metadata into the registry.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_tag = f"{model_name}_{timestamp}"
        artifact_path = self.registry_dir / f"{version_tag}.joblib"

        bundle = {
            "model": model_obj,
            "preprocessor": preprocessor,
            "feature_names": feature_names or [],
            "target_names": target_names or [],
            "metrics": metrics or {},
            "dataset_name": dataset_name,
            "description": description,
            "saved_at": timestamp,
        }

        joblib.dump(bundle, artifact_path)
        logger.info(f"Model bundle saved to {artifact_path}")

        # Update manifest
        self._manifest[model_name] = {
            "latest_artifact": str(artifact_path.name),
            "version_tag": version_tag,
            "saved_at": timestamp,
            "dataset_name": dataset_name,
            "metrics": metrics or {},
            "feature_names": feature_names or [],
            "target_names": target_names or [],
            "description": description,
        }
        self._save_manifest()
        return artifact_path

    def load_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Loads the latest trained model bundle for the given model_name.
        """
        if model_name not in self._manifest:
            logger.warning(f"Model '{model_name}' not found in registry.")
            return None

        entry = self._manifest[model_name]
        artifact_name = entry["latest_artifact"]
        artifact_path = self.registry_dir / artifact_name

        if not artifact_path.exists():
            logger.error(f"Artifact file {artifact_path} does not exist.")
            return None

        logger.info(f"Loading model bundle '{model_name}' from {artifact_path}")
        return joblib.load(artifact_path)

    def list_models(self) -> Dict[str, Any]:
        """Returns all registered models and their summary metrics."""
        return self._manifest

