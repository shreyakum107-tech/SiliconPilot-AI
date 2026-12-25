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
from src.data.provenance import EVALUATION_BASIS, UNKNOWN, Provenance, policy_origin
from src.models.model_policy import ModelTrustPolicy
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
        self._trust_policy = ModelTrustPolicy()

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
        data_provenance: Provenance | None = None,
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

        recorded = {}
        if data_provenance is not None:
            recorded = {"data_provenance": data_provenance.as_dict(), "evaluation_basis": data_provenance.evaluation_basis}
            bundle.update(recorded)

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
            **recorded,
        }
        self._save_manifest()
        return artifact_path

    def load_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """
        Loads only approved model bundles. Signature and bundle format remain stable.
        """
        status = self.get_model_status(model_name)
        if status.get("trust_label") != "approved":
            logger.warning("Model '%s' is not approved for default loading (trust=%s).", model_name, status.get("trust_label"))
            return None
        return self._load_registered_bundle(model_name)

    def load_model_for_permitted_use(self, model_name: str, use_case: str) -> Optional[Dict[str, Any]]:
        """Load an exploratory model only for a use explicitly listed by policy."""
        status = self.get_model_status(model_name)
        if status.get("trust_label") not in {"exploratory", "approved"}:
            logger.warning("Model '%s' is blocked for use '%s' (trust=%s).", model_name, use_case, status.get("trust_label"))
            return None
        if use_case not in status.get("permitted_uses", []):
            logger.warning("Model '%s' is not permitted for use '%s'.", model_name, use_case)
            return None
        return self._load_registered_bundle(model_name)

    def _load_registered_bundle(self, model_name: str) -> Optional[Dict[str, Any]]:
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

    def get_model_status(self, model_name: str) -> Dict[str, Any]:
        """Return provenance and trust metadata separately from model bundles.

        A model loses its permissions if its recorded training data does not match the policy, or if the policy
        names benchmark or measured data and the model has no record of its training data.
        load_model() and load_model_for_permitted_use() use this status to decide what may be loaded.
        """
        status = self._trust_policy.get_status(model_name)
        entry = self._manifest.get(model_name)
        recorded = entry.get("data_provenance") if isinstance(entry, dict) else None
        recorded_origin = recorded.get("origin") if isinstance(recorded, dict) else None
        if isinstance(entry, dict) and (recorded is not None or status["data_origin"] in {"benchmark", "measured"}):
            origin = policy_origin(recorded_origin)
            if origin != status["data_origin"]:
                # The policy describes other training data, so its approval does not cover this model.
                blocked = status["trust_label"] in {"approved", "exploratory"}
                status = {
                    **status,
                    "trust_label": "unapproved" if blocked else status["trust_label"],
                    "approved": False,
                    "permitted_uses": [],
                    "data_origin": origin,
                    "training_data": str(entry.get("dataset_name", "Unknown")),
                    "reason": (
                        "The model was trained on data of a different origin than the trust policy describes."
                        if recorded is not None else "The model has no record of its training data."
                    ),
                }
        # The recorded origin is more exact than the policy's name for it. An unhashable value counts as unknown.
        basis = EVALUATION_BASIS.get(recorded_origin if isinstance(recorded_origin, str) else UNKNOWN, EVALUATION_BASIS[UNKNOWN])
        return {**status, "evaluation_basis": basis}

