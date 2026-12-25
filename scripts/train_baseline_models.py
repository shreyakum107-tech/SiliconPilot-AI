"""
SiliconPilot AI — Baseline Model Training & Evaluation Script
Trains:
  1. Layout geometry predictor on published ICLR-ADAPT data (35D actions -> Aeval, Leq_signal, Leq_power, Ncut_intermetal)
  2. Area and PEX score predictor on the published OSIRIS variants table
  3. Electrical predictor on GENERATED data (equations with noise, not simulation or benchmark data)
  4. Clean-label classifier on GENERATED data (labels drawn at random, not DRC results)
Every dataset is loaded and checked before any training starts. If one is missing or has the wrong origin, nothing is trained or saved.
Saves models to registry and outputs evaluation reports.
"""
from __future__ import annotations

from datetime import datetime
import json
import sys
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import MODEL_DIR, REPORTS_DIR
from src.data.iclr_loader import ICLRAdaptLoader
from src.data.osiris_loader import OsirisLoader
from src.data.preprocessing import DataPreprocessor
from src.data.provenance import BENCHMARK, SYNTHETIC, Provenance, require_origin, shared_provenance
from src.evaluation.model_evaluator import ModelEvaluator
from src.models.layout_predictor import LayoutPredictor
from src.models.model_registry import ModelRegistry
from src.models.performance_predictor import PerformancePredictor
from src.models.quality_classifier import QualityClassifier
from src.utils.logger import get_logger

logger = get_logger("train_pipeline")


def load_training_data() -> tuple[ICLRAdaptLoader, OsirisLoader, OsirisLoader]:
    """Load every dataset and stop if one is missing or is not the kind of data its model is documented to use."""
    iclr, variants, sample = ICLRAdaptLoader(), OsirisLoader(), OsirisLoader()
    require_origin(iclr.load(), BENCHMARK)
    require_origin(variants.load(source="parquet"), BENCHMARK)
    require_origin(sample.load(source="sample"), SYNTHETIC)
    return iclr, variants, sample


def summary_entry(model_file: str, provenance: Provenance, train_rows, test_rows, metrics: dict) -> dict:
    return {
        "model_file": model_file,
        "dataset": provenance.title,
        "data_origin": provenance.origin,
        "data_provenance": provenance.as_dict(),
        "evaluation_basis": provenance.evaluation_basis,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "metrics": metrics,
    }


def train_all_models():
    iclr_loader, variants_loader, sample_loader = load_training_data()
    registry = ModelRegistry(registry_dir=MODEL_DIR)
    eval_summary = {}

    print("\n" + "=" * 70)
    print("  SILICONPILOT AI — MACHINE LEARNING MODEL TRAINING PIPELINE")
    print("=" * 70 + "\n")

    # -----------------------------------------------------------------------
    # MODEL 1: Layout Physical Geometry Predictor (published ICLR-ADAPT data)
    # -----------------------------------------------------------------------
    print("[1/4] Training the layout geometry predictor on published ICLR-ADAPT data...")
    X_iclr, y_iclr, groups_iclr = iclr_loader.get_features_and_targets(target_type="geometry")

    preprocessor_iclr = DataPreprocessor()
    X_tr_iclr, X_te_iclr, y_tr_iclr, y_te_iclr = preprocessor_iclr.split_data(
        X_iclr, y_iclr, groups=groups_iclr, test_size=0.2, random_state=42
    )

    layout_pred = LayoutPredictor(algorithm="rf", n_estimators=100)
    iclr_metrics = layout_pred.train_and_evaluate(X_tr_iclr, X_te_iclr, y_tr_iclr, y_te_iclr)
    layout_path = layout_pred.save(registry, model_name="iclr_layout_geometry_predictor")
    eval_summary["iclr_layout_geometry_predictor"] = summary_entry(layout_path, layout_pred.provenance_, X_tr_iclr, X_te_iclr, iclr_metrics)
    print(f"  -> Model 1 saved. Mean Test MAE: {iclr_metrics['overall'].get('mean_MAE', 0):.2f}")

    # -----------------------------------------------------------------------
    # MODEL 2: OSIRIS Area & PEX Score Predictor (published OSIRIS variants table)
    # -----------------------------------------------------------------------
    print("\n[2/4] Training the area/PEX predictor on the published OSIRIS variants table...")
    X_pq, y_pq, groups_pq = variants_loader.get_features_and_targets(task="area")

    preprocessor_pq = DataPreprocessor()
    X_tr_pq, X_te_pq, y_tr_pq, y_te_pq = preprocessor_pq.split_data(
        X_pq, y_pq, groups=groups_pq, test_size=0.2, random_state=42
    )

    rf_pq = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
    rf_pq.fit(preprocessor_pq.fit_transform(X_tr_pq), y_tr_pq)
    y_pred_pq = rf_pq.predict(preprocessor_pq.transform(X_te_pq))
    osiris_pq_metrics = ModelEvaluator.evaluate_regression(y_te_pq, y_pred_pq, target_names=list(y_pq.columns))
    pq_provenance = shared_provenance(X_tr_pq, X_te_pq, y_tr_pq, y_te_pq)

    # The model sees little more than the circuit family, so compare it with simply using each family's average.
    families = [name for name in X_pq.columns if name.startswith("fam_")]
    family_means = X_te_pq[families].merge(X_tr_pq[families].join(y_tr_pq).groupby(families, as_index=False).mean(), on=families, how="left")
    osiris_pq_metrics["family_average_baseline"] = ModelEvaluator.evaluate_regression(
        y_te_pq, family_means[list(y_pq.columns)], target_names=list(y_pq.columns)
    )["per_target"]

    pq_path = registry.save_model(
        model_name="osiris_area_pex_predictor",
        model_obj=rf_pq,
        preprocessor=preprocessor_pq,
        feature_names=list(X_pq.columns),
        target_names=list(y_pq.columns),
        metrics=osiris_pq_metrics,
        dataset_name=pq_provenance.title,
        description="Estimates area and PEX scores of the published layouts; does not run extraction",
        data_provenance=pq_provenance,
    )
    eval_summary["osiris_area_pex_predictor"] = summary_entry(str(pq_path), pq_provenance, X_tr_pq, X_te_pq, osiris_pq_metrics)
    print(f"  -> Model 2 saved. Area R²: {osiris_pq_metrics['per_target']['area']['R2']:.4f}, PEX Mid R²: {osiris_pq_metrics['per_target']['pex_score_mid']['R2']:.4f}")
    print(f"     Family average alone: area R² {osiris_pq_metrics['family_average_baseline']['area']['R2']:.4f}")

    # -----------------------------------------------------------------------
    # MODEL 3: Electrical Performance Predictor (GENERATED data)
    # -----------------------------------------------------------------------
    print("\n[3/4] Training the electrical predictor on generated data (not a benchmark)...")
    X_osiris, y_osiris, groups_osiris = sample_loader.get_features_and_targets(task="performance")

    preprocessor_osiris = DataPreprocessor()
    X_tr_os, X_te_os, y_tr_os, y_te_os = preprocessor_osiris.split_data(
        X_osiris, y_osiris, groups=groups_osiris, test_size=0.2, random_state=42
    )

    perf_pred = PerformancePredictor(algorithm="et", n_estimators=120)
    osiris_metrics = perf_pred.train_and_evaluate(X_tr_os, X_te_os, y_tr_os, y_te_os)
    perf_path = perf_pred.save(registry, model_name="osiris_electrical_performance_predictor")
    eval_summary["osiris_electrical_performance_predictor"] = summary_entry(perf_path, perf_pred.provenance_, X_tr_os, X_te_os, osiris_metrics)
    print(f"  -> Model 3 saved. Mean R² on generated test rows: {osiris_metrics['overall'].get('mean_R2', 0):.4f} (DC Gain R²: {osiris_metrics['per_target']['dc_gain']['R2']:.4f})")

    # -----------------------------------------------------------------------
    # MODEL 4: Clean-label Classifier (GENERATED data)
    # -----------------------------------------------------------------------
    print("\n[4/4] Training the clean-label classifier on generated labels (not DRC results)...")
    X_qual, y_qual, groups_qual = sample_loader.get_features_and_targets(task="quality")
    preprocessor_qual = DataPreprocessor()
    X_tr_q, X_te_q, y_tr_q, y_te_q = preprocessor_qual.split_data(
        X_qual, y_qual, groups=groups_qual, test_size=0.2, random_state=42
    )

    qual_clf = QualityClassifier(algorithm="rf", n_estimators=100)
    qual_metrics = qual_clf.train_and_evaluate(X_tr_q, X_te_q, y_tr_q, y_te_q)
    qual_path = qual_clf.save(registry, model_name="layout_verification_classifier")
    eval_summary["layout_verification_classifier"] = summary_entry(qual_path, qual_clf.provenance_, X_tr_q, X_te_q, qual_metrics)
    print(f"  -> Model 4 saved. Accuracy on generated labels: {qual_metrics['Accuracy']*100:.2f}%, F1: {qual_metrics['F1']:.4f}")

    # -----------------------------------------------------------------------
    # Save Full Evaluation Report
    # -----------------------------------------------------------------------
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_json = REPORTS_DIR / "model_eval_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    report_md = REPORTS_DIR / "model_eval_report.md"
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("# SiliconPilot AI — ML Model Training & Evaluation Report\n\n")
        f.write(f"Generated at: {datetime.now().isoformat(timespec='seconds')}\n\n")
        for m_name, data in eval_summary.items():
            f.write(f"## {m_name.replace('_', ' ').title()}\n")
            f.write(f"- **Dataset:** {data['dataset']}\n")
            f.write(f"- **What the score means:** {data['evaluation_basis']}\n")
            f.write(f"- **Train / Test Split:** {data['train_samples']} train / {data['test_samples']} test\n")
            f.write("### Metrics:\n")
            f.write(f"```json\n{json.dumps(data['metrics'], indent=2)}\n```\n\n")

    print("\n" + "=" * 70)
    print(f"  All 4 models successfully trained and registered in {MODEL_DIR}")
    print(f"  Evaluation reports written to {report_json} and {report_md}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    train_all_models()
