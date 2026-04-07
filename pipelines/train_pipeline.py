"""
Training Pipeline
==================
End-to-end training pipeline for the Temple Pilgrim Footfall Prediction System.

Usage:
    python pipelines/train_pipeline.py --temples TVA001 TVM001 PAL001
    python pipelines/train_pipeline.py --all-temples

Steps:
  1. Load synthetic/real data for each temple
  2. Build feature matrix (panchangam + proxy + temporal + cross-temple)
  3. Train LightGBM point + quantile models
  4. Calibrate conformal prediction intervals
  5. Run evaluation and generate reports
  6. Save models to models/ directory
"""

import sys
import argparse
import logging
import datetime
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=UserWarning)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.features.feature_pipeline import TemplePilgrimFeaturePipeline
from src.models.lgbm_model import LGBMPointModel, cross_validate_lgbm
from src.models.quantile_model import LGBMIntervalModel
from src.models.rare_event_model import RareEventModel, EXTRAORDINARY_ANCHORS
from src.models.ensemble import TempleEnsemble
from src.uncertainty.conformal import SplitConformalPredictor
from src.evaluation.metrics import compute_mape_by_day_type, MAPE_TARGETS
from src.evaluation.baseline import SameFestivalLastYearBaseline
from src.evaluation.report import EvaluationReport
from src.enrichment.covid_handler import covid_handler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = project_root / "data" / "raw"
MODEL_DIR = project_root / "models"
REPORT_DIR = project_root / "reports"


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_temple_data(temple_id: str) -> dict:
    """Load all raw data files for a temple."""
    def load_csv(path):
        if path.exists():
            return pd.read_csv(path, parse_dates=["date"])
        return None

    return {
        "ticket_df": load_csv(DATA_DIR / "ticket_counters" / f"{temple_id}_tickets.csv"),
        "ground_truth_df": load_csv(DATA_DIR / "ticket_counters" / f"{temple_id}_ground_truth.csv"),
        "parking_df": load_csv(DATA_DIR / "parking" / f"{temple_id}_parking.csv"),
        "tnstc_df": load_csv(DATA_DIR / "tnstc" / f"{temple_id}_tnstc.csv"),
        "trends_df": load_csv(DATA_DIR / "google_trends" / f"{temple_id}_trends.csv"),
    }


def train_test_split_temporal(
    df: pd.DataFrame,
    test_year: int,
    date_col: str = "date",
) -> tuple:
    """Split by year: all years before test_year = train, test_year = test."""
    df[date_col] = pd.to_datetime(df[date_col])
    train = df[df[date_col].dt.year < test_year]
    test = df[df[date_col].dt.year == test_year]
    return train, test


# ---------------------------------------------------------------------------
# Single Temple Training
# ---------------------------------------------------------------------------

def train_temple(
    temple_id: str,
    test_year: int = 2024,
    model_version: str = "v1",
    run_cv: bool = True,
    save_models: bool = True,
) -> dict:
    """
    Full training run for a single temple.

    Returns evaluation results dict.
    """
    logger.info(f"Training temple: {temple_id}")

    # Load data
    data = load_temple_data(temple_id)
    if data["ticket_df"] is None:
        logger.error(f"No ticket data found for {temple_id}")
        return {"error": "no_data", "temple_id": temple_id}

    ticket_df = data["ticket_df"]
    parking_df = data.get("parking_df")
    tnstc_df = data.get("tnstc_df")
    trends_df = data.get("trends_df")

    # If ground truth available (synthetic data), use it as target
    if data.get("ground_truth_df") is not None:
        gt = data["ground_truth_df"][["date", "temple_id", "true_footfall", "festival_tier"]]
        ticket_df = ticket_df.merge(gt.rename(columns={"true_footfall": "police_footfall_estimate"}),
                                    on=["date", "temple_id"], how="left")

    logger.info(f"  Loaded {len(ticket_df)} rows")

    # Build feature pipeline
    pipeline = TemplePilgrimFeaturePipeline(
        temple_id=temple_id,
        temples_config_path=str(project_root / "config" / "temples.yaml"),
    )

    # Train-test split
    train_df, test_df = train_test_split_temporal(ticket_df, test_year)
    logger.info(f"  Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    if len(train_df) < 100:
        logger.warning(f"Insufficient training data for {temple_id}: {len(train_df)} rows")
        return {"error": "insufficient_data", "temple_id": temple_id}

    # Build features
    logger.info("  Building feature matrix...")
    X_train, y_train = pipeline.fit_transform(
        train_df,
        parking_df=parking_df[parking_df["date"] < pd.Timestamp(f"{test_year}-01-01")] if parking_df is not None else None,
        tnstc_df=tnstc_df[tnstc_df["date"] < pd.Timestamp(f"{test_year}-01-01")] if tnstc_df is not None else None,
        trends_df=trends_df[trends_df["date"] < pd.Timestamp(f"{test_year}-01-01")] if trends_df is not None else None,
    )

    X_test, y_test = pipeline.transform(
        test_df,
        parking_df=parking_df,
        tnstc_df=tnstc_df,
        trends_df=trends_df,
    )

    logger.info(f"  Feature matrix: {X_train.shape[1]} features, {len(X_train)} train rows")

    # COVID sample weights
    train_dates = train_df["date"].values
    covid_weights = np.array([
        covid_handler.get_weight(pd.Timestamp(d).date()) for d in train_dates
    ])

    # Cross-validation
    if run_cv and len(train_df) > 300:
        logger.info("  Running time-series cross-validation...")
        cv_results = cross_validate_lgbm(
            temple_id=temple_id,
            X=X_train,
            y=y_train,
            df_dates=pd.Series(train_df["date"].values),
            festival_tier=X_train.get("festival_tier"),
            sample_weights=covid_weights,
        )
        logger.info(f"  CV MAPE ordinary: {cv_results.get('mean_mape_ordinary', float('nan')):.1%}")
        logger.info(f"  CV MAPE major festival: {cv_results.get('mean_mape_major_festival', float('nan')):.1%}")
    else:
        cv_results = {"skipped": True}

    # Train-val split for conformal calibration (last 20% of training)
    val_cutoff = int(len(X_train) * 0.80)
    X_tr, X_val = X_train.iloc[:val_cutoff], X_train.iloc[val_cutoff:]
    y_tr, y_val = y_train.iloc[:val_cutoff], y_train.iloc[val_cutoff:]
    covid_w_tr = covid_weights[:val_cutoff]

    # Train ensemble
    logger.info("  Training ensemble models...")
    conformal = SplitConformalPredictor(coverage_target=0.80)
    ensemble = TempleEnsemble(
        temple_id=temple_id,
        conformal_calibrator=conformal,
    )
    ensemble.fit(X_tr, y_tr, X_val, y_val, sample_weight=covid_w_tr)

    # SHAP validation
    logger.info("  Computing SHAP importances...")
    shap_result = ensemble.point_model.validate_shap_panchangam_prominence(X_train)
    logger.info(f"  SHAP panchangam check: {shap_result.get('status', 'N/A')}")
    if shap_result.get("status") == "FAIL":
        logger.warning(f"  Panchangam features not prominent enough in SHAP: "
                       f"{shap_result.get('panchangam_features_in_top_n')}")

    # Evaluate on test set
    logger.info("  Evaluating on test set...")
    predictions = ensemble.predict(X_test, return_components=True)

    tier_test = X_test["festival_tier"].fillna(0).astype(int) if "festival_tier" in X_test.columns else None

    report = EvaluationReport(temple_id, model_version)
    report.add_accuracy_section(
        y_test.values,
        predictions["expected_footfall"].values,
        tier_test.values if tier_test is not None else None,
    )
    report.add_interval_section(
        y_test.values,
        predictions["minimum_staffing_estimate"].values,
        predictions["maximum_procurement_estimate"].values,
        tier_test.values if tier_test is not None else None,
    )

    # Baseline comparison
    baseline = SameFestivalLastYearBaseline()
    baseline.fit(train_df.assign(estimated_true_footfall=y_train.values))
    baseline_preds = baseline.predict(pd.DatetimeIndex(test_df["date"]), temple_id)
    baseline_upper = baseline_preds["baseline_p90"].values

    report.add_baseline_comparison(
        y_test.values,
        predictions["maximum_procurement_estimate"].values,
        baseline_upper,
        tier_test.values if tier_test is not None else None,
    )
    report.add_procurement_simulation(
        y_test.values,
        predictions["maximum_procurement_estimate"].values,
        baseline_upper,
    )

    if not shap_result.get("top_features") is None:
        shap_df = ensemble.point_model.compute_shap(X_test)
        if not shap_df.empty:
            report.add_shap_summary(shap_df)

    report.add_raw_section("cv_results", cv_results)
    report.add_raw_section("shap_validation", shap_result)

    report.print_summary()

    # Save
    if save_models:
        model_path = MODEL_DIR / temple_id
        model_path.mkdir(parents=True, exist_ok=True)
        ensemble.save(str(model_path))
        report.save(str(REPORT_DIR))
        logger.info(f"  Models saved to {model_path}")
        logger.info(f"  Report saved to {REPORT_DIR}")

    return report.to_dict()


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train temple footfall prediction models")
    parser.add_argument("--temples", nargs="+", default=["TVA001", "TVM001", "PAL001"],
                        help="Temple IDs to train")
    parser.add_argument("--all-temples", action="store_true",
                        help="Train all temples in config")
    parser.add_argument("--test-year", type=int, default=2024,
                        help="Hold-out test year")
    parser.add_argument("--no-cv", action="store_true",
                        help="Skip cross-validation")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save models")
    parser.add_argument("--model-version", default="v1")
    args = parser.parse_args()

    if args.all_temples:
        with open(project_root / "config" / "temples.yaml") as f:
            temples_config = yaml.safe_load(f)
        temple_ids = list(temples_config["temples"].keys())
    else:
        temple_ids = args.temples

    logger.info(f"Training {len(temple_ids)} temples: {temple_ids}")
    logger.info(f"Test year: {args.test_year}")

    all_results = {}
    for temple_id in temple_ids:
        try:
            result = train_temple(
                temple_id=temple_id,
                test_year=args.test_year,
                model_version=args.model_version,
                run_cv=not args.no_cv,
                save_models=not args.no_save,
            )
            all_results[temple_id] = result
        except Exception as e:
            logger.error(f"Failed to train {temple_id}: {e}", exc_info=True)
            all_results[temple_id] = {"error": str(e)}

    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    for temple_id, result in all_results.items():
        if "error" in result:
            print(f"  {temple_id}: ERROR — {result['error']}")
        else:
            acc = result.get("sections", {}).get("accuracy", {})
            targets = acc.get("target_evaluation", {})
            passed = all(v.get("passed", False) for v in targets.values())
            print(f"  {temple_id}: {'✓ PASS' if passed else '✗ PARTIAL'}")


if __name__ == "__main__":
    main()
