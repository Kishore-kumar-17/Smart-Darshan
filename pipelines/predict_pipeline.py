"""
21-Day-Ahead Prediction Pipeline
==================================
Generates footfall predictions for the next 21 days for specified temples.

Output per temple per day:
  - date
  - temple_id
  - expected_footfall          (p50 best estimate)
  - minimum_staffing_estimate  (p10 lower bound)
  - maximum_procurement_estimate (p90 upper bound)
  - prediction_tier            (ordinary / major_festival / extraordinary)
  - festival_name              (if festival day)
  - interval_width_pct         (operational confidence indicator)

Usage:
    python pipelines/predict_pipeline.py --temples TVA001 TVM001
    python pipelines/predict_pipeline.py --temples TVA001 --from-date 2025-11-15
    python pipelines/predict_pipeline.py --all-temples --output-format json
"""

import sys
import argparse
import datetime
import json
import logging
import warnings
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore", category=UserWarning)

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.ensemble import TempleEnsemble
from src.features.feature_pipeline import TemplePilgrimFeaturePipeline
from src.panchangam.calendar_engine import compute_panchangam_range
from src.panchangam.festival_registry import registry
from src.panchangam.coincidence_detector import detector
from src.enrichment.covid_handler import covid_handler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = project_root / "models"
DATA_DIR = project_root / "data" / "raw"
OUTPUT_DIR = project_root / "predictions"


# ---------------------------------------------------------------------------
# Panchangam Context for Output
# ---------------------------------------------------------------------------

def get_festival_context(date: datetime.date, temple_id: str) -> Dict:
    """Return human-readable festival context for a date."""
    from src.panchangam.calendar_engine import compute_panchangam
    try:
        pan_row = compute_panchangam(date)
        pan_row["date"] = date
        active = registry.detect_festivals_on_date(pan_row, temple_id)
        tier = max((f["tier"] for f in active), default=0)
        festival_names = [f["festival_name"] for f in active]
        coinc = detector.compute_score(date, pan_row, active)

        return {
            "festival_names": festival_names,
            "festival_tier": tier,
            "coincidence_score": coinc["coincidence_score"],
            "tithi": pan_row.get("tithi"),
            "nakshatra_name": pan_row.get("nakshatra_name"),
            "tamil_month_name": pan_row.get("tamil_month_name"),
            "is_amavasya": pan_row.get("is_amavasya"),
            "is_pournami": pan_row.get("is_pournami"),
        }
    except Exception:
        return {"festival_names": [], "festival_tier": 0, "coincidence_score": 0}


# ---------------------------------------------------------------------------
# Prediction for a Single Temple
# ---------------------------------------------------------------------------

def predict_temple(
    temple_id: str,
    target_dates: pd.DatetimeIndex,
    model_dir: Path,
    include_panchangam_context: bool = True,
) -> pd.DataFrame:
    """
    Generate 21-day-ahead predictions for a single temple.

    Returns DataFrame with prediction results.
    """
    logger.info(f"Predicting {temple_id}: {len(target_dates)} days")

    # Load ensemble model
    temple_model_dir = model_dir / temple_id
    if not temple_model_dir.exists():
        logger.warning(f"No trained model found for {temple_id} at {temple_model_dir}")
        return _fallback_predictions(temple_id, target_dates)

    try:
        ensemble = TempleEnsemble.load(temple_id, str(temple_model_dir))
    except Exception as e:
        logger.error(f"Failed to load model for {temple_id}: {e}")
        return _fallback_predictions(temple_id, target_dates)

    # Load feature pipeline (fitted on historical data)
    # In production: this would load a serialized fitted pipeline
    # For now, build inference features from panchangam + historical lookups
    pipeline = TemplePilgrimFeaturePipeline(
        temple_id=temple_id,
        temples_config_path=str(project_root / "config" / "temples.yaml"),
    )

    # Load historical data for proxy lookups
    ticket_path = DATA_DIR / "ticket_counters" / f"{temple_id}_tickets.csv"
    if ticket_path.exists():
        ticket_df = pd.read_csv(ticket_path, parse_dates=["date"])
        pipeline.fit(ticket_df)

    # Build inference feature rows
    try:
        X_inference = pipeline.build_inference_features(target_dates)
    except Exception as e:
        logger.warning(f"Feature build failed for {temple_id}: {e}. Using zero features.")
        X_inference = pd.DataFrame(0.0, index=range(len(target_dates)),
                                   columns=ensemble.point_model.feature_names_ or ["festival_tier"])
        X_inference["festival_tier"] = 0

    # Generate predictions
    try:
        predictions = ensemble.predict(X_inference, return_components=True)
    except Exception as e:
        logger.error(f"Prediction failed for {temple_id}: {e}")
        return _fallback_predictions(temple_id, target_dates)

    predictions["date"] = target_dates
    predictions["temple_id"] = temple_id

    # Add panchangam context
    if include_panchangam_context:
        contexts = []
        for date_ts in target_dates:
            ctx = get_festival_context(date_ts.date(), temple_id)
            contexts.append(ctx)
        ctx_df = pd.DataFrame(contexts, index=predictions.index)
        for col in ["festival_names", "coincidence_score", "tithi",
                    "nakshatra_name", "tamil_month_name", "is_amavasya", "is_pournami"]:
            if col in ctx_df.columns:
                predictions[col] = ctx_df[col]

    # Operational flags
    predictions["requires_crowd_management"] = (
        predictions["expected_footfall"] > 100_000
    ).astype(bool)
    predictions["prasadam_alert"] = (
        predictions["maximum_procurement_estimate"] > predictions["expected_footfall"] * 1.5
    ).astype(bool)

    return predictions.reset_index(drop=True)


def _fallback_predictions(temple_id: str, target_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return minimal predictions when model is unavailable."""
    rows = []
    for date_ts in target_dates:
        ctx = get_festival_context(date_ts.date(), temple_id)
        tier = ctx.get("festival_tier", 0)
        base = 20_000  # generic baseline
        multiplier = {0: 1.0, 1: 1.5, 2: 3.0, 3: 6.0, 4: 20.0}.get(tier, 1.0)
        p50 = base * multiplier
        rows.append({
            "date": date_ts,
            "temple_id": temple_id,
            "expected_footfall": round(p50),
            "minimum_staffing_estimate": round(p50 * 0.7),
            "maximum_procurement_estimate": round(p50 * 1.5),
            "prediction_tier": "ordinary" if tier <= 1 else "major_festival",
            "festival_tier": tier,
            "model_used": "fallback_heuristic",
            "interval_width_pct": 80.0,
            "festival_names": ctx.get("festival_names", []),
            "requires_crowd_management": p50 > 100_000,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Multi-Temple Batch Prediction
# ---------------------------------------------------------------------------

def predict_all_temples(
    temple_ids: List[str],
    start_date: datetime.date,
    n_days: int = 21,
    include_context: bool = True,
) -> pd.DataFrame:
    """Predict for multiple temples over next n_days from start_date."""
    target_dates = pd.date_range(start_date, periods=n_days, freq="D")
    all_predictions = []

    for temple_id in temple_ids:
        try:
            preds = predict_temple(
                temple_id, target_dates, MODEL_DIR, include_context
            )
            all_predictions.append(preds)
        except Exception as e:
            logger.error(f"Failed for {temple_id}: {e}")

    if not all_predictions:
        return pd.DataFrame()

    return pd.concat(all_predictions, ignore_index=True)


# ---------------------------------------------------------------------------
# Output Formatting
# ---------------------------------------------------------------------------

def format_output_table(predictions: pd.DataFrame) -> str:
    """Format predictions as a human-readable table."""
    lines = []
    lines.append(f"\n{'='*80}")
    lines.append("21-DAY FOOTFALL PREDICTIONS — Tamil Nadu Temple System")
    lines.append(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"{'='*80}\n")

    for temple_id, group in predictions.groupby("temple_id"):
        lines.append(f"\n{'─'*60}")
        lines.append(f"Temple: {temple_id}")
        lines.append(f"{'─'*60}")
        lines.append(f"{'Date':<12} {'Tier':<6} {'P10':>10} {'Expected':>10} "
                     f"{'P90':>10} {'Festivals'}")
        lines.append(f"{'-'*12} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*20}")

        for _, row in group.sort_values("date").iterrows():
            date_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            tier = int(row.get("festival_tier", 0))
            tier_label = ["ORD", "AUSP", "IMP", "MAJOR", "EXTR"][min(tier, 4)]
            p10 = f"{int(row['minimum_staffing_estimate']):,}"
            p50 = f"{int(row['expected_footfall']):,}"
            p90 = f"{int(row['maximum_procurement_estimate']):,}"
            festivals = ", ".join(row.get("festival_names", [])[:2]) if isinstance(row.get("festival_names"), list) else ""
            alert = " ⚠" if row.get("requires_crowd_management") else ""
            lines.append(f"{date_str:<12} {tier_label:<6} {p10:>10} {p50:>10} {p90:>10} {festivals}{alert}")

    return "\n".join(lines)


def save_predictions(predictions: pd.DataFrame, output_format: str, output_path: Path) -> None:
    """Save predictions in specified format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "csv":
        # Serialize list columns
        pred_csv = predictions.copy()
        if "festival_names" in pred_csv.columns:
            pred_csv["festival_names"] = pred_csv["festival_names"].apply(
                lambda x: "|".join(x) if isinstance(x, list) else str(x)
            )
        pred_csv.to_csv(output_path, index=False)
    elif output_format == "json":
        records = predictions.to_dict(orient="records")
        for rec in records:
            if "date" in rec:
                rec["date"] = str(rec["date"])[:10]
        with open(output_path, "w") as f:
            json.dump(records, f, indent=2, default=str)
    elif output_format == "parquet":
        predictions.to_parquet(output_path, index=False)

    logger.info(f"Predictions saved to {output_path}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate 21-day temple footfall predictions")
    parser.add_argument("--temples", nargs="+", default=["TVA001", "TVM001", "PAL001"])
    parser.add_argument("--all-temples", action="store_true")
    parser.add_argument("--from-date", type=str, default=None,
                        help="Start date YYYY-MM-DD (default: today)")
    parser.add_argument("--days", type=int, default=21,
                        help="Number of days to predict")
    parser.add_argument("--output-format", choices=["csv", "json", "parquet", "print"],
                        default="print")
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--no-context", action="store_true",
                        help="Skip panchangam context computation")
    args = parser.parse_args()

    # Temple selection
    if args.all_temples:
        with open(project_root / "config" / "temples.yaml") as f:
            temples_cfg = yaml.safe_load(f)
        temple_ids = list(temples_cfg["temples"].keys())
    else:
        temple_ids = args.temples

    # Date range
    if args.from_date:
        start_date = datetime.date.fromisoformat(args.from_date)
    else:
        start_date = datetime.date.today() + datetime.timedelta(days=1)

    logger.info(f"Predicting {len(temple_ids)} temples × {args.days} days from {start_date}")

    # Generate predictions
    predictions = predict_all_temples(
        temple_ids=temple_ids,
        start_date=start_date,
        n_days=args.days,
        include_context=not args.no_context,
    )

    if predictions.empty:
        logger.error("No predictions generated")
        sys.exit(1)

    # Output
    if args.output_format == "print":
        print(format_output_table(predictions))
    else:
        if args.output_path:
            out_path = Path(args.output_path)
        else:
            suffix = {"csv": ".csv", "json": ".json", "parquet": ".parquet"}[args.output_format]
            out_path = OUTPUT_DIR / f"predictions_{start_date.isoformat()}{suffix}"
        save_predictions(predictions, args.output_format, out_path)

    # Print summary stats
    if not predictions.empty:
        print(f"\nTotal predictions: {len(predictions)}")
        print(f"Date range: {predictions['date'].min()} to {predictions['date'].max()}")
        tier_dist = predictions.groupby("prediction_tier")["date"].count()
        print(f"Day type distribution:\n{tier_dist.to_string()}")
        crowd_mgmt_days = predictions["requires_crowd_management"].sum()
        print(f"Days requiring crowd management: {crowd_mgmt_days}")


if __name__ == "__main__":
    main()
