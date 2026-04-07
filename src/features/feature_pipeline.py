"""
Unified Feature Pipeline
=========================
Sklearn-compatible Pipeline that takes (temple_id, date_range) as input
and outputs a ready-to-train feature matrix.

Steps:
  1. Call panchangam engine → calendar + festival features
  2. Merge enrichment output (proxy signals, multiplier)
  3. Apply temporal features (lags, rolling stats, same-festival-last-year)
  4. Apply cross-temple features
  5. Apply COVID handling + structural break features
  6. Output: final feature matrix X and target y

All steps enforce the 21-day-ahead inference constraint.
"""

import datetime
import warnings
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.panchangam.feature_builder import PanchangamFeatureBuilder
from src.enrichment.proxy_fusion import ProxyFusionPipeline
from src.enrichment.covid_handler import CovidHandler, covid_handler
from src.enrichment.structural_break import StructuralBreakDetector
from src.features.temporal_features import TemporalFeatureBuilder
from src.features.proxy_features import ProxyFeatureBuilder
from src.features.cross_temple_features import CrossTempleFeatureBuilder, build_distance_matrix


# ---------------------------------------------------------------------------
# Feature Column Sets
# ---------------------------------------------------------------------------

PANCHANGAM_FEATURES = [
    "festival_tier", "festival_count", "festival_day_index", "festival_day_fraction",
    "is_festival_peak_day", "coincidence_score", "auspiciousness_score",
    "moon_phase_angle", "tithi", "nakshatra", "yoga", "tamil_month",
    "is_amavasya", "is_pournami", "is_pradosham", "is_ekadasi", "is_ashtami",
    "lunar_day_fraction", "days_to_nearest_festival", "days_to_next_festival",
    "days_since_last_festival",
]

TEMPORAL_FEATURES = [
    "day_of_week", "is_weekend", "is_monday", "is_friday", "is_sunday",
    "day_of_month", "day_of_year", "week_of_year", "month", "quarter",
    "days_until_year_end", "is_school_holiday", "is_government_holiday",
    "lag_21", "lag_28", "lag_35", "lag_42", "lag_365",
    "rolling_mean_7", "rolling_mean_28", "rolling_mean_90",
    "rolling_std_28", "rolling_cv_28",
    "same_festival_last_year", "sflay_ratio", "rolling_yoy_growth",
]

PROXY_FEATURES = [
    "parking_to_ticket_ratio", "parking_zscore",
    "tnstc_bus_index", "trends_rolling_28d", "trends_normalized",
    "annadhanam_ratio", "annadhanam_ratio_norm", "proxy_composite_score",
    "estimated_multiplier", "log_ticket_count",
]

CROSS_TEMPLE_FEATURES = [
    "circuit_demand_score", "has_major_neighbor_festival",
    "nearest_neighbor_festival_days", "nearest_neighbor_festival_tier",
]

ENRICHMENT_FEATURES = [
    "covid_weight", "months_since_full_reopen",
    "regime_id", "months_since_regime_break",
]

ALL_FEATURES = (
    PANCHANGAM_FEATURES + TEMPORAL_FEATURES + PROXY_FEATURES +
    CROSS_TEMPLE_FEATURES + ENRICHMENT_FEATURES
)

TARGET_COL = "estimated_true_footfall"


# ---------------------------------------------------------------------------
# Feature Pipeline
# ---------------------------------------------------------------------------

class TemplePilgrimFeaturePipeline:
    """
    End-to-end feature construction pipeline for a single temple.
    Manages all data sources and produces a clean feature matrix.
    """

    def __init__(
        self,
        temple_id: str,
        temples_config_path: str = "config/temples.yaml",
        panchangam_builder: Optional[PanchangamFeatureBuilder] = None,
        proxy_builder: Optional[ProxyFeatureBuilder] = None,
        temporal_builder: Optional[TemporalFeatureBuilder] = None,
        cross_temple_builder: Optional[CrossTempleFeatureBuilder] = None,
        covid_handler: Optional[CovidHandler] = None,
        break_detector: Optional[StructuralBreakDetector] = None,
    ):
        self.temple_id = temple_id
        self.temples_config_path = temples_config_path

        self.pan_builder = panchangam_builder or PanchangamFeatureBuilder()
        self.proxy_builder = proxy_builder or ProxyFeatureBuilder()
        self.temporal_builder = temporal_builder or TemporalFeatureBuilder()
        self.cross_builder = cross_temple_builder or CrossTempleFeatureBuilder()
        self.covid_handler = covid_handler or CovidHandler()
        self.break_detector = break_detector or StructuralBreakDetector()

        self._temples_config = self._load_temples_config()
        self._is_fitted = False

    def _load_temples_config(self) -> Dict:
        try:
            with open(self.temples_config_path, "r") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            return {"temples": {}}

    def fit(
        self,
        ticket_df: pd.DataFrame,
        parking_df: Optional[pd.DataFrame] = None,
        tnstc_df: Optional[pd.DataFrame] = None,
        trends_df: Optional[pd.DataFrame] = None,
        all_temples_footfall: Optional[pd.DataFrame] = None,
        date_col: str = "date",
        ticket_col: str = "ticket_count",
    ) -> "TemplePilgrimFeaturePipeline":
        """
        Fit all feature builders on historical training data.

        Parameters
        ----------
        ticket_df : temple's ticket counter data
        parking_df, tnstc_df, trends_df : proxy signal data
        all_temples_footfall : for cross-temple correlations (all temples)
        """
        # 1. Build full enriched dataset
        full_df = self._build_full_dataset(
            ticket_df, parking_df, tnstc_df, trends_df, date_col, ticket_col
        )

        # 2. Fit proxy builder (anchor day identification + multiplier)
        self.proxy_builder.fit(full_df)

        # 3. Fit cross-temple builder if multi-temple data available
        if all_temples_footfall is not None:
            dist_matrix = build_distance_matrix(self._temples_config)
            self.cross_builder.fit(all_temples_footfall, dist_matrix)

        # 4. Detect structural breaks
        if "estimated_true_footfall" in full_df.columns:
            self.break_detector.detect_break_at_event(
                self.temple_id,
                full_df.set_index(date_col)["estimated_true_footfall"],
                event_date=pd.Timestamp("2022-03-01"),  # post-COVID reopen
            )

        self._is_fitted = True
        self._full_historical = full_df
        return self

    def transform(
        self,
        ticket_df: pd.DataFrame,
        parking_df: Optional[pd.DataFrame] = None,
        tnstc_df: Optional[pd.DataFrame] = None,
        trends_df: Optional[pd.DataFrame] = None,
        all_temples_festival_calendar: Optional[pd.DataFrame] = None,
        date_col: str = "date",
        ticket_col: str = "ticket_count",
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Build feature matrix and target from input data.

        Returns (X, y) where X is the feature DataFrame and y is the target.
        """
        full_df = self._build_full_dataset(
            ticket_df, parking_df, tnstc_df, trends_df, date_col, ticket_col
        )

        # Add cross-temple features
        if all_temples_festival_calendar is not None:
            full_df = self.cross_builder.transform(
                full_df, self.temple_id, all_temples_festival_calendar, date_col
            )
        else:
            for col in CROSS_TEMPLE_FEATURES:
                full_df[col] = 0.0

        # Add structural break regime features
        full_df = self.break_detector.add_regime_features(full_df, self.temple_id, date_col)

        # Select features
        feature_cols = [c for c in ALL_FEATURES if c in full_df.columns]
        X = full_df[feature_cols].copy()
        y = full_df[TARGET_COL].copy() if TARGET_COL in full_df.columns else pd.Series(dtype=float)

        return X, y

    def fit_transform(self, *args, **kwargs) -> Tuple[pd.DataFrame, pd.Series]:
        """Fit then transform."""
        self.fit(*args, **kwargs)
        return self.transform(*args, **kwargs)

    def _build_full_dataset(
        self,
        ticket_df: pd.DataFrame,
        parking_df: Optional[pd.DataFrame],
        tnstc_df: Optional[pd.DataFrame],
        trends_df: Optional[pd.DataFrame],
        date_col: str,
        ticket_col: str,
    ) -> pd.DataFrame:
        """Internal: build complete enriched + featured dataset."""
        # Filter to this temple
        if "temple_id" in ticket_df.columns:
            temple_ticket = ticket_df[ticket_df["temple_id"] == self.temple_id].copy()
        else:
            temple_ticket = ticket_df.copy()
            temple_ticket["temple_id"] = self.temple_id

        # Proxy fusion
        fusion = ProxyFusionPipeline()
        fused = fusion.fit_transform(
            temple_ticket, parking_df, tnstc_df, trends_df,
            date_col=date_col, temple_col="temple_id", ticket_col=ticket_col
        )

        # Panchangam features
        dates = pd.to_datetime(fused[date_col])
        start_date = dates.min().date()
        end_date = dates.max().date()

        pan_df = self.pan_builder.build_features_dataframe(
            start_date, end_date, self.temple_id
        )
        pan_df = pan_df.reset_index()
        if "date" in pan_df.columns:
            pan_df["date"] = pd.to_datetime(pan_df["date"])

        fused["date"] = pd.to_datetime(fused[date_col])
        merged = fused.merge(pan_df, on="date", how="left", suffixes=("", "_pan"))

        # Proxy features (multiplier estimation + derived)
        merged = self.proxy_builder.transform(merged)

        # COVID features
        merged = self.covid_handler.add_covid_features(merged, "date")

        # Temporal features (lags, rolling, SFLAY)
        merged = self.temporal_builder.fit_transform(
            merged, target_col=TARGET_COL, date_col="date", temple_col="temple_id"
        )

        return merged.sort_values("date").reset_index(drop=True)

    def get_sample_weights(self, df: pd.DataFrame) -> np.ndarray:
        """Return sample weights combining COVID and regime weights."""
        covid_w = self.covid_handler.get_training_weights(df)
        regime_w = np.array([
            self.break_detector.get_regime_weight(
                self.temple_id, pd.Timestamp(d)
            )
            for d in df.get("date", pd.Series(range(len(df))))
        ])
        return covid_w * regime_w

    def build_inference_features(
        self,
        target_dates: pd.DatetimeIndex,
        all_temples_festival_calendar: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Build feature rows for 21-day-ahead inference.
        Uses only signals available at prediction time.
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before inference.")

        # Build panchangam features for future dates
        start_date = target_dates.min().date()
        end_date = target_dates.max().date()
        pan_df = self.pan_builder.build_features_dataframe(
            start_date, end_date, self.temple_id
        ).reset_index()

        # Use historical enriched data for proxy lookups
        fusion = ProxyFusionPipeline()
        inference_df = fusion.transform_for_inference(
            target_dates, self.temple_id, self._full_historical, pan_df
        )

        # COVID features (future dates will be post-reopen)
        inference_df = self.covid_handler.add_covid_features(inference_df, "date")

        # Cross-temple features
        if all_temples_festival_calendar is not None:
            inference_df = self.cross_builder.transform(
                inference_df, self.temple_id, all_temples_festival_calendar, "date"
            )
        else:
            for col in CROSS_TEMPLE_FEATURES:
                inference_df[col] = 0.0

        # Regime features
        inference_df = self.break_detector.add_regime_features(
            inference_df, self.temple_id, "date"
        )

        feature_cols = [c for c in ALL_FEATURES if c in inference_df.columns]
        X = inference_df[feature_cols].fillna(0)
        return X


# ---------------------------------------------------------------------------
# Sklearn-Compatible Transformer Wrapper
# ---------------------------------------------------------------------------

class FeatureMatrixCleaner(BaseEstimator, TransformerMixin):
    """
    Final sklearn step: impute missing values, ensure no infinities.
    """

    def __init__(self, strategy: str = "median"):
        self.strategy = strategy
        self.imputer = SimpleImputer(strategy=strategy)
        self.feature_names_ = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
            X_arr = X.values
        else:
            X_arr = X
        X_arr = np.where(np.isinf(X_arr), np.nan, X_arr)
        self.imputer.fit(X_arr)
        return self

    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            X_arr = X.values
        else:
            X_arr = X
            cols = None
        X_arr = np.where(np.isinf(X_arr), np.nan, X_arr)
        X_clean = self.imputer.transform(X_arr)
        if cols:
            return pd.DataFrame(X_clean, columns=cols)
        return X_clean


def build_sklearn_pipeline(scale: bool = False) -> Pipeline:
    """Build a minimal sklearn Pipeline for feature cleaning."""
    steps = [("cleaner", FeatureMatrixCleaner())]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)
