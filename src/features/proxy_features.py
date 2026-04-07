"""
Proxy Feature Builder
======================
Constructs ML features from fused proxy signals, enforcing the 21-day-ahead
inference constraint throughout.

Features generated:
  - parking_to_ticket_ratio         : proxy for under-counting severity
  - parking_zscore                  : deviation from expected parking
  - tnstc_bus_index                 : normalized special bus deployment
  - trends_rolling_28d              : lagged Google Trends interest (28-day lag)
  - trends_normalized               : 0–1 normalized trends
  - annadhanam_ratio                : free meal / ticket ratio (under-count proxy)
  - proxy_composite_score           : weighted composite of all proxy signals
  - estimated_multiplier            : M(d) from MultiplierEstimator
  - estimated_true_footfall         : ticket_count × M(d)
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List

from src.enrichment.multiplier_estimator import MultiplierEstimator, heuristic_multiplier


# ---------------------------------------------------------------------------
# Proxy Composite Score
# ---------------------------------------------------------------------------

PROXY_WEIGHTS = {
    "parking_zscore": 0.30,
    "tnstc_bus_index": 0.25,
    "trends_normalized": 0.20,
    "annadhanam_ratio_norm": 0.25,
}


def compute_proxy_composite(df: pd.DataFrame) -> pd.Series:
    """
    Weighted composite of available proxy signals (0–1 scale).
    Missing signals are excluded from the weighted average.
    """
    weights = PROXY_WEIGHTS.copy()
    numerator = pd.Series(0.0, index=df.index)
    denominator = pd.Series(0.0, index=df.index)

    if "parking_zscore" in df.columns:
        # Normalize zscore to 0–1 (clip at ±3 sigma)
        p_norm = (df["parking_zscore"].clip(-3, 3) + 3) / 6.0
        numerator += weights["parking_zscore"] * p_norm.fillna(0.5)
        denominator += weights["parking_zscore"]

    if "tnstc_bus_index" in df.columns:
        t_norm = (df["tnstc_bus_index"] / 10.0).clip(0, 1)
        numerator += weights["tnstc_bus_index"] * t_norm.fillna(0.0)
        denominator += weights["tnstc_bus_index"]

    if "trends_normalized" in df.columns:
        numerator += weights["trends_normalized"] * df["trends_normalized"].fillna(0.0)
        denominator += weights["trends_normalized"]

    if "annadhanam_ratio" in df.columns:
        # Normalize annadhanam ratio: typical range 0.5–5.0
        a_norm = ((df["annadhanam_ratio"] - 0.5) / 4.5).clip(0, 1)
        numerator += weights["annadhanam_ratio_norm"] * a_norm.fillna(0.5)
        denominator += weights["annadhanam_ratio_norm"]

    # Avoid division by zero
    denominator = denominator.replace(0, 1.0)
    return numerator / denominator


# ---------------------------------------------------------------------------
# Proxy Feature Builder Class
# ---------------------------------------------------------------------------

class ProxyFeatureBuilder:
    """
    Builds proxy-signal feature columns and computes estimated true footfall.
    """

    def __init__(
        self,
        multiplier_estimator: Optional[MultiplierEstimator] = None,
        ticket_col: str = "ticket_count",
    ):
        self.multiplier_estimator = multiplier_estimator
        self.ticket_col = ticket_col

    def fit(
        self,
        anchor_df: pd.DataFrame,
        police_col: str = "police_footfall_estimate",
    ) -> "ProxyFeatureBuilder":
        """Fit the multiplier estimator on anchor days."""
        if self.multiplier_estimator is None:
            self.multiplier_estimator = MultiplierEstimator()
        self.multiplier_estimator.fit(anchor_df, police_col, self.ticket_col)
        return self

    def transform(
        self,
        df: pd.DataFrame,
        use_heuristic_fallback: bool = True,
    ) -> pd.DataFrame:
        """
        Add proxy feature columns and estimate true footfall.

        Parameters
        ----------
        df : enriched DataFrame with proxy signal columns
        use_heuristic_fallback : if multiplier_estimator not fitted, use heuristics

        Returns augmented DataFrame.
        """
        df = df.copy()

        # Compute proxy composite score
        df["proxy_composite_score"] = compute_proxy_composite(df)

        # Estimate multiplier M(d)
        if self.multiplier_estimator is not None and self.multiplier_estimator.is_fitted:
            df["estimated_multiplier"] = self.multiplier_estimator.predict_multiplier(df)
        elif use_heuristic_fallback:
            df["estimated_multiplier"] = df.apply(
                lambda row: heuristic_multiplier(
                    festival_tier=int(row.get("festival_tier", 0)),
                    is_weekend=bool(row.get("is_weekend", False)),
                    coincidence_score=int(row.get("coincidence_score", 0)),
                ),
                axis=1,
            )
        else:
            df["estimated_multiplier"] = 1.35  # global default

        # Estimated true footfall
        if self.ticket_col in df.columns:
            df["estimated_true_footfall"] = (
                df[self.ticket_col] * df["estimated_multiplier"]
            ).clip(lower=0)
        else:
            df["estimated_true_footfall"] = np.nan

        # Derived ratio features
        if "parking_vehicle_count" in df.columns and self.ticket_col in df.columns:
            df["parking_to_ticket_ratio"] = (
                df["parking_vehicle_count"] / df[self.ticket_col].replace(0, np.nan)
            ).fillna(0.5).clip(0, 20)

        # Log-scale features for skewed distributions
        df["log_ticket_count"] = np.log1p(df.get(self.ticket_col, pd.Series(0, index=df.index)))
        df["log_estimated_footfall"] = np.log1p(df["estimated_true_footfall"].fillna(0))

        # Normalize annadhanam ratio
        if "annadhanam_ratio" in df.columns:
            df["annadhanam_ratio_norm"] = (
                (df["annadhanam_ratio"] - 0.5) / 4.5
            ).clip(0, 1)

        return df

    def validate_multipliers(self, df: pd.DataFrame) -> Dict:
        """Run validation on predicted multipliers."""
        if self.multiplier_estimator is not None and self.multiplier_estimator.is_fitted:
            return self.multiplier_estimator.validate_multiplier_ranges(df, self.ticket_col)
        return {}
