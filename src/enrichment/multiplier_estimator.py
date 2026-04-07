"""
Multiplier Estimator
====================
Estimates the under-counting expansion multiplier M(d) such that:
    true_footfall(d) = ticket_count(d) × M(d)

M(d) is unobserved on most days but can be estimated using:
  1. Anchor days: police/emergency logs providing ground-truth crowd estimates
  2. Proxy signal ratios: parking / ticket, annadhanam / ticket, TNSTC bus index

Model: Gradient-boosted regression on log(M) using anchor days.
Applied to all historical days → estimated_true_footfall.

Validation targets:
  - Ordinary days:      M ≈ 1.3–1.5
  - Major festival:     M ≈ 3–4
  - Extraordinary:      M ≈ 5–7
"""

import warnings
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple
from sklearn.base import BaseEstimator, TransformerMixin

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    lgb = None
    LGBM_AVAILABLE = False


# ---------------------------------------------------------------------------
# Expected Multiplier Ranges by Tier (for validation)
# ---------------------------------------------------------------------------

EXPECTED_MULTIPLIER_RANGES: Dict[int, Tuple[float, float]] = {
    0: (1.1, 1.6),  # ordinary
    1: (1.5, 2.2),  # regular auspicious
    2: (2.0, 3.5),  # important festival
    3: (3.0, 5.0),  # major festival
    4: (5.0, 8.0),  # extraordinary
}

# Features used to predict log(M)
MULTIPLIER_FEATURES = [
    "festival_tier",
    "coincidence_score",
    "is_weekend",
    "tnstc_bus_index",
    "annadhanam_ratio",
    "parking_to_ticket_ratio",
    "days_to_nearest_festival",
    "auspiciousness_score",
    "moon_phase_angle",
    "is_pournami",
    "is_amavasya",
]


# ---------------------------------------------------------------------------
# Multiplier Estimator
# ---------------------------------------------------------------------------

class MultiplierEstimator:
    """
    Two-stage estimator:
      Stage 1 — Fit on anchor days (police/ground-truth data)
      Stage 2 — Apply to all historical days
    """

    def __init__(
        self,
        lgbm_params: Optional[Dict] = None,
        log_target: bool = True,
    ):
        self.log_target = log_target
        self.lgbm_params = lgbm_params or {
            "objective": "regression",
            "metric": "rmse",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "min_child_samples": 5,
            "n_estimators": 200,
            "verbose": -1,
        }
        if not LGBM_AVAILABLE:
            raise ImportError("lightgbm is required for MultiplierEstimator. Install with: pip install lightgbm")
        self.model = lgb.LGBMRegressor(**self.lgbm_params)
        self.feature_names = MULTIPLIER_FEATURES
        self.is_fitted = False

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and fill missing feature columns."""
        available = [f for f in self.feature_names if f in df.columns]
        X = df[available].copy()
        # Fill missing features with sensible defaults
        for feat in self.feature_names:
            if feat not in X.columns:
                X[feat] = 0.0
        return X[self.feature_names]

    def fit(
        self,
        anchor_df: pd.DataFrame,
        police_footfall_col: str = "police_footfall_estimate",
        ticket_col: str = "ticket_count",
    ) -> "MultiplierEstimator":
        """
        Fit on anchor days where ground-truth footfall is known.

        Parameters
        ----------
        anchor_df : DataFrame with feature columns + ground-truth columns
        police_footfall_col : column name for ground-truth crowd estimate
        ticket_col : column name for ticket transaction count
        """
        # Remove rows with missing ground truth or zero ticket counts
        df = anchor_df.dropna(subset=[police_footfall_col, ticket_col])
        df = df[df[ticket_col] > 0]

        # Compute observed multiplier
        M_observed = df[police_footfall_col] / df[ticket_col]
        M_observed = M_observed.clip(lower=1.0)  # M must be >= 1

        y = np.log(M_observed) if self.log_target else M_observed.values
        X = self._prepare_X(df)

        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_multiplier(self, df: pd.DataFrame) -> np.ndarray:
        """Predict M(d) for each row in df."""
        if not self.is_fitted:
            raise RuntimeError("MultiplierEstimator must be fitted before predicting.")
        X = self._prepare_X(df)
        log_M_pred = self.model.predict(X)
        M_pred = np.exp(log_M_pred) if self.log_target else log_M_pred
        # Clip to physical range: M >= 1.0, M <= 60 (extraordinary events)
        return np.clip(M_pred, 1.0, 60.0)

    def estimate_true_footfall(
        self,
        df: pd.DataFrame,
        ticket_col: str = "ticket_count",
    ) -> pd.Series:
        """Return estimated true footfall series: ticket_count × M(d)."""
        M = self.predict_multiplier(df)
        return df[ticket_col] * M

    def validate_multiplier_ranges(
        self,
        df: pd.DataFrame,
        ticket_col: str = "ticket_count",
    ) -> Dict[str, Dict]:
        """
        Validate that predicted M values fall within expected ranges by tier.

        Returns dict of validation results per tier.
        """
        M = self.predict_multiplier(df)
        results = {}
        for tier, (lo, hi) in EXPECTED_MULTIPLIER_RANGES.items():
            mask = df.get("festival_tier", pd.Series(0, index=df.index)) == tier
            if mask.sum() == 0:
                results[f"tier_{tier}"] = {"n": 0, "status": "no_data"}
                continue
            tier_M = M[mask.values]
            median_M = float(np.median(tier_M))
            pct_in_range = float(np.mean((tier_M >= lo) & (tier_M <= hi)))
            results[f"tier_{tier}"] = {
                "n": int(mask.sum()),
                "median_M": round(median_M, 3),
                "expected_range": (lo, hi),
                "pct_in_range": round(pct_in_range, 3),
                "status": "OK" if pct_in_range >= 0.6 else "WARNING",
            }
        return results


# ---------------------------------------------------------------------------
# Heuristic Fallback Multiplier
# ---------------------------------------------------------------------------

def heuristic_multiplier(
    festival_tier: int,
    is_weekend: bool,
    coincidence_score: int = 0,
) -> float:
    """
    Simple rule-based multiplier for use when no anchor data is available.
    Based on field observations at HR&CE temples.
    """
    base = {0: 1.35, 1: 1.75, 2: 3.0, 3: 4.5, 4: 6.0}[festival_tier]
    weekend_factor = 1.15 if is_weekend else 1.0
    coincidence_factor = 1.0 + (coincidence_score * 0.08)
    return base * weekend_factor * coincidence_factor


def apply_heuristic_multipliers(df: pd.DataFrame, ticket_col: str = "ticket_count") -> pd.Series:
    """Apply heuristic multipliers row-wise."""
    def row_mult(row):
        return heuristic_multiplier(
            festival_tier=int(row.get("festival_tier", 0)),
            is_weekend=bool(row.get("is_weekend", False)),
            coincidence_score=int(row.get("coincidence_score", 0)),
        )

    M = df.apply(row_mult, axis=1)
    return df[ticket_col] * M


# ---------------------------------------------------------------------------
# Anchor Day Identifier
# ---------------------------------------------------------------------------

class AnchorDaySelector:
    """
    Identifies anchor days from emergency/police logs.
    Anchor days are dates with reliable external crowd estimates.
    """

    def select(
        self,
        raw_df: pd.DataFrame,
        police_col: str = "police_footfall_estimate",
        min_estimate: float = 10000,
    ) -> pd.DataFrame:
        """Return rows where police_footfall_estimate is available and plausible."""
        if police_col not in raw_df.columns:
            return pd.DataFrame()
        anchor = raw_df[
            raw_df[police_col].notna() &
            (raw_df[police_col] >= min_estimate)
        ].copy()
        return anchor

    def create_synthetic_anchors(
        self,
        feature_df: pd.DataFrame,
        festival_tier_col: str = "festival_tier",
        ticket_col: str = "ticket_count",
        noise_std: float = 0.15,
        rng_seed: int = 42,
    ) -> pd.DataFrame:
        """
        For testing/synthetic data: create synthetic anchor days by applying
        the heuristic multiplier + noise to simulate police estimates.
        """
        rng = np.random.default_rng(rng_seed)
        df = feature_df.copy()
        M_true = df.apply(
            lambda r: heuristic_multiplier(
                int(r.get(festival_tier_col, 0)),
                bool(r.get("is_weekend", False)),
                int(r.get("coincidence_score", 0)),
            ),
            axis=1,
        )
        noise = rng.normal(1.0, noise_std, size=len(df))
        df["police_footfall_estimate"] = (df[ticket_col] * M_true * noise).clip(lower=0)
        return df
