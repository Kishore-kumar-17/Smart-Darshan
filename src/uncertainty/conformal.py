"""
Split Conformal Prediction
===========================
Implements split conformal prediction intervals calibrated separately
for each day-type stratum: ordinary, major_festival, extraordinary.

Two-layer uncertainty:
  Layer 1: Quantile regression (p10/p90 from LightGBM) — initial bounds
  Layer 2: Conformal calibration — expand bounds to achieve 80% empirical coverage

Algorithm:
  1. Compute nonconformity scores on calibration set:
        s(i) = max(p10_pred_i - y_i, y_i - p90_pred_i)
  2. For each stratum, compute 90th percentile of scores (targeting 80% coverage)
  3. At inference time, expand predicted interval by stratum-specific quantile
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Day-Type Strata Definitions
# ---------------------------------------------------------------------------

STRATA = {
    "ordinary": {"tier_range": (0, 1), "coverage_target": 0.80},
    "major_festival": {"tier_range": (2, 3), "coverage_target": 0.80},
    "extraordinary": {"tier_range": (4, 4), "coverage_target": 0.80},
}


def assign_stratum(festival_tier: int) -> str:
    """Map festival tier to stratum name."""
    if festival_tier >= 4:
        return "extraordinary"
    elif festival_tier >= 2:
        return "major_festival"
    else:
        return "ordinary"


# ---------------------------------------------------------------------------
# Conformal Predictor
# ---------------------------------------------------------------------------

class SplitConformalPredictor:
    """
    Implements split conformal prediction with stratum-specific calibration.

    Target: 80% empirical coverage per stratum.
    Nonconformity score: s(i) = max(p10_pred - y, y - p90_pred)
    Calibration quantile: ceil((n+1)(1-alpha)) / n where alpha = 0.20 (for 80% coverage)
    """

    def __init__(self, coverage_target: float = 0.80):
        self.coverage_target = coverage_target
        self.alpha = 1.0 - coverage_target  # 0.20 for 80% coverage
        self.calibration_quantiles: Dict[str, float] = {}
        self.calibration_scores: Dict[str, np.ndarray] = {}
        self.n_calibration: Dict[str, int] = {}
        self.is_calibrated: bool = False

    def calibrate(
        self,
        y_true: np.ndarray,
        p10_pred: np.ndarray,
        p90_pred: np.ndarray,
        festival_tiers: np.ndarray,
    ) -> "SplitConformalPredictor":
        """
        Calibrate on held-out calibration set.

        Parameters
        ----------
        y_true : true footfall values
        p10_pred : p10 quantile model predictions
        p90_pred : p90 quantile model predictions
        festival_tiers : festival tier for each observation (0–4)
        """
        # Nonconformity scores
        scores = np.maximum(p10_pred - y_true, y_true - p90_pred)

        for stratum, config in STRATA.items():
            tier_lo, tier_hi = config["tier_range"]
            mask = (festival_tiers >= tier_lo) & (festival_tiers <= tier_hi)
            stratum_scores = scores[mask]

            if len(stratum_scores) == 0:
                self.calibration_quantiles[stratum] = 0.0
                self.calibration_scores[stratum] = np.array([])
                self.n_calibration[stratum] = 0
                continue

            n = len(stratum_scores)
            # Conformal quantile level: ceil((n+1)(1-alpha)) / n
            quantile_level = min(
                np.ceil((n + 1) * (1 - self.alpha)) / n,
                1.0
            )
            q = float(np.quantile(stratum_scores, quantile_level))

            self.calibration_quantiles[stratum] = q
            self.calibration_scores[stratum] = stratum_scores
            self.n_calibration[stratum] = n

        self.is_calibrated = True
        return self

    def predict_interval(
        self,
        p10_pred: np.ndarray,
        p90_pred: np.ndarray,
        festival_tiers: Optional[np.ndarray] = None,
        day_type: Optional[str] = None,
    ) -> np.ndarray:
        """
        Expand prediction intervals by calibration quantile.

        Parameters
        ----------
        p10_pred : raw p10 predictions from quantile model
        p90_pred : raw p90 predictions from quantile model
        festival_tiers : tier array (used if day_type not specified)
        day_type : specific stratum (overrides festival_tiers)

        Returns
        -------
        np.ndarray of shape (n, 2): [[lower, upper], ...]
        """
        p10 = np.array(p10_pred, dtype=float)
        p90 = np.array(p90_pred, dtype=float)

        if not self.is_calibrated:
            return np.column_stack([p10, p90])

        if day_type is not None:
            # Apply single stratum to all rows
            q = self.calibration_quantiles.get(day_type, 0.0)
            lower = np.maximum(p10 - q, 0)
            upper = p90 + q
        else:
            # Per-row stratum assignment
            if festival_tiers is None:
                festival_tiers = np.zeros(len(p10), dtype=int)
            lower = np.zeros_like(p10)
            upper = np.zeros_like(p90)
            for i, tier in enumerate(festival_tiers):
                stratum = assign_stratum(int(tier))
                q = self.calibration_quantiles.get(stratum, 0.0)
                lower[i] = max(p10[i] - q, 0)
                upper[i] = p90[i] + q

        return np.column_stack([lower, upper])

    def compute_empirical_coverage(
        self,
        y_true: np.ndarray,
        p10_pred: np.ndarray,
        p90_pred: np.ndarray,
        festival_tiers: np.ndarray,
    ) -> Dict[str, Dict]:
        """
        Compute empirical coverage per stratum on test data.

        Returns dict of {stratum: {coverage, n, target, status}}
        """
        intervals = self.predict_interval(p10_pred, p90_pred, festival_tiers)
        lower = intervals[:, 0]
        upper = intervals[:, 1]
        covered = (y_true >= lower) & (y_true <= upper)

        results = {}
        for stratum, config in STRATA.items():
            tier_lo, tier_hi = config["tier_range"]
            mask = (festival_tiers >= tier_lo) & (festival_tiers <= tier_hi)
            if mask.sum() == 0:
                results[stratum] = {"n": 0, "coverage": None, "status": "no_data"}
                continue

            n = int(mask.sum())
            coverage = float(covered[mask].mean())
            target = config["coverage_target"]
            results[stratum] = {
                "n": n,
                "coverage": round(coverage, 4),
                "target": target,
                "status": "PASS" if coverage >= target else "FAIL",
                "calibration_quantile": self.calibration_quantiles.get(stratum, 0),
                "n_calibration": self.n_calibration.get(stratum, 0),
            }

        return results

    def coverage_summary(self) -> pd.DataFrame:
        """Return calibration summary as DataFrame."""
        rows = []
        for stratum, q in self.calibration_quantiles.items():
            rows.append({
                "stratum": stratum,
                "calibration_quantile": round(q, 1),
                "n_calibration": self.n_calibration.get(stratum, 0),
                "coverage_target": STRATA[stratum]["coverage_target"],
            })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Interval Width Monitor
# ---------------------------------------------------------------------------

class IntervalWidthMonitor:
    """
    Validates that prediction intervals are operationally useful.
    Too-wide intervals are useless for procurement planning.
    """

    def __init__(
        self,
        max_relative_width: Dict[str, float] = None,
    ):
        # Maximum acceptable (p90 - p10) / p50 ratio per stratum
        self.max_relative_width = max_relative_width or {
            "ordinary": 0.60,        # ±30%
            "major_festival": 1.20,  # ±60%
            "extraordinary": 2.50,   # ±125%
        }

    def check(
        self,
        predictions: pd.DataFrame,
        p50_col: str = "expected_footfall",
        p10_col: str = "minimum_staffing_estimate",
        p90_col: str = "maximum_procurement_estimate",
        tier_col: str = "festival_tier",
    ) -> Dict[str, Dict]:
        """Check interval widths per stratum."""
        results = {}
        for stratum, config in STRATA.items():
            tier_lo, tier_hi = config["tier_range"]
            mask = (predictions[tier_col] >= tier_lo) & (predictions[tier_col] <= tier_hi)
            stratum_df = predictions[mask]

            if stratum_df.empty:
                results[stratum] = {"status": "no_data"}
                continue

            p50 = stratum_df[p50_col].replace(0, np.nan)
            relative_width = (stratum_df[p90_col] - stratum_df[p10_col]) / p50
            median_width = float(relative_width.median())
            max_allowed = self.max_relative_width.get(stratum, 1.0)

            results[stratum] = {
                "median_relative_width": round(median_width, 3),
                "max_allowed": max_allowed,
                "status": "PASS" if median_width <= max_allowed else "WARN",
                "n": len(stratum_df),
            }

        return results
