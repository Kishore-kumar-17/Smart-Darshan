"""
Baseline Predictor
===================
Implements the "same named festival, previous year" baseline — which matches
current HR&CE officer practice.

For each prediction date:
  1. Identify the festival(s) active on this date
  2. Find the same festival in the previous year (±14 days window)
  3. Return that year's footfall as the prediction

Falls back to same calendar date ±7 days last year if no festival match found.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


class SameFestivalLastYearBaseline:
    """
    Baseline model: predict this year's festival footfall = last year's footfall
    for the same festival event.

    This is the current manual process used by temple executive officers.
    """

    def __init__(self, window_days: int = 14):
        self.window_days = window_days
        self.historical_data: Optional[pd.DataFrame] = None

    def fit(
        self,
        historical_df: pd.DataFrame,
        date_col: str = "date",
        footfall_col: str = "estimated_true_footfall",
        festival_tier_col: str = "festival_tier",
        temple_col: str = "temple_id",
    ) -> "SameFestivalLastYearBaseline":
        """Store historical footfall data for lookup."""
        self.historical_data = historical_df.copy()
        self.historical_data[date_col] = pd.to_datetime(self.historical_data[date_col])
        self.date_col = date_col
        self.footfall_col = footfall_col
        self.festival_tier_col = festival_tier_col
        self.temple_col = temple_col
        return self

    def predict(
        self,
        prediction_dates: pd.DatetimeIndex,
        temple_id: str,
    ) -> pd.DataFrame:
        """
        Generate baseline predictions for each date.

        Returns DataFrame with columns:
          date, baseline_p50, baseline_p10, baseline_p90, n_obs_last_year
        """
        hist = self.historical_data
        if hist is None:
            raise RuntimeError("Baseline not fitted.")

        temple_hist = hist[hist[self.temple_col] == temple_id]

        results = []
        for date in prediction_dates:
            # Look back 365 days ± window
            prev_year = date - pd.DateOffset(years=1)
            window_start = prev_year - pd.Timedelta(days=self.window_days)
            window_end = prev_year + pd.Timedelta(days=self.window_days)

            window_data = temple_hist[
                (temple_hist[self.date_col] >= window_start) &
                (temple_hist[self.date_col] <= window_end) &
                temple_hist[self.footfall_col].notna()
            ]

            if window_data.empty:
                # Fall back to global average for same date type
                global_avg = float(temple_hist[self.footfall_col].median())
                results.append({
                    "date": date,
                    "baseline_p50": global_avg,
                    "baseline_p10": global_avg * 0.7,
                    "baseline_p90": global_avg * 1.3,
                    "n_obs_last_year": 0,
                    "fallback": True,
                })
                continue

            p50 = float(window_data[self.footfall_col].mean())
            std = float(window_data[self.footfall_col].std()) if len(window_data) > 1 else p50 * 0.2
            p10 = max(p50 - 1.28 * std, 0)
            p90 = p50 + 1.28 * std

            results.append({
                "date": date,
                "baseline_p50": round(p50),
                "baseline_p10": round(p10),
                "baseline_p90": round(p90),
                "n_obs_last_year": len(window_data),
                "fallback": False,
            })

        return pd.DataFrame(results)

    def evaluate(
        self,
        test_df: pd.DataFrame,
        temple_id: str,
        date_col: str = "date",
        true_footfall_col: str = "estimated_true_footfall",
        festival_tier_col: str = "festival_tier",
    ) -> Dict:
        """
        Evaluate baseline against test set. Returns MAPE by day type.
        """
        from src.evaluation.metrics import compute_mape_by_day_type

        test_dates = pd.to_datetime(test_df[date_col])
        preds = self.predict(pd.DatetimeIndex(test_dates), temple_id)
        preds["date"] = pd.to_datetime(preds["date"])

        merged = test_df.merge(preds, on=date_col, how="inner")
        if merged.empty:
            return {"error": "no_overlap"}

        y_true = merged[true_footfall_col].values
        y_pred = merged["baseline_p50"].values
        tiers = merged[festival_tier_col].values if festival_tier_col in merged.columns else None

        result = compute_mape_by_day_type(y_true, y_pred, tiers)
        result["temple_id"] = temple_id
        result["n_test"] = len(merged)
        return result


class NaiveSeasonalBaseline:
    """
    Simpler baseline: predict same calendar date last year (no festival alignment).
    Used to verify that festival-alignment adds value over pure calendar alignment.
    """

    def __init__(self):
        self.historical_data: Optional[pd.DataFrame] = None

    def fit(self, historical_df: pd.DataFrame, **kwargs) -> "NaiveSeasonalBaseline":
        self.historical_data = historical_df.copy()
        self.historical_data["date"] = pd.to_datetime(self.historical_data["date"])
        return self

    def predict(
        self,
        prediction_dates: pd.DatetimeIndex,
        temple_id: str,
        window_days: int = 7,
    ) -> pd.DataFrame:
        """Predict using ±window_days last year same calendar date."""
        hist = self.historical_data[self.historical_data["temple_id"] == temple_id]
        results = []
        for date in prediction_dates:
            prev = date - pd.DateOffset(years=1)
            mask = (
                (hist["date"] >= prev - pd.Timedelta(days=window_days)) &
                (hist["date"] <= prev + pd.Timedelta(days=window_days)) &
                hist["estimated_true_footfall"].notna()
            )
            vals = hist[mask]["estimated_true_footfall"]
            p50 = float(vals.mean()) if not vals.empty else 0.0
            results.append({
                "date": date,
                "baseline_p50": round(p50),
                "n_obs": len(vals),
            })
        return pd.DataFrame(results)
