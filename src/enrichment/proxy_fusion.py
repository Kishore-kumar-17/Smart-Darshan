"""
Proxy Signal Fusion
====================
Merges ticket counter data with proxy signals:
  - Parking entry counts
  - TNSTC bus deployment records
  - Google Trends search interest
  - Annadhanam (free meal) beneficiary counts

All proxy signals are normalized and merged into a unified enriched DataFrame.
The 21-day-ahead inference constraint is enforced: only signals available
at prediction time are used in the feature set.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Optional, Dict, List


# ---------------------------------------------------------------------------
# Normalization Helpers
# ---------------------------------------------------------------------------

def normalize_minmax(series: pd.Series, min_val: float = None, max_val: float = None) -> pd.Series:
    """Min-max normalize to [0, 1], using training stats if provided."""
    lo = min_val if min_val is not None else series.min()
    hi = max_val if max_val is not None else series.max()
    if hi == lo:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


def rolling_zscore(series: pd.Series, window: int = 28) -> pd.Series:
    """Rolling z-score normalization."""
    mu = series.rolling(window, min_periods=1).mean()
    sigma = series.rolling(window, min_periods=1).std().fillna(1.0).replace(0, 1.0)
    return (series - mu) / sigma


# ---------------------------------------------------------------------------
# Proxy Signal Processors
# ---------------------------------------------------------------------------

class ParkingProcessor:
    """
    Processes parking entry count data.

    Inference-safe: for 21-day-ahead prediction, uses same-festival-last-year
    parking count rather than current-period count.
    """

    def process(
        self,
        parking_raw: pd.DataFrame,
        date_col: str = "date",
        count_col: str = "vehicle_count",
        temple_col: str = "temple_id",
    ) -> pd.DataFrame:
        """
        Returns processed parking DataFrame with derived features.
        Columns: date, temple_id, vehicle_count, parking_zscore,
                 parking_yoy_ratio (same date ± 7 days last year).
        """
        df = parking_raw.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values([temple_col, date_col])

        results = []
        for temple_id, grp in df.groupby(temple_col):
            grp = grp.set_index(date_col).sort_index()
            grp["parking_zscore"] = rolling_zscore(grp[count_col])
            # Year-over-year ratio: compare to same day ± 7 days last year
            grp["parking_yoy_ratio"] = self._yoy_ratio(grp[count_col])
            grp["vehicle_count"] = grp[count_col]
            grp["temple_id"] = temple_id
            results.append(grp.reset_index().rename(columns={"index": date_col}))

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    def _yoy_ratio(self, series: pd.Series, window_days: int = 7) -> pd.Series:
        """Compute ratio to same ±window_days period last year."""
        ratios = {}
        for date, val in series.items():
            prev_year = date - pd.DateOffset(years=1)
            window = pd.date_range(prev_year - pd.Timedelta(days=window_days),
                                   prev_year + pd.Timedelta(days=window_days), freq="D")
            last_year_vals = series.reindex(window).dropna()
            if len(last_year_vals) > 0:
                ratios[date] = val / last_year_vals.mean() if last_year_vals.mean() > 0 else 1.0
            else:
                ratios[date] = 1.0
        return pd.Series(ratios)

    def get_inference_value(
        self,
        target_date: pd.Timestamp,
        temple_id: str,
        processed_parking: pd.DataFrame,
        festival_name: Optional[str] = None,
        window_days: int = 14,
    ) -> float:
        """
        For 21-day-ahead inference: return last-year parking count for same festival.
        Falls back to same calendar ± 14 days last year.
        """
        df = processed_parking
        mask = df["temple_id"] == temple_id
        prev_year_start = target_date - pd.DateOffset(years=1) - pd.Timedelta(days=window_days)
        prev_year_end = target_date - pd.DateOffset(years=1) + pd.Timedelta(days=window_days)

        window_data = df[mask & (df["date"] >= prev_year_start) & (df["date"] <= prev_year_end)]
        if window_data.empty:
            return 0.0
        return float(window_data["vehicle_count"].mean())


class TNSTCProcessor:
    """
    Processes TNSTC (Tamil Nadu State Transport Corporation) special bus records.
    Bus deployment counts are announced 30+ days ahead for major festivals.
    """

    def process(
        self,
        tnstc_raw: pd.DataFrame,
        date_col: str = "date",
        bus_col: str = "special_buses",
        temple_col: str = "temple_id",
    ) -> pd.DataFrame:
        """
        Returns processed DataFrame with tnstc_bus_index (normalized bus count).
        """
        df = tnstc_raw.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        results = []
        for temple_id, grp in df.groupby(temple_col):
            grp = grp.set_index(date_col).sort_index()
            # Normalize bus count to a 0–10 index
            max_buses = grp[bus_col].quantile(0.99)
            grp["tnstc_bus_index"] = (grp[bus_col] / max(max_buses, 1)).clip(0, 10) * 10
            grp["temple_id"] = temple_id
            results.append(grp.reset_index())

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    def get_announced_bus_count(
        self,
        target_date: pd.Timestamp,
        temple_id: str,
        processed_tnstc: pd.DataFrame,
        announcement_lag_days: int = 30,
    ) -> float:
        """
        Return announced bus count if available >= announcement_lag_days before target.
        For ordinary days without announcement, return last-year value.
        """
        df = processed_tnstc
        mask = (df["temple_id"] == temple_id) & (df["date"] == target_date)
        if mask.any():
            return float(df[mask]["tnstc_bus_index"].iloc[0])
        # Fall back: same ± 14 days last year
        prev_year = target_date - pd.DateOffset(years=1)
        window = df[
            (df["temple_id"] == temple_id) &
            (df["date"] >= prev_year - pd.Timedelta(days=14)) &
            (df["date"] <= prev_year + pd.Timedelta(days=14))
        ]
        return float(window["tnstc_bus_index"].mean()) if not window.empty else 0.0


class GoogleTrendsProcessor:
    """
    Processes Google Trends search interest data.

    Inference constraint: Use 28-day rolling average with 24+ day lag.
    This ensures the signal is available at 21-day-ahead prediction time.
    """

    def process(
        self,
        trends_raw: pd.DataFrame,
        date_col: str = "date",
        interest_col: str = "search_interest",
        temple_col: str = "temple_id",
        rolling_window: int = 28,
        inference_lag_days: int = 28,
    ) -> pd.DataFrame:
        """
        Returns DataFrame with lagged rolling average of Google Trends interest.
        Column: trends_rolling_28d (lagged 28 days = safe for 21-day-ahead inference).
        """
        df = trends_raw.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        results = []
        for temple_id, grp in df.groupby(temple_col):
            grp = grp.set_index(date_col).sort_index()
            rolling_avg = grp[interest_col].rolling(rolling_window, min_periods=7).mean()
            # Lag by inference_lag_days so signal is available at prediction time
            grp["trends_rolling_28d"] = rolling_avg.shift(inference_lag_days)
            grp["trends_normalized"] = normalize_minmax(grp["trends_rolling_28d"].fillna(0))
            grp["temple_id"] = temple_id
            results.append(grp.reset_index())

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


# ---------------------------------------------------------------------------
# Proxy Fusion Pipeline
# ---------------------------------------------------------------------------

class ProxyFusionPipeline:
    """
    Merges ticket counter data with all proxy signals into a single DataFrame.
    Enforces the 21-day-ahead inference constraint throughout.
    """

    def __init__(self):
        self.parking_proc = ParkingProcessor()
        self.tnstc_proc = TNSTCProcessor()
        self.trends_proc = GoogleTrendsProcessor()

    def fit_transform(
        self,
        ticket_df: pd.DataFrame,
        parking_df: Optional[pd.DataFrame] = None,
        tnstc_df: Optional[pd.DataFrame] = None,
        trends_df: Optional[pd.DataFrame] = None,
        date_col: str = "date",
        temple_col: str = "temple_id",
        ticket_col: str = "ticket_count",
        annadhanam_col: Optional[str] = "annadhanam_count",
    ) -> pd.DataFrame:
        """
        Merge all proxy signals with ticket counter data.

        Returns enriched DataFrame with columns:
          date, temple_id, ticket_count, parking_vehicle_count, parking_zscore,
          tnstc_bus_index, trends_rolling_28d, annadhanam_ratio,
          parking_to_ticket_ratio, is_weekend
        """
        base = ticket_df.copy()
        base[date_col] = pd.to_datetime(base[date_col])

        # Weekend flag
        base["is_weekend"] = base[date_col].dt.weekday >= 5
        base["day_of_week"] = base[date_col].dt.weekday

        # Annadhanam ratio
        if annadhanam_col and annadhanam_col in base.columns:
            base["annadhanam_ratio"] = (
                base[annadhanam_col] / base[ticket_col].replace(0, np.nan)
            ).fillna(1.0).clip(0, 20)
        else:
            base["annadhanam_ratio"] = 1.0

        # Merge parking
        if parking_df is not None and not parking_df.empty:
            proc_parking = self.parking_proc.process(parking_df)
            proc_parking = proc_parking.rename(columns={"vehicle_count": "parking_vehicle_count"})
            merge_cols = [date_col, temple_col, "parking_vehicle_count", "parking_zscore"]
            merge_cols = [c for c in merge_cols if c in proc_parking.columns]
            base = base.merge(proc_parking[merge_cols], on=[date_col, temple_col], how="left")
            base["parking_to_ticket_ratio"] = (
                base["parking_vehicle_count"] / base[ticket_col].replace(0, np.nan)
            ).fillna(0.5).clip(0, 10)
        else:
            base["parking_vehicle_count"] = np.nan
            base["parking_zscore"] = 0.0
            base["parking_to_ticket_ratio"] = 0.5

        # Merge TNSTC
        if tnstc_df is not None and not tnstc_df.empty:
            proc_tnstc = self.tnstc_proc.process(tnstc_df)
            tnstc_cols = [date_col, temple_col, "tnstc_bus_index"]
            tnstc_cols = [c for c in tnstc_cols if c in proc_tnstc.columns]
            base = base.merge(proc_tnstc[tnstc_cols], on=[date_col, temple_col], how="left")
            base["tnstc_bus_index"] = base["tnstc_bus_index"].fillna(0.0)
        else:
            base["tnstc_bus_index"] = 0.0

        # Merge Google Trends
        if trends_df is not None and not trends_df.empty:
            proc_trends = self.trends_proc.process(trends_df)
            trends_cols = [date_col, temple_col, "trends_rolling_28d", "trends_normalized"]
            trends_cols = [c for c in trends_cols if c in proc_trends.columns]
            base = base.merge(proc_trends[trends_cols], on=[date_col, temple_col], how="left")
            base["trends_rolling_28d"] = base["trends_rolling_28d"].fillna(0.0)
            base["trends_normalized"] = base["trends_normalized"].fillna(0.0)
        else:
            base["trends_rolling_28d"] = 0.0
            base["trends_normalized"] = 0.0

        return base

    def transform_for_inference(
        self,
        target_dates: pd.DatetimeIndex,
        temple_id: str,
        historical_enriched: pd.DataFrame,
        panchangam_features: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct feature rows for inference (21-day-ahead) using only
        historically available signals (last-year values, announced counts).
        """
        rows = []
        for target_date in target_dates:
            # For inference: use last-year proxy values as placeholders
            prev_year = target_date - pd.DateOffset(years=1)
            hist_mask = (
                (historical_enriched["temple_id"] == temple_id) &
                (historical_enriched["date"] >= prev_year - pd.Timedelta(days=14)) &
                (historical_enriched["date"] <= prev_year + pd.Timedelta(days=14))
            )
            hist_window = historical_enriched[hist_mask]

            row = {"date": target_date, "temple_id": temple_id}
            for col in ["parking_to_ticket_ratio", "tnstc_bus_index",
                        "trends_rolling_28d", "annadhanam_ratio", "is_weekend"]:
                if not hist_window.empty and col in hist_window.columns:
                    row[col] = hist_window[col].mean()
                else:
                    row[col] = 0.0

            # Override is_weekend with actual target date
            row["is_weekend"] = target_date.weekday() >= 5
            row["day_of_week"] = target_date.weekday()
            rows.append(row)

        inference_df = pd.DataFrame(rows)
        # Merge panchangam features
        pan = panchangam_features.copy()
        if "date" not in pan.columns:
            pan = pan.reset_index()
        pan["date"] = pd.to_datetime(pan["date"])
        inference_df["date"] = pd.to_datetime(inference_df["date"])
        merged = inference_df.merge(pan, on="date", how="left")
        return merged
