"""
Temporal Feature Builder
=========================
Creates calendar and time-series lag features for each (temple, date).

Features generated:
  - day_of_week (0–6)
  - is_weekend, is_monday, is_friday
  - day_of_month (1–31)
  - day_of_year (1–366)
  - week_of_year (1–53)
  - month (1–12)
  - year
  - quarter (1–4)
  - days_until_year_end
  - is_school_holiday, is_government_holiday
  - lag_7, lag_14, lag_21, lag_28, lag_365 (footfall lags)
  - rolling_mean_7, rolling_mean_28, rolling_std_28
  - same_festival_last_year (key 21-day-ahead safe feature)
  - yoy_growth_trend (3-year rolling YoY growth rate)
"""

import datetime
import numpy as np
import pandas as pd
from typing import Optional, List

from src.panchangam.coincidence_detector import is_school_holiday, is_government_holiday


# ---------------------------------------------------------------------------
# Base Temporal Features
# ---------------------------------------------------------------------------

def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add basic calendar features derived from date."""
    df = df.copy()
    dates = pd.to_datetime(df[date_col])

    df["day_of_week"] = dates.dt.weekday          # 0=Mon, 6=Sun
    df["is_weekend"] = (dates.dt.weekday >= 5).astype(int)
    df["is_monday"] = (dates.dt.weekday == 0).astype(int)
    df["is_friday"] = (dates.dt.weekday == 4).astype(int)
    df["is_sunday"] = (dates.dt.weekday == 6).astype(int)
    df["day_of_month"] = dates.dt.day
    df["day_of_year"] = dates.dt.day_of_year
    df["week_of_year"] = dates.dt.isocalendar().week.astype(int)
    df["month"] = dates.dt.month
    df["year"] = dates.dt.year
    df["quarter"] = dates.dt.quarter
    df["days_until_year_end"] = (
        pd.to_datetime(dates.dt.year.astype(str) + "-12-31") - dates
    ).dt.days

    # School / government holidays
    df["is_school_holiday"] = dates.dt.date.map(is_school_holiday).astype(int)
    df["is_government_holiday"] = dates.dt.date.map(is_government_holiday).astype(int)

    # Tamil calendar month (1=Chittirai, 2=Vaigasi, ...) — solar, approximate
    # Approximation: solar month starts when sun enters each rashi
    # Tamil New Year ~ April 14
    tamil_year_start = pd.to_datetime(dates.dt.year.astype(str) + "-04-14")
    days_since_start = (dates - tamil_year_start).dt.days % 365
    df["tamil_solar_month_approx"] = (days_since_start // 30).clip(0, 11) + 1

    return df


# ---------------------------------------------------------------------------
# Lag / Rolling Features
# ---------------------------------------------------------------------------

def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "estimated_true_footfall",
    date_col: str = "date",
    temple_col: str = "temple_id",
    lags: List[int] = None,
) -> pd.DataFrame:
    """
    Add lag features for footfall time series.

    All lags must be >= 21 days to be valid for 21-day-ahead prediction.
    Standard lags: 21, 28, 35, 365 days.
    """
    if lags is None:
        lags = [21, 28, 35, 42, 365]

    df = df.copy()
    df = df.sort_values([temple_col, date_col])

    for lag in lags:
        col_name = f"lag_{lag}"
        df[col_name] = df.groupby(temple_col)[target_col].shift(lag)

    # Rolling statistics (computed over past; shifted to be inference-safe)
    for window in [7, 28, 90]:
        df[f"rolling_mean_{window}"] = (
            df.groupby(temple_col)[target_col]
            .transform(lambda x: x.shift(21).rolling(window, min_periods=3).mean())
        )
        df[f"rolling_std_{window}"] = (
            df.groupby(temple_col)[target_col]
            .transform(lambda x: x.shift(21).rolling(window, min_periods=3).std())
        )

    # Coefficient of variation (stability measure)
    roll_mean = df["rolling_mean_28"].replace(0, np.nan)
    df["rolling_cv_28"] = df["rolling_std_28"] / roll_mean

    return df


def add_same_festival_last_year(
    df: pd.DataFrame,
    festival_col: str = "festival_tier",
    footfall_col: str = "estimated_true_footfall",
    date_col: str = "date",
    temple_col: str = "temple_id",
    window_days: int = 14,
) -> pd.DataFrame:
    """
    For each row, find the same festival window last year and compute the
    average footfall. This is the single most important 21-day-safe feature.

    Logic: look back 365 ± window_days days and take the mean of
    days with festival_tier >= current tier.
    """
    df = df.copy()
    df = df.sort_values([temple_col, date_col])
    df[date_col] = pd.to_datetime(df[date_col])

    sflay_values = []

    for _, grp in df.groupby(temple_col):
        grp_indexed = grp.set_index(date_col).sort_index()
        sflay = []
        for date, row in grp_indexed.iterrows():
            target_tier = int(row[festival_col]) if pd.notna(row[festival_col]) else 0
            prev_year_center = date - pd.DateOffset(years=1)
            window_start = prev_year_center - pd.Timedelta(days=window_days)
            window_end = prev_year_center + pd.Timedelta(days=window_days)

            window_data = grp_indexed.loc[window_start:window_end]
            if not window_data.empty and footfall_col in window_data.columns:
                # Prefer same tier or higher
                same_tier = window_data[
                    window_data.get(festival_col, pd.Series(0, index=window_data.index)) >= target_tier
                ]
                if not same_tier.empty and same_tier[footfall_col].notna().any():
                    sflay.append(same_tier[footfall_col].mean())
                elif window_data[footfall_col].notna().any():
                    sflay.append(window_data[footfall_col].mean())
                else:
                    sflay.append(np.nan)
            else:
                sflay.append(np.nan)

        sflay_values.extend(sflay)

    df["same_festival_last_year"] = sflay_values
    df["sflay_ratio"] = df[footfall_col] / df["same_festival_last_year"].replace(0, np.nan)

    return df


def add_yoy_growth_trend(
    df: pd.DataFrame,
    footfall_col: str = "estimated_true_footfall",
    date_col: str = "date",
    temple_col: str = "temple_id",
    years_window: int = 3,
) -> pd.DataFrame:
    """
    Compute the year-over-year growth rate as a structural trend feature.
    Uses annual totals (by temple) and fits linear trend over years_window years.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df["_year"] = df[date_col].dt.year

    annual = df.groupby([temple_col, "_year"])[footfall_col].sum().reset_index()
    annual["yoy_growth"] = annual.groupby(temple_col)[footfall_col].pct_change()
    annual["rolling_yoy_growth"] = (
        annual.groupby(temple_col)["yoy_growth"]
        .transform(lambda x: x.rolling(years_window, min_periods=1).mean())
    )

    df = df.merge(
        annual[[temple_col, "_year", "rolling_yoy_growth"]],
        on=[temple_col, "_year"],
        how="left",
    )
    df.drop(columns=["_year"], inplace=True)
    df["rolling_yoy_growth"] = df["rolling_yoy_growth"].fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# Unified Temporal Feature Builder
# ---------------------------------------------------------------------------

class TemporalFeatureBuilder:
    """Applies all temporal feature transformations."""

    def __init__(
        self,
        lags: List[int] = None,
        festival_window_days: int = 14,
        yoy_years_window: int = 3,
    ):
        self.lags = lags or [21, 28, 35, 42, 365]
        self.festival_window_days = festival_window_days
        self.yoy_years_window = yoy_years_window

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_col: str = "estimated_true_footfall",
        date_col: str = "date",
        temple_col: str = "temple_id",
    ) -> pd.DataFrame:
        """Apply all temporal features. Operates in-place, returns augmented df."""
        df = add_calendar_features(df, date_col)
        df = add_lag_features(df, target_col, date_col, temple_col, self.lags)
        df = add_same_festival_last_year(
            df, "festival_tier", target_col, date_col, temple_col,
            self.festival_window_days
        )
        df = add_yoy_growth_trend(df, target_col, date_col, temple_col, self.yoy_years_window)
        return df
