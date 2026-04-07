"""
COVID Period Handler
====================
Marks COVID-affected dates with regime weights and includes recovery trend features.

Regime classification:
  - lockdown        : weight=0.0  (data excluded from training)
  - partial_reopen  : weight=0.3  (data included with low weight)
  - post_reopen     : weight=1.0  (normal data)

Tamil Nadu COVID timeline (approximate):
  - 2020-03-25 to 2020-06-07 : full lockdown (national)
  - 2020-06-08 to 2020-10-31 : phased reopening
  - 2020-11-01 to 2021-04-04 : partial operations
  - 2021-04-05 to 2021-06-14 : second wave lockdown (TN)
  - 2021-06-15 to 2022-02-28 : recovery / oscillating restrictions
  - 2022-03-01 onwards        : full post-reopen
"""

import datetime
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# COVID Regime Timeline
# ---------------------------------------------------------------------------

COVID_REGIMES: List[Dict] = [
    {
        "name": "pre_covid",
        "start": datetime.date(2015, 1, 1),
        "end": datetime.date(2020, 3, 24),
        "weight": 1.0,
        "code": "pre",
    },
    {
        "name": "lockdown_1",
        "start": datetime.date(2020, 3, 25),
        "end": datetime.date(2020, 6, 7),
        "weight": 0.0,
        "code": "lock",
    },
    {
        "name": "phased_reopening",
        "start": datetime.date(2020, 6, 8),
        "end": datetime.date(2020, 10, 31),
        "weight": 0.3,
        "code": "partial",
    },
    {
        "name": "partial_operations",
        "start": datetime.date(2020, 11, 1),
        "end": datetime.date(2021, 4, 4),
        "weight": 0.5,
        "code": "partial",
    },
    {
        "name": "lockdown_2",
        "start": datetime.date(2021, 4, 5),
        "end": datetime.date(2021, 6, 14),
        "weight": 0.0,
        "code": "lock",
    },
    {
        "name": "recovery",
        "start": datetime.date(2021, 6, 15),
        "end": datetime.date(2022, 2, 28),
        "weight": 0.6,
        "code": "partial",
    },
    {
        "name": "post_reopen",
        "start": datetime.date(2022, 3, 1),
        "end": datetime.date(2030, 12, 31),
        "weight": 1.0,
        "code": "post",
    },
]

# Full reopen date (used for recovery trend feature)
FULL_REOPEN_DATE = datetime.date(2022, 3, 1)


# ---------------------------------------------------------------------------
# COVID Handler
# ---------------------------------------------------------------------------

class CovidHandler:
    """
    Classifies dates into COVID regimes and adds recovery trend features.
    """

    def __init__(self, regimes: List[Dict] = None, full_reopen_date: datetime.date = None):
        self.regimes = regimes or COVID_REGIMES
        self.full_reopen_date = full_reopen_date or FULL_REOPEN_DATE
        # Build lookup DataFrame for fast vectorized operations
        self._regime_df = self._build_regime_df()

    def _build_regime_df(self) -> pd.DataFrame:
        rows = []
        for reg in self.regimes:
            rows.append({
                "start": pd.Timestamp(reg["start"]),
                "end": pd.Timestamp(reg["end"]),
                "weight": reg["weight"],
                "code": reg["code"],
                "name": reg["name"],
            })
        return pd.DataFrame(rows)

    def get_regime(self, date: datetime.date) -> Dict:
        """Return regime dict for a given date."""
        ts = pd.Timestamp(date)
        for reg in self.regimes:
            if pd.Timestamp(reg["start"]) <= ts <= pd.Timestamp(reg["end"]):
                return reg
        return {"name": "unknown", "weight": 1.0, "code": "pre"}

    def get_weight(self, date: datetime.date) -> float:
        """Return training sample weight for a date."""
        return self.get_regime(date)["weight"]

    def months_since_full_reopen(self, date: datetime.date) -> float:
        """Return months since full reopen (negative if before reopen)."""
        delta = (date - self.full_reopen_date).days
        return delta / 30.0

    def add_covid_features(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
    ) -> pd.DataFrame:
        """
        Add COVID-related columns to a DataFrame:
          - covid_regime_code: 'pre', 'lock', 'partial', 'post'
          - covid_weight: sample weight (0.0–1.0)
          - months_since_full_reopen: recovery trend feature
          - is_covid_affected: bool
          - is_lockdown: bool
        """
        df = df.copy()
        dates = pd.to_datetime(df[date_col])

        codes = []
        weights = []
        months_since = []

        for date_ts in dates:
            date = date_ts.date()
            reg = self.get_regime(date)
            codes.append(reg["code"])
            weights.append(reg["weight"])
            months_since.append(self.months_since_full_reopen(date))

        df["covid_regime_code"] = codes
        df["covid_weight"] = weights
        df["months_since_full_reopen"] = months_since
        df["is_covid_affected"] = df["covid_regime_code"].isin(["lock", "partial"])
        df["is_lockdown"] = df["covid_regime_code"] == "lock"

        return df

    def get_training_weights(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
    ) -> np.ndarray:
        """Return sample weight array for training (0 for lockdown, 1 for normal)."""
        if "covid_weight" not in df.columns:
            df = self.add_covid_features(df, date_col)
        return df["covid_weight"].values

    def filter_trainable(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        min_weight: float = 0.1,
    ) -> pd.DataFrame:
        """
        Return subset of df with covid_weight >= min_weight.
        Full lockdown days (weight=0) are excluded from training.
        """
        if "covid_weight" not in df.columns:
            df = self.add_covid_features(df, date_col)
        return df[df["covid_weight"] >= min_weight]

    def yoy_comparison_valid(
        self,
        date: datetime.date,
        comparison_date: datetime.date,
    ) -> bool:
        """
        Check if year-over-year comparison is valid (both dates in same regime quality).
        Returns False if one date is in lockdown and other is not.
        """
        w1 = self.get_weight(date)
        w2 = self.get_weight(comparison_date)
        # If one is lockdown (0) and other is not, comparison is invalid
        if (w1 == 0) != (w2 == 0):
            return False
        return True


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

covid_handler = CovidHandler()


if __name__ == "__main__":
    # Smoke test
    test_dates = [
        datetime.date(2019, 11, 1),   # pre-COVID
        datetime.date(2020, 4, 15),   # lockdown
        datetime.date(2020, 8, 15),   # partial
        datetime.date(2022, 6, 1),    # post-reopen
    ]
    for d in test_dates:
        reg = covid_handler.get_regime(d)
        months = covid_handler.months_since_full_reopen(d)
        print(f"{d}: regime={reg['name']}, weight={reg['weight']}, "
              f"months_since_reopen={months:.1f}")

    # DataFrame test
    dates = pd.date_range("2020-01-01", "2022-12-31", freq="ME")
    df = pd.DataFrame({"date": dates, "ticket_count": 10000})
    enriched = covid_handler.add_covid_features(df)
    print(enriched[["date", "covid_regime_code", "covid_weight",
                     "months_since_full_reopen"]].head(20).to_string())
