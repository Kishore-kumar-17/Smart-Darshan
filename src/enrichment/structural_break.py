"""
Structural Break Detection
===========================
Detects regime breaks in historical footfall caused by:
  - New highway openings (expanded catchment area)
  - New bus routes serving temple towns
  - Temple renovation / closure periods

Uses a Chow test to identify the break point and fits separate
trend/multiplier surfaces pre- and post-break.
"""

import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Event Log (Road / Route Changes)
# ---------------------------------------------------------------------------

# Example event log structure. In production this is loaded from
# data/raw/road_connectivity/ CSVs.
EXAMPLE_ROAD_EVENTS = [
    {
        "event_id": "EVT001",
        "temple_id": "TVA001",
        "event_type": "highway_opening",
        "event_date": "2022-03-15",
        "description": "NH-66 extension reducing Tiruvannamalai drive time by 40 min",
        "expected_catchment_change_pct": 15,
    },
    {
        "event_id": "EVT002",
        "temple_id": "PAL001",
        "event_type": "bus_route_opening",
        "event_date": "2021-07-01",
        "description": "New TNSTC daily service Coimbatore–Palani",
        "expected_catchment_change_pct": 8,
    },
    {
        "event_id": "EVT003",
        "temple_id": "TVM001",
        "event_type": "highway_opening",
        "event_date": "2019-12-01",
        "description": "Chennai–Madurai four-lane completion",
        "expected_catchment_change_pct": 20,
    },
]


# ---------------------------------------------------------------------------
# Chow Test
# ---------------------------------------------------------------------------

def chow_test(
    y: np.ndarray,
    X: np.ndarray,
    break_idx: int,
) -> Tuple[float, float]:
    """
    Chow test for structural break at break_idx.

    Returns (F_statistic, p_value).
    Null hypothesis: no structural break (same regression pre- and post-).
    """
    n = len(y)
    k = X.shape[1]

    if break_idx < k + 1 or n - break_idx < k + 1:
        return np.nan, np.nan

    # Full model (pooled)
    try:
        beta_full, res_full, _, _ = np.linalg.lstsq(X, y, rcond=None)
        RSS_full = np.sum((y - X @ beta_full) ** 2)
    except np.linalg.LinAlgError:
        return np.nan, np.nan

    # Sub-models
    X1, y1 = X[:break_idx], y[:break_idx]
    X2, y2 = X[break_idx:], y[break_idx:]

    try:
        beta1, _, _, _ = np.linalg.lstsq(X1, y1, rcond=None)
        beta2, _, _, _ = np.linalg.lstsq(X2, y2, rcond=None)
        RSS1 = np.sum((y1 - X1 @ beta1) ** 2)
        RSS2 = np.sum((y2 - X2 @ beta2) ** 2)
        RSS_sub = RSS1 + RSS2
    except np.linalg.LinAlgError:
        return np.nan, np.nan

    if RSS_sub == 0:
        return np.inf, 0.0

    numerator = (RSS_full - RSS_sub) / k
    denominator = RSS_sub / (n - 2 * k)

    if denominator == 0:
        return np.inf, 0.0

    F_stat = numerator / denominator
    p_val = 1.0 - stats.f.cdf(F_stat, k, n - 2 * k)
    return float(F_stat), float(p_val)


# ---------------------------------------------------------------------------
# Break Detector
# ---------------------------------------------------------------------------

class StructuralBreakDetector:
    """
    Detects structural breaks in footfall time series.
    Maintains a registry of known events and statistically tests for breaks.
    """

    def __init__(self, p_value_threshold: float = 0.05):
        self.p_threshold = p_value_threshold
        self.detected_breaks: Dict[str, List[Dict]] = {}
        self.regime_weights: Dict[str, pd.DataFrame] = {}

    def load_event_log(self, events: List[Dict]) -> "StructuralBreakDetector":
        """Load known infrastructure/route change events."""
        self.events = events
        return self

    def detect_break_at_event(
        self,
        temple_id: str,
        footfall_series: pd.Series,
        event_date: pd.Timestamp,
        feature_matrix: Optional[pd.DataFrame] = None,
        min_window_days: int = 90,
    ) -> Dict:
        """
        Test for a structural break around a known event date.

        Parameters
        ----------
        temple_id : str
        footfall_series : pd.Series indexed by date
        event_date : pd.Timestamp
        feature_matrix : optional DataFrame with regressors (trend, festival_tier, etc.)
        min_window_days : minimum days in each sub-period for reliable estimation

        Returns dict with test result.
        """
        series = footfall_series.sort_index().dropna()
        if event_date not in series.index:
            # Find nearest available date
            idx_pos = series.index.searchsorted(event_date)
            idx_pos = min(idx_pos, len(series) - 1)
            break_idx = idx_pos
        else:
            break_idx = series.index.get_loc(event_date)

        if break_idx < min_window_days or len(series) - break_idx < min_window_days:
            return {
                "temple_id": temple_id,
                "event_date": event_date,
                "F_stat": np.nan,
                "p_value": np.nan,
                "break_detected": False,
                "reason": "insufficient_data",
            }

        y = np.log1p(series.values)

        if feature_matrix is not None:
            X = feature_matrix.reindex(series.index).fillna(0).values
            X = np.column_stack([np.ones(len(y)), X])
        else:
            # Simple linear trend
            t = np.arange(len(y))
            X = np.column_stack([np.ones(len(y)), t])

        F_stat, p_val = chow_test(y, X, break_idx)
        break_detected = (not np.isnan(p_val)) and (p_val < self.p_threshold)

        result = {
            "temple_id": temple_id,
            "event_date": event_date,
            "F_stat": F_stat,
            "p_value": p_val,
            "break_detected": break_detected,
            "break_idx": break_idx,
            "n_pre": break_idx,
            "n_post": len(y) - break_idx,
        }

        if break_detected:
            if temple_id not in self.detected_breaks:
                self.detected_breaks[temple_id] = []
            self.detected_breaks[temple_id].append(result)

        return result

    def scan_for_breaks(
        self,
        temple_id: str,
        footfall_series: pd.Series,
        scan_freq: str = "90D",
        min_window_days: int = 90,
    ) -> List[Dict]:
        """
        Scan the entire history for breaks without a known event date.
        Tests candidate break points at scan_freq intervals.
        """
        series = footfall_series.sort_index().dropna()
        y = np.log1p(series.values)
        t = np.arange(len(y))
        X = np.column_stack([np.ones(len(y)), t])

        candidates = pd.date_range(
            series.index[min_window_days],
            series.index[-min_window_days],
            freq=scan_freq,
        )

        results = []
        for candidate_date in candidates:
            if candidate_date not in series.index:
                idx = series.index.searchsorted(candidate_date)
                if idx >= len(series):
                    continue
            else:
                idx = series.index.get_loc(candidate_date)

            if isinstance(idx, slice):
                idx = idx.start

            F, p = chow_test(y, X, int(idx))
            if not np.isnan(p) and p < self.p_threshold:
                results.append({
                    "temple_id": temple_id,
                    "candidate_date": candidate_date,
                    "F_stat": F,
                    "p_value": p,
                    "break_idx": idx,
                })

        return results

    def get_regime_weight(
        self,
        temple_id: str,
        date: pd.Timestamp,
        regime_breaks: Optional[List[pd.Timestamp]] = None,
    ) -> float:
        """
        Return sample weight for a date given known regime breaks.
        Dates in earlier regimes get lower weight for post-break model fitting.
        Post-break data gets weight 1.0; each regime further back gets 0.5 less.
        """
        if not regime_breaks:
            breaks_for_temple = [
                b["event_date"]
                for b in self.detected_breaks.get(temple_id, [])
                if b["break_detected"]
            ]
        else:
            breaks_for_temple = sorted(regime_breaks)

        if not breaks_for_temple:
            return 1.0

        latest_break = max(breaks_for_temple)
        if date >= latest_break:
            return 1.0
        # Each regime further back gets 0.5 discount
        n_regimes_back = sum(1 for b in breaks_for_temple if date < b)
        return max(0.1, 0.5 ** n_regimes_back)

    def add_regime_features(
        self,
        df: pd.DataFrame,
        temple_id: str,
        date_col: str = "date",
    ) -> pd.DataFrame:
        """Add regime indicator columns to the feature DataFrame."""
        df = df.copy()
        breaks = sorted([
            pd.Timestamp(b["event_date"])
            for b in self.detected_breaks.get(temple_id, [])
            if b["break_detected"]
        ])

        df["regime_id"] = 0
        df["months_since_regime_break"] = 0.0

        if breaks:
            dates = pd.to_datetime(df[date_col])
            for i, break_date in enumerate(breaks):
                mask = dates >= break_date
                df.loc[mask, "regime_id"] = i + 1
                df.loc[mask, "months_since_regime_break"] = (
                    (dates[mask] - break_date).dt.days / 30.0
                )

        return df


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

break_detector = StructuralBreakDetector()
break_detector.load_event_log(EXAMPLE_ROAD_EVENTS)
