"""
Cross-Temple Feature Builder
==============================
For each temple pair within 150 km, computes historical residual correlation
during major festivals and adds neighbor-festival features.

Captures effects like:
  - Tiruvannamalai Karthigai Deepam suppressing Chidambaram footfall
  - Thaipusam at Palani creating demand surge at nearby Madurai
  - Pilgrimage circuit effects (devotees visiting multiple temples in a trip)

Features added per (temple, date):
  - neighbor_{temple_id}_days_away    : days until/since major festival at neighbor
  - neighbor_{temple_id}_festival_tier: tier of neighbor's upcoming festival
  - circuit_demand_score              : aggregate nearby festival demand index
  - has_major_neighbor_festival       : bool (within 7 days)
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Tuple
import yaml


# ---------------------------------------------------------------------------
# Temple Distance Matrix
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in km."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def build_distance_matrix(temples_config: Dict) -> pd.DataFrame:
    """
    Build pairwise distance matrix from temple coordinates.

    Returns DataFrame with columns: temple_1, temple_2, distance_km
    """
    temples = temples_config.get("temples", {})
    rows = []
    ids = list(temples.keys())
    for i, id1 in enumerate(ids):
        for id2 in ids[i + 1:]:
            t1 = temples[id1]
            t2 = temples[id2]
            dist = haversine_km(t1["lat"], t1["lon"], t2["lat"], t2["lon"])
            rows.append({"temple_1": id1, "temple_2": id2, "distance_km": dist})
            rows.append({"temple_1": id2, "temple_2": id1, "distance_km": dist})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cross-Temple Correlation Analysis
# ---------------------------------------------------------------------------

class CrossTempleCorrelationAnalyzer:
    """
    Analyzes footfall residual correlations between temple pairs during major festivals.
    """

    def __init__(
        self,
        max_distance_km: float = 150.0,
        p_value_threshold: float = 0.05,
    ):
        self.max_distance_km = max_distance_km
        self.p_threshold = p_value_threshold
        self.significant_pairs: List[Dict] = []
        self.distance_matrix: Optional[pd.DataFrame] = None

    def fit(
        self,
        footfall_df: pd.DataFrame,
        temple_col: str = "temple_id",
        date_col: str = "date",
        residual_col: str = "footfall_residual",
        festival_tier_col: str = "festival_tier",
        distance_matrix: Optional[pd.DataFrame] = None,
        min_tier: int = 2,
    ) -> "CrossTempleCorrelationAnalyzer":
        """
        Fit cross-temple correlations on historical data.

        Parameters
        ----------
        footfall_df : long-format DataFrame with temple, date, residual columns
        residual_col : column with model residuals or log-footfall deviations
        distance_matrix : pre-computed pairwise distances
        min_tier : only analyze festival days with tier >= min_tier
        """
        self.distance_matrix = distance_matrix

        # Pivot to wide format: columns = temple_id, rows = date
        festival_mask = footfall_df[festival_tier_col] >= min_tier
        festival_data = footfall_df[festival_mask].copy()

        pivot = festival_data.pivot_table(
            index=date_col, columns=temple_col, values=residual_col, aggfunc="mean"
        )

        temples = list(pivot.columns)
        self.significant_pairs = []

        for i, t1 in enumerate(temples):
            for t2 in temples[i + 1:]:
                # Check distance constraint
                if distance_matrix is not None:
                    dist_rows = distance_matrix[
                        (distance_matrix["temple_1"] == t1) &
                        (distance_matrix["temple_2"] == t2)
                    ]
                    if dist_rows.empty:
                        continue
                    dist = dist_rows["distance_km"].iloc[0]
                    if dist > self.max_distance_km:
                        continue
                else:
                    dist = None

                # Compute correlation on overlapping dates
                common = pivot[[t1, t2]].dropna()
                if len(common) < 10:
                    continue

                r, p_val = stats.pearsonr(common[t1], common[t2])
                if p_val < self.p_threshold:
                    self.significant_pairs.append({
                        "temple_1": t1,
                        "temple_2": t2,
                        "correlation": r,
                        "p_value": p_val,
                        "n_obs": len(common),
                        "distance_km": dist,
                        "relationship": "positive" if r > 0 else "negative",
                    })

        return self

    def get_significant_pairs(self, temple_id: str) -> List[Dict]:
        """Return all significant pairs involving a given temple."""
        return [
            p for p in self.significant_pairs
            if p["temple_1"] == temple_id or p["temple_2"] == temple_id
        ]


# ---------------------------------------------------------------------------
# Cross-Temple Feature Builder
# ---------------------------------------------------------------------------

class CrossTempleFeatureBuilder:
    """
    Adds neighbor-festival features to a per-temple DataFrame.
    """

    def __init__(
        self,
        max_distance_km: float = 150.0,
        max_days_window: int = 14,
    ):
        self.max_distance_km = max_distance_km
        self.max_days_window = max_days_window
        self.correlations: Optional[CrossTempleCorrelationAnalyzer] = None

    def fit(
        self,
        footfall_df: pd.DataFrame,
        distance_matrix: pd.DataFrame,
        **correlation_kwargs,
    ) -> "CrossTempleFeatureBuilder":
        """Fit correlation analyzer."""
        analyzer = CrossTempleCorrelationAnalyzer(self.max_distance_km)
        analyzer.fit(footfall_df, distance_matrix=distance_matrix, **correlation_kwargs)
        self.correlations = analyzer
        self.distance_matrix = distance_matrix
        return self

    def transform(
        self,
        df: pd.DataFrame,
        temple_id: str,
        festival_calendar: pd.DataFrame,
        date_col: str = "date",
        temple_col: str = "temple_id",
        tier_col: str = "festival_tier",
        min_neighbor_tier: int = 2,
    ) -> pd.DataFrame:
        """
        Add cross-temple features for a single temple's feature DataFrame.

        Parameters
        ----------
        df : per-temple feature DataFrame indexed by date
        temple_id : target temple ID
        festival_calendar : long-format DataFrame with (date, temple_id, festival_tier)
                            covering all temples in the system
        min_neighbor_tier : only consider neighbor festivals at this tier or above
        """
        df = df.copy()
        dates = pd.to_datetime(df[date_col] if date_col in df.columns else df.index)

        # Get nearby temples
        if self.distance_matrix is not None:
            nearby = self.distance_matrix[
                (self.distance_matrix["temple_1"] == temple_id) &
                (self.distance_matrix["distance_km"] <= self.max_distance_km)
            ]["temple_2"].tolist()
        else:
            nearby = []

        # Compute neighbor festival proximity features
        circuit_scores = []
        has_major_neighbor = []
        nearest_neighbor_days = []
        nearest_neighbor_tier = []

        for date in dates:
            window_start = date - pd.Timedelta(days=self.max_days_window)
            window_end = date + pd.Timedelta(days=self.max_days_window)

            circuit_score = 0.0
            major_nearby = False
            min_days_away = self.max_days_window + 1
            max_tier_nearby = 0

            for neighbor_id in nearby:
                neighbor_mask = (
                    (festival_calendar[temple_col] == neighbor_id) &
                    (festival_calendar[date_col] >= window_start) &
                    (festival_calendar[date_col] <= window_end) &
                    (festival_calendar[tier_col] >= min_neighbor_tier)
                )
                neighbor_events = festival_calendar[neighbor_mask]

                if not neighbor_events.empty:
                    for _, evt in neighbor_events.iterrows():
                        days_away = abs((evt[date_col] - date).days)
                        tier = int(evt[tier_col])
                        min_days_away = min(min_days_away, days_away)
                        max_tier_nearby = max(max_tier_nearby, tier)

                        # Get correlation weight if available
                        corr_weight = 1.0
                        if self.correlations:
                            for pair in self.correlations.significant_pairs:
                                if (
                                    (pair["temple_1"] == temple_id and pair["temple_2"] == neighbor_id) or
                                    (pair["temple_2"] == temple_id and pair["temple_1"] == neighbor_id)
                                ):
                                    corr_weight = abs(pair["correlation"])
                                    break

                        # Circuit demand: inverse distance in days, weighted by tier and correlation
                        proximity_weight = max(0.1, 1.0 - days_away / (self.max_days_window + 1))
                        circuit_score += tier * proximity_weight * corr_weight

                        if days_away <= 7 and tier >= 3:
                            major_nearby = True

            circuit_scores.append(circuit_score)
            has_major_neighbor.append(int(major_nearby))
            nearest_neighbor_days.append(float(min_days_away) if min_days_away <= self.max_days_window else float(self.max_days_window + 1))
            nearest_neighbor_tier.append(float(max_tier_nearby))

        df["circuit_demand_score"] = circuit_scores
        df["has_major_neighbor_festival"] = has_major_neighbor
        df["nearest_neighbor_festival_days"] = nearest_neighbor_days
        df["nearest_neighbor_festival_tier"] = nearest_neighbor_tier

        return df
