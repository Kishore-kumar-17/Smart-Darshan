"""
Panchangam Feature Builder
===========================
Converts raw panchangam outputs into numeric ML features per (temple, date).

Output columns per (temple_id, date):
  - festival_tier               : highest tier active (0–4)
  - festival_count              : number of active festivals
  - days_to_nearest_festival    : signed days to nearest Tier-2+ event
  - days_since_last_festival    : days since last Tier-2+ event
  - festival_day_index          : day within festival (1 for first day, etc.)
  - festival_day_fraction       : fraction through festival (0–1)
  - is_festival_peak_day        : bool
  - coincidence_score           : additive coincidence score
  - auspiciousness_score        : tithi × nakshatra lookup (0–1)
  - moon_phase_angle            : degrees (0=new, 180=full)
  - tithi                       : 1–30
  - nakshatra                   : 1–27
  - tamil_month                 : 1–12
  - is_amavasya, is_pournami, is_pradosham, is_ekadasi (booleans as int)
"""

import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.panchangam.calendar_engine import compute_panchangam_range
from src.panchangam.festival_registry import FestivalRegistry, registry as _default_registry
from src.panchangam.coincidence_detector import CoincidenceDetector, detector as _default_detector


# ---------------------------------------------------------------------------
# Auspiciousness Score Table
# ---------------------------------------------------------------------------
# Tithi auspiciousness (1–30): based on classical Tamil/Sanskrit texts
TITHI_AUSPICIOUSNESS = {
    1: 0.7, 2: 0.6, 3: 0.8, 4: 0.5, 5: 0.7,
    6: 0.6, 7: 0.8, 8: 0.5, 9: 0.6, 10: 0.7,
    11: 0.9, 12: 0.8, 13: 0.6, 14: 0.5, 15: 1.0,  # Pournami = 1.0
    16: 0.7, 17: 0.6, 18: 0.5, 19: 0.4, 20: 0.6,
    21: 0.7, 22: 0.6, 23: 0.5, 24: 0.7, 25: 0.6,
    26: 0.9, 27: 0.5, 28: 0.6, 29: 0.4, 30: 0.8,  # Amavasya = 0.8 (ancestor)
}

# Nakshatra auspiciousness (1–27)
NAKSHATRA_AUSPICIOUSNESS = {
    1: 0.8,  2: 0.5,  3: 0.9,  4: 0.9,  5: 0.7,
    6: 0.4,  7: 0.9,  8: 0.9,  9: 0.5, 10: 0.9,
    11: 0.9, 12: 0.9, 13: 0.8, 14: 0.7, 15: 0.7,
    16: 0.7, 17: 0.8, 18: 0.5, 19: 0.4, 20: 0.7,
    21: 0.8, 22: 0.9, 23: 0.6, 24: 0.5, 25: 0.6,
    26: 0.8, 27: 0.9,
}


def auspiciousness_score(tithi: int, nakshatra: int) -> float:
    """Combined auspiciousness: geometric mean of tithi and nakshatra scores."""
    t_score = TITHI_AUSPICIOUSNESS.get(tithi, 0.5)
    n_score = NAKSHATRA_AUSPICIOUSNESS.get(nakshatra, 0.5)
    return float(np.sqrt(t_score * n_score))


# ---------------------------------------------------------------------------
# Feature Builder
# ---------------------------------------------------------------------------

class PanchangamFeatureBuilder:
    """
    Builds ML feature vectors from panchangam data per (temple, date).
    """

    def __init__(
        self,
        registry: FestivalRegistry = None,
        detector: CoincidenceDetector = None,
        min_tier_for_proximity: int = 2,
    ):
        self.registry = registry or _default_registry
        self.detector = detector or _default_detector
        self.min_tier_for_proximity = min_tier_for_proximity

    def build_features_for_date(
        self,
        date: datetime.date,
        panchangam_row: Dict,
        temple_id: Optional[str] = None,
        nearby_festival_dates: Optional[List[datetime.date]] = None,
    ) -> Dict[str, float]:
        """Build feature dict for a single (temple, date)."""
        # Festival detection
        active_festivals = self.registry.detect_festivals_on_date(panchangam_row, temple_id)
        highest_tier = max((f["tier"] for f in active_festivals), default=0)
        festival_count = len(active_festivals)
        is_peak = any(f["is_peak_day"] for f in active_festivals)

        # Festival day index / fraction
        festival_day_index = 0
        festival_day_fraction = 0.0
        if active_festivals:
            # Use longest-duration festival for day index
            longest = max(active_festivals, key=lambda f: f["duration_days"])
            # Approximate: assume current date is within the festival window
            festival_day_index = 1  # simplified; extended by batch builder
            festival_day_fraction = festival_day_index / max(longest["duration_days"], 1)

        # Coincidence score
        coincidence_result = self.detector.compute_score(date, panchangam_row, active_festivals)
        coinc_score = coincidence_result["coincidence_score"]

        # Auspiciousness
        tithi = panchangam_row.get("tithi", 15)
        nakshatra = panchangam_row.get("nakshatra", 1)
        ausp_score = auspiciousness_score(tithi, nakshatra)

        feats = {
            "festival_tier": float(highest_tier),
            "festival_count": float(festival_count),
            "festival_day_index": float(festival_day_index),
            "festival_day_fraction": float(festival_day_fraction),
            "is_festival_peak_day": float(int(is_peak)),
            "coincidence_score": float(coinc_score),
            "auspiciousness_score": float(ausp_score),
            "moon_phase_angle": float(panchangam_row.get("moon_phase_angle", 0)),
            "tithi": float(tithi),
            "nakshatra": float(nakshatra),
            "yoga": float(panchangam_row.get("yoga", 1)),
            "tamil_month": float(panchangam_row.get("tamil_month", 1)),
            "is_amavasya": float(int(panchangam_row.get("is_amavasya", False))),
            "is_pournami": float(int(panchangam_row.get("is_pournami", False))),
            "is_pradosham": float(int(panchangam_row.get("is_pradosham", False))),
            "is_ekadasi": float(int(panchangam_row.get("is_ekadasi", False))),
            "is_ashtami": float(int(panchangam_row.get("is_ashtami", False))),
            "lunar_day_fraction": float(panchangam_row.get("lunar_day_fraction", 0)),
            # Proximity features — filled in by batch builder
            "days_to_nearest_festival": 0.0,
            "days_since_last_festival": 0.0,
        }

        return feats

    def build_features_dataframe(
        self,
        start_date: datetime.date,
        end_date: datetime.date,
        temple_id: Optional[str] = None,
        time_of_day: float = 6.0,
    ) -> pd.DataFrame:
        """
        Build the full feature DataFrame for a date range and temple.

        Returns DataFrame indexed by date with all panchangam feature columns.
        """
        # Compute raw panchangam
        pan_df = compute_panchangam_range(start_date, end_date, time_of_day)

        # For proximity, first pass to identify major festival dates
        festival_dates_by_tier: Dict[int, List[pd.Timestamp]] = {
            t: [] for t in range(1, 5)
        }

        # First pass: detect festivals on each date
        rows = []
        for date_ts, pan_row in pan_df.iterrows():
            date = date_ts.date()
            row_dict = pan_row.to_dict()
            row_dict["date"] = date
            active = self.registry.detect_festivals_on_date(row_dict, temple_id)
            tier = max((f["tier"] for f in active), default=0)
            if tier >= self.min_tier_for_proximity:
                festival_dates_by_tier[tier].append(date_ts)
            rows.append((date_ts, row_dict, active))

        all_major_dates = sorted(
            d for tier_dates in festival_dates_by_tier.values() for d in tier_dates
        )

        # Second pass: compute all features + proximity
        records = []
        for date_ts, row_dict, active in rows:
            feats = self.build_features_for_date(
                row_dict["date"], row_dict, temple_id
            )

            # Days to nearest Tier-2+ festival
            if all_major_dates:
                diffs = [(d - date_ts).days for d in all_major_dates]
                future = [d for d in diffs if d >= 0]
                past = [d for d in diffs if d < 0]
                days_to_next = min(future) if future else 999
                days_since_last = abs(max(past)) if past else 999
                feats["days_to_nearest_festival"] = float(min(days_to_next, days_since_last))
                feats["days_to_next_festival"] = float(days_to_next)
                feats["days_since_last_festival"] = float(days_since_last)
            else:
                feats["days_to_nearest_festival"] = 999.0
                feats["days_to_next_festival"] = 999.0
                feats["days_since_last_festival"] = 999.0

            # Festival day index (days since festival start)
            active_festivals = self.registry.detect_festivals_on_date(row_dict, temple_id)
            if active_festivals:
                longest = max(active_festivals, key=lambda f: f["duration_days"])
                dur = longest["duration_days"]
                # Find earliest date this festival was active (look back dur days)
                festival_start_offset = 0
                for back in range(1, dur):
                    look_ts = date_ts - pd.Timedelta(days=back)
                    if look_ts in pan_df.index:
                        look_row = pan_df.loc[look_ts].to_dict()
                        look_row["date"] = look_ts.date()
                        look_active = self.registry.detect_festivals_on_date(look_row, temple_id)
                        if any(f["festival_name"] == longest["festival_name"] for f in look_active):
                            festival_start_offset += 1
                        else:
                            break
                feats["festival_day_index"] = float(festival_start_offset + 1)
                feats["festival_day_fraction"] = float((festival_start_offset + 1) / dur)

            feats["date"] = date_ts
            feats["temple_id"] = temple_id or ""
            records.append(feats)

        result_df = pd.DataFrame(records).set_index("date")
        return result_df


# ---------------------------------------------------------------------------
# Multi-temple batch builder
# ---------------------------------------------------------------------------

def build_features_all_temples(
    start_date: datetime.date,
    end_date: datetime.date,
    temple_ids: List[str],
    time_of_day: float = 6.0,
) -> pd.DataFrame:
    """
    Build features for multiple temples over a date range.
    Returns a long-format DataFrame with columns (temple_id, date, features...).
    """
    builder = PanchangamFeatureBuilder()
    all_dfs = []
    for tid in temple_ids:
        df = builder.build_features_dataframe(start_date, end_date, tid, time_of_day)
        df["temple_id"] = tid
        all_dfs.append(df)
    combined = pd.concat(all_dfs)
    return combined.reset_index()


if __name__ == "__main__":
    builder = PanchangamFeatureBuilder()
    df = builder.build_features_dataframe(
        datetime.date(2023, 11, 20),
        datetime.date(2023, 11, 30),
        temple_id="TVA001",
    )
    print(df[["festival_tier", "coincidence_score", "auspiciousness_score",
              "days_to_nearest_festival", "is_pournami"]].to_string())
