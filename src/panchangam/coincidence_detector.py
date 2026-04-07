"""
Coincidence Detector
====================
Computes an additive coincidence score reflecting how multiple auspicious factors
overlap on a single date. Higher scores predict disproportionate footfall surges
beyond what any single festival would predict alone.

Scoring rules (additive):
  +2  Sunday
  +1  Saturday
  +1  School holiday (Tamil Nadu academic calendar)
  +2  Two or more Tier-3+ festivals coincide
  +1  Amavasya OR Pournami on a named annual festival
  +2  Three-day weekend (bridge holiday)
  +1  Tamil Nadu state government holiday
"""

import datetime
from typing import Dict, List, Optional, Any

import pandas as pd


# ---------------------------------------------------------------------------
# Tamil Nadu School Holiday Calendar
# ---------------------------------------------------------------------------

# Key school holiday periods (approximate; updated annually in practice)
# Format: (month_start, day_start, month_end, day_end) each year
SCHOOL_HOLIDAY_PERIODS = [
    # Summer vacation
    (4, 15, 6, 1),
    # Pongal / Sankaranti week
    (1, 13, 1, 17),
    # Diwali week (approximate)
    (10, 20, 10, 27),
    # Christmas / New Year
    (12, 25, 1, 2),
]

# Tamil Nadu government holidays (month, day) — fixed-date holidays
GOVERNMENT_FIXED_HOLIDAYS = {
    (1, 1): "New Year",
    (1, 14): "Pongal / Bhogi",
    (1, 15): "Thai Pongal",
    (1, 16): "Mattu Pongal",
    (1, 26): "Republic Day",
    (4, 14): "Tamil New Year / Ambedkar Jayanti",
    (5, 1): "Labour Day",
    (8, 15): "Independence Day",
    (10, 2): "Gandhi Jayanti",
    (12, 25): "Christmas",
}


def is_school_holiday(date: datetime.date) -> bool:
    """Return True if date falls within a Tamil Nadu school holiday period."""
    for m_start, d_start, m_end, d_end in SCHOOL_HOLIDAY_PERIODS:
        # Handle cross-year periods (e.g., Dec 25 – Jan 2)
        start = datetime.date(date.year, m_start, d_start)
        if m_end < m_start:
            end = datetime.date(date.year + 1, m_end, d_end)
        else:
            end = datetime.date(date.year, m_end, d_end)
        if start <= date <= end:
            return True
    return False


def is_government_holiday(date: datetime.date) -> bool:
    """Return True if date is a Tamil Nadu government holiday."""
    return (date.month, date.day) in GOVERNMENT_FIXED_HOLIDAYS


def is_three_day_weekend(date: datetime.date) -> bool:
    """
    Return True if date is part of a three-day weekend.
    This occurs when Friday or Monday is also a public/government holiday.
    """
    weekday = date.weekday()  # 0=Mon, 6=Sun
    if weekday == 5:  # Saturday
        # Check if Monday is holiday → True
        monday = date + datetime.timedelta(days=2)
        return is_government_holiday(monday)
    if weekday == 6:  # Sunday
        # Check if Friday is holiday or Monday is holiday
        friday = date - datetime.timedelta(days=2)
        monday = date + datetime.timedelta(days=1)
        return is_government_holiday(friday) or is_government_holiday(monday)
    if weekday == 4:  # Friday
        # Check if Monday is also holiday (not typical)
        sunday = date + datetime.timedelta(days=2)
        saturday = date + datetime.timedelta(days=1)
        return True  # Friday holiday alone creates 3-day weekend
    return False


# ---------------------------------------------------------------------------
# Core Coincidence Scorer
# ---------------------------------------------------------------------------

class CoincidenceDetector:
    """
    Computes additive coincidence score for a given date and temple.
    """

    def __init__(self, scoring_rules: Optional[Dict[str, int]] = None):
        self.rules = scoring_rules or {
            "sunday": 2,
            "saturday": 1,
            "school_holiday": 1,
            "two_tier3_coincide": 2,
            "amavasya_on_named_festival": 1,
            "pournami_on_named_festival": 1,
            "three_day_weekend": 2,
            "government_holiday": 1,
        }

    def compute_score(
        self,
        date: datetime.date,
        panchangam_row: Dict[str, Any],
        active_festivals: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compute coincidence score and component breakdown.

        Parameters
        ----------
        date : datetime.date
        panchangam_row : dict from calendar_engine.compute_panchangam()
        active_festivals : list of festival dicts from FestivalRegistry.detect_festivals_on_date()

        Returns
        -------
        dict with:
            coincidence_score: int (sum of all active bonuses)
            components: dict of {rule: points_added}
            is_extraordinary_coincidence: bool (score >= 4)
        """
        components: Dict[str, int] = {}
        score = 0

        weekday = date.weekday()  # 0=Mon, 6=Sun

        # Sunday
        if weekday == 6:
            components["sunday"] = self.rules["sunday"]
            score += self.rules["sunday"]

        # Saturday
        elif weekday == 5:
            components["saturday"] = self.rules["saturday"]
            score += self.rules["saturday"]

        # School holiday (non-weekend)
        if is_school_holiday(date):
            components["school_holiday"] = self.rules["school_holiday"]
            score += self.rules["school_holiday"]

        # Government holiday
        if is_government_holiday(date):
            components["government_holiday"] = self.rules["government_holiday"]
            score += self.rules["government_holiday"]

        # Three-day weekend
        if is_three_day_weekend(date):
            components["three_day_weekend"] = self.rules["three_day_weekend"]
            score += self.rules["three_day_weekend"]

        # Two or more Tier-3+ festivals coincide
        tier3_plus = [f for f in active_festivals if f["tier"] >= 3]
        if len(tier3_plus) >= 2:
            components["two_tier3_coincide"] = self.rules["two_tier3_coincide"]
            score += self.rules["two_tier3_coincide"]

        # Amavasya or Pournami on a named annual festival
        named_annual = [
            f for f in active_festivals
            if f["festival_name"] not in ("Amavasya", "Pournami", "Pradosham",
                                          "Ekadasi", "Ashtami", "Chaturdasi")
        ]
        if named_annual:
            if panchangam_row.get("is_amavasya"):
                components["amavasya_on_named_festival"] = self.rules["amavasya_on_named_festival"]
                score += self.rules["amavasya_on_named_festival"]
            elif panchangam_row.get("is_pournami"):
                components["pournami_on_named_festival"] = self.rules["pournami_on_named_festival"]
                score += self.rules["pournami_on_named_festival"]

        return {
            "coincidence_score": score,
            "components": components,
            "is_extraordinary_coincidence": score >= 4,
        }

    def compute_score_simple(
        self,
        date: datetime.date,
        panchangam_row: Dict[str, Any],
        active_festivals: List[Dict[str, Any]],
    ) -> int:
        """Return just the integer coincidence score."""
        return self.compute_score(date, panchangam_row, active_festivals)["coincidence_score"]


# ---------------------------------------------------------------------------
# Batch Computation
# ---------------------------------------------------------------------------

def compute_coincidence_series(
    panchangam_df: pd.DataFrame,
    festival_df: pd.DataFrame,
    temple_id: Optional[str] = None,
) -> pd.Series:
    """
    Compute coincidence score for each date in panchangam_df.

    Parameters
    ----------
    panchangam_df : DataFrame indexed by date, output of compute_panchangam_range()
    festival_df : DataFrame indexed by date with columns 'active_festivals' (list of dicts)
                  or 'festival_tier' (int)
    temple_id : str or None

    Returns
    -------
    pd.Series indexed by date, values = coincidence score
    """
    detector = CoincidenceDetector()
    scores = {}

    for date_ts, row in panchangam_df.iterrows():
        date = date_ts.date() if hasattr(date_ts, "date") else date_ts
        pan_row = row.to_dict()
        pan_row["date"] = date

        # Get active festivals for this date
        if "active_festivals" in festival_df.columns:
            try:
                festivals = festival_df.loc[date_ts, "active_festivals"]
                if not isinstance(festivals, list):
                    festivals = []
            except KeyError:
                festivals = []
        else:
            # Fall back to tier-based approximation
            try:
                tier = int(festival_df.loc[date_ts, "festival_tier"])
            except (KeyError, TypeError):
                tier = 0
            festivals = [{"festival_name": "inferred", "tier": tier}] if tier > 0 else []

        result = detector.compute_score(date, pan_row, festivals)
        scores[date_ts] = result["coincidence_score"]

    return pd.Series(scores, name="coincidence_score")


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

detector = CoincidenceDetector()


if __name__ == "__main__":
    # Smoke test: Karthigai Deepam 2023 on a Monday
    import sys
    test_date = datetime.date(2023, 11, 26)  # Monday
    pan_row = {
        "date": test_date,
        "tithi": 15,
        "is_amavasya": False,
        "is_pournami": True,
        "nakshatra": 3,
        "tamil_month": 8,
    }
    festivals = [{"festival_name": "Karthigai_Deepam", "tier": 3}]
    result = detector.compute_score(test_date, pan_row, festivals)
    print(f"Score for Karthigai Deepam 2023: {result}")
    assert result["coincidence_score"] >= 1, "Pournami bonus expected"

    # Sunday + Karthigai Deepam
    test_date2 = datetime.date(2023, 11, 26) + datetime.timedelta(days=6)  # next Sunday
    result2 = detector.compute_score(test_date2, pan_row, festivals)
    print(f"Score for Sunday + Karthigai window: {result2}")
    print("Coincidence detector OK")
