"""
Festival Registry
=================
Curated dictionary of Tamil festival definitions with astronomical trigger rules
and temple-specific significance tier overrides.

Each festival entry contains:
  - tier: global significance tier (0–4)
  - trigger_type: how to detect the festival ('tithi', 'nakshatra', 'solar', 'manual')
  - detection parameters
  - duration_days
  - temple_overrides: {temple_id: tier}
"""

import datetime
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Festival Definitions
# ---------------------------------------------------------------------------

FESTIVAL_DEFINITIONS: Dict[str, Dict[str, Any]] = {

    # ── Tier 1: Regular Auspicious (monthly recurring) ──────────────────────

    "Pradosham": {
        "tier": 1,
        "trigger_type": "tithi",
        "tithi_values": [13, 28],
        "duration_days": 1,
        "recurrence": "monthly_twice",
        "description": "13th tithi, Shiva worship day",
        "temple_overrides": {},
    },

    "Ekadasi": {
        "tier": 1,
        "trigger_type": "tithi",
        "tithi_values": [11, 26],
        "duration_days": 1,
        "recurrence": "monthly_twice",
        "description": "11th tithi, Vishnu fasting day",
        "temple_overrides": {},
    },

    "Ashtami": {
        "tier": 1,
        "trigger_type": "tithi",
        "tithi_values": [8, 23],
        "duration_days": 1,
        "recurrence": "monthly_twice",
        "description": "8th tithi",
        "temple_overrides": {},
    },

    "Chaturdasi": {
        "tier": 1,
        "trigger_type": "tithi",
        "tithi_values": [14, 29],
        "duration_days": 1,
        "recurrence": "monthly_twice",
        "description": "14th tithi",
        "temple_overrides": {},
    },

    "Amavasya": {
        "tier": 1,
        "trigger_type": "tithi",
        "tithi_values": [30],
        "duration_days": 1,
        "recurrence": "monthly",
        "description": "New moon day, ancestor worship",
        "temple_overrides": {},
    },

    "Pournami": {
        "tier": 1,
        "trigger_type": "tithi",
        "tithi_values": [15],
        "duration_days": 1,
        "recurrence": "monthly",
        "description": "Full moon day",
        "temple_overrides": {},
    },

    # ── Tier 2: Important (annual) ──────────────────────────────────────────

    "Navaratri": {
        "tier": 2,
        "trigger_type": "solar_month_tithi",
        "solar_month": 6,  # Purattasi
        "start_tithi": 1,  # Shukla Pratipada
        "duration_days": 9,
        "recurrence": "annual",
        "description": "9-night goddess festival",
        "temple_overrides": {
            "TVM001": 3,
        },
    },

    "Skanda_Sashti": {
        "tier": 2,
        "trigger_type": "solar_month_tithi",
        "solar_month": 8,  # Karthigai
        "start_tithi": 1,
        "target_tithi": 6,  # Sashti
        "duration_days": 6,
        "recurrence": "annual",
        "description": "6-day Murugan festival (Skanda Sashti)",
        "temple_overrides": {
            "PAL001": 3,
            "TVA001": 2,
        },
    },

    "Maha_Shivaratri": {
        "tier": 2,
        "trigger_type": "solar_month_tithi",
        "solar_month": 11,  # Maasi
        "start_tithi": 29,  # Chaturdasi Krishna paksha
        "duration_days": 1,
        "recurrence": "annual",
        "description": "Maha Shivaratri, great night of Shiva",
        "temple_overrides": {
            "TVA001": 3,
            "TVM001": 3,
            "CHI001": 3,
        },
    },

    "Aadi_Perukku": {
        "tier": 2,
        "trigger_type": "solar_day",
        "solar_month": 4,  # Aadi
        "solar_day": 18,
        "duration_days": 1,
        "recurrence": "annual",
        "description": "18th day of Aadi, river/water festival",
        "temple_overrides": {
            "RAM001": 3,
        },
    },

    "Vinayaka_Chaturthi": {
        "tier": 2,
        "trigger_type": "solar_month_tithi",
        "solar_month": 5,  # Aavani
        "start_tithi": 4,  # Chaturthi Shukla
        "duration_days": 1,
        "recurrence": "annual",
        "description": "Ganesh Chaturthi",
        "temple_overrides": {},
    },

    "Thai_Amavasai": {
        "tier": 2,
        "trigger_type": "solar_month_tithi",
        "solar_month": 10,  # Thai
        "start_tithi": 30,  # Amavasya
        "duration_days": 1,
        "recurrence": "annual",
        "description": "Thai month new moon, major ancestor worship",
        "temple_overrides": {
            "RAM001": 3,
        },
    },

    # ── Tier 3: Major (annual) ──────────────────────────────────────────────

    "Karthigai_Deepam": {
        "tier": 3,
        "trigger_type": "solar_month_nakshatra_pournami",
        "solar_month": 8,  # Karthigai
        "nakshatra": 3,    # Krittika
        "tithi_range": [13, 15],
        "duration_days": 10,
        "peak_day": 10,
        "recurrence": "annual",
        "description": "Flame lighting festival; beacon visible 30 km",
        "temple_overrides": {
            "TVA001": 3,
            "TVM001": 2,
            "CHI001": 2,
        },
    },

    "Aadi_Pooram": {
        "tier": 3,
        "trigger_type": "solar_month_nakshatra",
        "solar_month": 4,  # Aadi
        "nakshatra": 11,   # Purva Phalguni (Pooram)
        "duration_days": 1,
        "recurrence": "annual",
        "description": "Goddess Meenakshi birthday",
        "temple_overrides": {
            "TVM001": 3,
        },
    },

    "Thaipusam": {
        "tier": 3,
        "trigger_type": "solar_month_nakshatra_pournami",
        "solar_month": 10,  # Thai
        "nakshatra": 8,     # Pushya
        "tithi_range": [13, 15],
        "duration_days": 1,
        "recurrence": "annual",
        "description": "Kavadi festival, Murugan worship",
        "temple_overrides": {
            "PAL001": 3,
        },
    },

    "Panguni_Uthiram": {
        "tier": 3,
        "trigger_type": "solar_month_nakshatra",
        "solar_month": 12,  # Panguni
        "nakshatra": 26,    # Uttara Bhadrapada (Uthiram = Uttara Phalguni = 12)
        "duration_days": 1,
        "recurrence": "annual",
        "description": "Panguni month Uthiram star day",
        "temple_overrides": {
            "TVM001": 3,
            "RAM001": 3,
        },
    },

    "Brahmotsavam_Madurai": {
        "tier": 3,
        "trigger_type": "solar_month_range",
        "solar_month": 1,  # Chittirai
        "solar_day_start": 1,
        "duration_days": 12,
        "recurrence": "annual",
        "description": "Chittirai Brahmotsavam (Madurai Meenakshi)",
        "temple_overrides": {
            "TVM001": 3,
        },
    },

    # ── Tier 4: Extraordinary (rare) ───────────────────────────────────────

    "Mahamaham": {
        "tier": 4,
        "trigger_type": "manual",
        "known_dates": [
            datetime.date(2004, 2, 7),
            datetime.date(2016, 2, 22),
            datetime.date(2028, 2, 18),  # predicted
        ],
        "duration_days": 1,
        "recurrence": "12_year",
        "description": "12-year Jupiter conjunction, Kumbakonam tank festival",
        "astronomical_condition": "Jupiter in Leo + Sun in Aquarius + Moon in Leo",
        "temple_overrides": {
            "CUM001": 4,
        },
    },

    "Kumbhabhishekam": {
        "tier": 4,
        "trigger_type": "manual",
        "known_dates": [],  # populated from temple-specific records
        "duration_days": 1,
        "recurrence": "irregular",
        "description": "Temple reconsecration ceremony (once per major renovation cycle)",
        "temple_overrides": {},
    },
}


# ---------------------------------------------------------------------------
# Tier Multiplier Lookup
# ---------------------------------------------------------------------------

TIER_MULTIPLIER_RANGES = {
    0: (1.0, 1.0),
    1: (1.5, 2.0),
    2: (2.5, 4.0),
    3: (5.0, 8.0),
    4: (15.0, 50.0),
}

TIER_MULTIPLIER_MIDPOINT = {
    tier: (lo + hi) / 2
    for tier, (lo, hi) in TIER_MULTIPLIER_RANGES.items()
}


# ---------------------------------------------------------------------------
# Festival Registry Class
# ---------------------------------------------------------------------------

class FestivalRegistry:
    """
    Manages festival definitions and provides per-temple tier lookups.
    """

    def __init__(self, definitions: Dict[str, Dict] = None):
        self.definitions = definitions or FESTIVAL_DEFINITIONS

    def get_tier(self, festival_name: str, temple_id: Optional[str] = None) -> int:
        """Return significance tier, applying temple-specific override if present."""
        defn = self.definitions.get(festival_name)
        if defn is None:
            return 0
        base_tier = defn["tier"]
        if temple_id and temple_id in defn.get("temple_overrides", {}):
            return defn["temple_overrides"][temple_id]
        return base_tier

    def get_multiplier_midpoint(self, festival_name: str, temple_id: Optional[str] = None) -> float:
        tier = self.get_tier(festival_name, temple_id)
        return TIER_MULTIPLIER_MIDPOINT.get(tier, 1.0)

    def festivals_by_trigger_type(self, trigger_type: str) -> Dict[str, Dict]:
        return {
            name: defn
            for name, defn in self.definitions.items()
            if defn["trigger_type"] == trigger_type
        }

    def tithi_festivals(self) -> Dict[str, List[int]]:
        """Return {festival_name: [tithi_values]} for tithi-triggered festivals."""
        result = {}
        for name, defn in self.definitions.items():
            if defn["trigger_type"] == "tithi":
                result[name] = defn["tithi_values"]
        return result

    def manual_festivals(self) -> Dict[str, List[datetime.date]]:
        """Return {festival_name: [dates]} for manually specified extraordinary events."""
        result = {}
        for name, defn in self.definitions.items():
            if defn["trigger_type"] == "manual":
                result[name] = defn.get("known_dates", [])
        return result

    def all_festival_names(self) -> List[str]:
        return list(self.definitions.keys())

    def detect_festivals_on_date(
        self,
        panchangam_row: Dict[str, Any],
        temple_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Given a computed panchangam dict for one date, return list of active festivals.

        Parameters
        ----------
        panchangam_row : dict
            Output from calendar_engine.compute_panchangam()
        temple_id : str or None
            Temple ID for tier override lookup

        Returns
        -------
        list of dicts: [{name, tier, duration_days, is_peak_day, multiplier_midpoint}, ...]
        """
        date = panchangam_row["date"]
        tithi = panchangam_row.get("tithi", 0)
        nakshatra = panchangam_row.get("nakshatra", 0)
        tamil_month = panchangam_row.get("tamil_month", 0)
        active = []

        for festival_name, defn in self.definitions.items():
            trigger = defn["trigger_type"]

            matched = False
            is_peak = False

            if trigger == "tithi":
                matched = tithi in defn.get("tithi_values", [])
                is_peak = matched

            elif trigger == "solar_month_tithi":
                matched = (
                    tamil_month == defn.get("solar_month") and
                    tithi in [defn.get("start_tithi"), defn.get("target_tithi", defn.get("start_tithi"))]
                )
                is_peak = matched

            elif trigger == "solar_month_nakshatra":
                matched = (
                    tamil_month == defn.get("solar_month") and
                    nakshatra == defn.get("nakshatra")
                )
                is_peak = matched

            elif trigger == "solar_month_nakshatra_pournami":
                tithi_range = defn.get("tithi_range", [15, 15])
                matched = (
                    tamil_month == defn.get("solar_month") and
                    nakshatra == defn.get("nakshatra") and
                    tithi_range[0] <= tithi <= tithi_range[1]
                )
                is_peak = matched and tithi == 15

            elif trigger == "solar_day":
                # solar_day within tamil_month requires sun degree offset check
                # Approximated: sun sidereal lon within month * 30 + day * 1
                sun_lon = panchangam_row.get("sun_sidereal_lon", 0)
                month_start_lon = (defn.get("solar_month", 1) - 1) * 30
                solar_day_approx = int(sun_lon - month_start_lon) + 1
                matched = (
                    tamil_month == defn.get("solar_month") and
                    solar_day_approx == defn.get("solar_day")
                )
                is_peak = matched

            elif trigger == "solar_month_range":
                sun_lon = panchangam_row.get("sun_sidereal_lon", 0)
                month_start_lon = (defn.get("solar_month", 1) - 1) * 30
                solar_day_approx = int(sun_lon - month_start_lon) + 1
                day_start = defn.get("solar_day_start", 1)
                day_end = day_start + defn.get("duration_days", 1) - 1
                matched = (
                    tamil_month == defn.get("solar_month") and
                    day_start <= solar_day_approx <= day_end
                )
                is_peak = matched and solar_day_approx == day_start

            elif trigger == "manual":
                known = [d for d in defn.get("known_dates", []) if isinstance(d, datetime.date)]
                matched = any(d == date for d in known)
                is_peak = matched

            if matched:
                tier = self.get_tier(festival_name, temple_id)
                active.append({
                    "festival_name": festival_name,
                    "tier": tier,
                    "duration_days": defn.get("duration_days", 1),
                    "is_peak_day": is_peak,
                    "multiplier_midpoint": TIER_MULTIPLIER_MIDPOINT.get(tier, 1.0),
                })

        return active

    def highest_tier_on_date(
        self,
        panchangam_row: Dict[str, Any],
        temple_id: Optional[str] = None,
    ) -> int:
        """Return the highest festival tier active on this date for this temple."""
        festivals = self.detect_festivals_on_date(panchangam_row, temple_id)
        if not festivals:
            return 0
        return max(f["tier"] for f in festivals)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

registry = FestivalRegistry()


if __name__ == "__main__":
    # Smoke test
    from src.panchangam.calendar_engine import compute_panchangam
    import datetime

    test_cases = [
        (datetime.date(2023, 11, 26), "TVA001", "Karthigai Deepam"),
        (datetime.date(2023, 2, 5), "PAL001", "Thaipusam"),
        (datetime.date(2016, 2, 22), "CUM001", "Mahamaham"),
        (datetime.date(2023, 8, 4), "TVM001", "Aadi Pooram"),
    ]
    for date, temple, expected in test_cases:
        row = compute_panchangam(date)
        festivals = registry.detect_festivals_on_date(row, temple)
        tier = registry.highest_tier_on_date(row, temple)
        names = [f["festival_name"] for f in festivals]
        print(f"{date} @ {temple}: tier={tier}, festivals={names}")
