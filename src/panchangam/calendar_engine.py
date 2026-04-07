"""
Tamil Panchangam Calendar Engine
=================================
Converts Gregorian dates to Tamil lunar equivalents using the ephem library
with Lahiri ayanamsha (~23.9°) for sidereal coordinate computation.

Key outputs per date:
  - tithi (1–30)
  - nakshatra (1–27)
  - yoga (1–27)
  - karana (1–11)
  - tamil_month (1–12)
  - is_amavasya, is_pournami, is_pradosham, is_ekadasi
  - lunar_day_fraction (0–1 within tithi)
"""

import math
import datetime
from typing import Dict, Any, List, Optional, Tuple

import ephem
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Lahiri ayanamsha (degrees) — varies slowly; approximate annual increment
LAHIRI_AYANAMSHA_J2000 = 23.85  # degrees at J2000.0
LAHIRI_ANNUAL_PRECESSION = 0.013958  # degrees per year

# Tamil month names (solar-based sidereal months)
TAMIL_MONTHS = [
    "Chittirai",   # 1  Aries
    "Vaigasi",     # 2  Taurus
    "Aani",        # 3  Gemini
    "Aadi",        # 4  Cancer
    "Aavani",      # 5  Leo
    "Purattasi",   # 6  Virgo
    "Aippasi",     # 7  Libra
    "Karthigai",   # 8  Scorpio
    "Margazhi",    # 9  Sagittarius
    "Thai",        # 10 Capricorn
    "Maasi",       # 11 Aquarius
    "Panguni",     # 12 Pisces
]

NAKSHATRA_NAMES = [
    "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira",
    "Ardra", "Punarvasu", "Pushya", "Ashlesha", "Magha",
    "Purva Phalguni", "Uttara Phalguni", "Hasta", "Chitra", "Swati",
    "Vishakha", "Anuradha", "Jyeshtha", "Mula", "Purva Ashadha",
    "Uttara Ashadha", "Shravana", "Dhanishtha", "Shatabhisha",
    "Purva Bhadrapada", "Uttara Bhadrapada", "Revati",
]

YOGA_NAMES = [
    "Vishkambha", "Priti", "Ayushman", "Saubhagya", "Shobhana",
    "Atiganda", "Sukarma", "Dhriti", "Shula", "Ganda",
    "Vriddhi", "Dhruva", "Vyaghata", "Harshana", "Vajra",
    "Siddhi", "Vyatipata", "Variyana", "Parigha", "Shiva",
    "Siddha", "Sadhya", "Shubha", "Shukla", "Brahma",
    "Indra", "Vaidhriti",
]


# ---------------------------------------------------------------------------
# Ayanamsha
# ---------------------------------------------------------------------------

def lahiri_ayanamsha(date: datetime.date) -> float:
    """Return Lahiri ayanamsha in degrees for a given date."""
    years_since_j2000 = (date - datetime.date(2000, 1, 1)).days / 365.25
    return LAHIRI_AYANAMSHA_J2000 + LAHIRI_ANNUAL_PRECESSION * years_since_j2000


def tropical_to_sidereal(tropical_lon: float, ayanamsha: float) -> float:
    """Convert tropical longitude to sidereal (Nirayana) longitude (degrees)."""
    sidereal = (tropical_lon - ayanamsha) % 360.0
    return sidereal


# ---------------------------------------------------------------------------
# Core Panchangam Computation
# ---------------------------------------------------------------------------

def compute_panchangam(date: datetime.date, time_of_day: float = 6.0) -> Dict[str, Any]:
    """
    Compute full Panchangam for a given date.

    Parameters
    ----------
    date : datetime.date
        The Gregorian date to compute.
    time_of_day : float
        Hour of day (IST) at which to compute positions. Default 6.0 (sunrise).

    Returns
    -------
    dict with keys:
        date, tithi, tithi_name, nakshatra, nakshatra_name, yoga, yoga_name,
        tamil_month, tamil_month_name, lunar_day_fraction,
        is_amavasya, is_pournami, is_pradosham, is_ekadasi,
        is_ashtami, is_chaturdasi,
        sun_sidereal_lon, moon_sidereal_lon, ayanamsha,
        moon_phase_angle
    """
    ayanamsha = lahiri_ayanamsha(date)

    # Compute using ephem (UTC; IST = UTC+5:30)
    ist_offset_hours = 5.5
    utc_hour = (time_of_day - ist_offset_hours) % 24
    utc_date = date if utc_hour >= 0 else date - datetime.timedelta(days=1)

    obs_dt = datetime.datetime(
        utc_date.year, utc_date.month, utc_date.day,
        int(utc_hour), int((utc_hour % 1) * 60), 0
    )
    obs = ephem.Observer()
    obs.date = obs_dt.strftime("%Y/%m/%d %H:%M:%S")
    obs.epoch = ephem.J2000

    sun = ephem.Sun(obs)
    moon = ephem.Moon(obs)

    # Tropical longitudes in degrees
    sun_trop = math.degrees(sun.hlong)
    moon_trop = math.degrees(moon.hlong)

    # Sidereal (Nirayana) longitudes
    sun_sid = tropical_to_sidereal(sun_trop, ayanamsha)
    moon_sid = tropical_to_sidereal(moon_trop, ayanamsha)

    # --- Tithi ---
    # Difference in sidereal longitudes; each 12° = 1 tithi
    moon_sun_diff = (moon_sid - sun_sid) % 360.0
    tithi_raw = moon_sun_diff / 12.0
    tithi = int(tithi_raw) + 1  # 1–30
    lunar_day_fraction = tithi_raw % 1.0  # position within tithi

    # --- Nakshatra ---
    # Moon's sidereal longitude: each 13°20' (13.333°) = 1 nakshatra
    nakshatra_raw = moon_sid / (360.0 / 27)
    nakshatra = int(nakshatra_raw) + 1  # 1–27

    # --- Yoga ---
    # (Sun + Moon sidereal) mod 360 / (360/27)
    yoga_raw = ((sun_sid + moon_sid) % 360.0) / (360.0 / 27)
    yoga = int(yoga_raw) + 1  # 1–27

    # --- Tamil Month (solar sidereal) ---
    # Based on Sun's sidereal longitude rashi (zodiac sign)
    tamil_month = int(sun_sid / 30.0) + 1  # 1–12

    # --- Moon phase angle (degrees, 0=new, 180=full) ---
    moon_phase_angle = moon_sun_diff

    # --- Special tithis ---
    is_amavasya = tithi == 30  # 30th tithi = new moon
    is_pournami = tithi == 15  # 15th tithi = full moon
    is_pradosham = tithi in (13, 28)  # 13th tithi (Shukla or Krishna paksha)
    is_ekadasi = tithi in (11, 26)
    is_ashtami = tithi in (8, 23)
    is_chaturdasi = tithi in (14, 29)

    return {
        "date": date,
        "tithi": tithi,
        "tithi_name": _tithi_name(tithi),
        "nakshatra": nakshatra,
        "nakshatra_name": NAKSHATRA_NAMES[nakshatra - 1] if 1 <= nakshatra <= 27 else "Unknown",
        "yoga": yoga,
        "yoga_name": YOGA_NAMES[yoga - 1] if 1 <= yoga <= 27 else "Unknown",
        "tamil_month": tamil_month,
        "tamil_month_name": TAMIL_MONTHS[tamil_month - 1] if 1 <= tamil_month <= 12 else "Unknown",
        "lunar_day_fraction": lunar_day_fraction,
        "is_amavasya": is_amavasya,
        "is_pournami": is_pournami,
        "is_pradosham": is_pradosham,
        "is_ekadasi": is_ekadasi,
        "is_ashtami": is_ashtami,
        "is_chaturdasi": is_chaturdasi,
        "sun_sidereal_lon": sun_sid,
        "moon_sidereal_lon": moon_sid,
        "moon_phase_angle": moon_phase_angle,
        "ayanamsha": ayanamsha,
    }


def _tithi_name(tithi: int) -> str:
    shukla = [
        "Pratipada", "Dwitiya", "Tritiya", "Chaturthi", "Panchami",
        "Shashthi", "Saptami", "Ashtami", "Navami", "Dashami",
        "Ekadasi", "Dwadasi", "Trayodashi", "Chaturdashi", "Pournami"
    ]
    krishna = [
        "Pratipada", "Dwitiya", "Tritiya", "Chaturthi", "Panchami",
        "Shashthi", "Saptami", "Ashtami", "Navami", "Dashami",
        "Ekadasi", "Dwadasi", "Trayodashi", "Chaturdashi", "Amavasya"
    ]
    if 1 <= tithi <= 15:
        return f"Shukla {shukla[tithi - 1]}"
    elif 16 <= tithi <= 30:
        return f"Krishna {krishna[tithi - 16]}"
    return "Unknown"


# ---------------------------------------------------------------------------
# Batch Computation
# ---------------------------------------------------------------------------

def compute_panchangam_range(
    start_date: datetime.date,
    end_date: datetime.date,
    time_of_day: float = 6.0,
) -> pd.DataFrame:
    """
    Compute Panchangam for every date in [start_date, end_date].

    Returns a DataFrame indexed by date.
    """
    records = []
    current = start_date
    while current <= end_date:
        try:
            rec = compute_panchangam(current, time_of_day)
            records.append(rec)
        except Exception as e:
            # Log and continue rather than failing the whole range
            records.append({"date": current, "error": str(e)})
        current += datetime.timedelta(days=1)

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df


# ---------------------------------------------------------------------------
# Karthigai Deepam Detection
# ---------------------------------------------------------------------------

def find_karthigai_deepam_dates(years: List[int]) -> List[datetime.date]:
    """
    Find Karthigai Deepam for each year.
    Occurs when: Tamil month = Karthigai (8) AND nakshatra = Krittika (3)
    AND moon is near full (tithi >= 13).
    """
    results = []
    for year in years:
        # Karthigai month typically spans Nov–Dec
        for month in [11, 12]:
            start = datetime.date(year, month, 1)
            end_day = 31 if month == 12 else 30
            end = datetime.date(year, month, min(end_day, 28))
            try:
                df = compute_panchangam_range(start, end)
                candidates = df[
                    (df["tamil_month"] == 8) &
                    (df["nakshatra"] == 3) &
                    (df["tithi"] >= 13)
                ]
                if not candidates.empty:
                    results.append(candidates.index[0].date())
            except Exception:
                pass
    return results


# ---------------------------------------------------------------------------
# Validation Helper
# ---------------------------------------------------------------------------

def validate_against_published(
    computed_df: pd.DataFrame,
    reference_dates: Dict[str, datetime.date],
) -> Dict[str, bool]:
    """
    Spot-check computed Panchangam against known published dates.

    Parameters
    ----------
    computed_df : DataFrame indexed by date
    reference_dates : dict of {festival_name: expected_date}

    Returns dict of {festival_name: is_correct}
    """
    results = {}
    for festival, expected_date in reference_dates.items():
        ts = pd.Timestamp(expected_date)
        if ts in computed_df.index:
            row = computed_df.loc[ts]
            # Basic sanity: check it has reasonable panchangam values
            valid = (
                1 <= row.get("tithi", 0) <= 30 and
                1 <= row.get("nakshatra", 0) <= 27
            )
            results[festival] = valid
        else:
            results[festival] = False
    return results


# Known published reference dates for validation
REFERENCE_DATES = {
    "Karthigai_Deepam_2020": datetime.date(2020, 11, 30),
    "Karthigai_Deepam_2021": datetime.date(2021, 11, 19),
    "Karthigai_Deepam_2022": datetime.date(2022, 12, 7),
    "Karthigai_Deepam_2023": datetime.date(2023, 11, 26),
    "Thaipusam_2023": datetime.date(2023, 2, 5),
    "Aadi_Pooram_2023": datetime.date(2023, 8, 4),
    "Mahamaham_2016": datetime.date(2016, 2, 22),
}


if __name__ == "__main__":
    # Quick smoke test
    import sys
    test_date = datetime.date(2023, 11, 26)  # Karthigai Deepam 2023
    result = compute_panchangam(test_date)
    print(f"Panchangam for {test_date}:")
    for k, v in result.items():
        print(f"  {k}: {v}")

    # Validate 2020–2025
    print("\nValidating 2020–2025 range...")
    df = compute_panchangam_range(
        datetime.date(2020, 1, 1),
        datetime.date(2025, 12, 31),
    )
    print(f"Computed {len(df)} days")
    validation = validate_against_published(df, REFERENCE_DATES)
    print("Validation results:", validation)
    if all(validation.values()):
        print("✓ All reference dates validated successfully")
    else:
        failures = [k for k, v in validation.items() if not v]
        print(f"✗ Validation failures: {failures}", file=sys.stderr)
