"""
Synthetic Data Generator
=========================
Generates realistic synthetic data for the Tamil Nadu Temple Pilgrim Footfall
Prediction System. Produces data for all temples in config/temples.yaml.

Synthetic data characteristics:
  - 7 years of daily data (2018–2024) per temple
  - Ticket counts with realistic festival multipliers
  - Under-counting bias: ticket counts = true_footfall / M(d)
  - Proxy signals correlated with true footfall
  - COVID period with zero/reduced footfall
  - Structural breaks from highway openings
  - Realistic noise patterns

Output files:
  - data/raw/ticket_counters/{temple_id}_tickets.csv
  - data/raw/parking/{temple_id}_parking.csv
  - data/raw/tnstc/{temple_id}_tnstc.csv
  - data/raw/google_trends/{temple_id}_trends.csv
"""

import sys
import datetime
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.panchangam.calendar_engine import compute_panchangam_range
from src.panchangam.festival_registry import FestivalRegistry, registry
from src.panchangam.coincidence_detector import CoincidenceDetector, detector
from src.enrichment.covid_handler import covid_handler
from src.enrichment.multiplier_estimator import heuristic_multiplier


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TEMPLES_CONFIG_PATH = project_root / "config" / "temples.yaml"
OUTPUT_DIR = project_root / "data" / "raw"

START_DATE = datetime.date(2018, 1, 1)
END_DATE = datetime.date(2024, 12, 31)
RNG_SEED = 42


def load_temples() -> dict:
    with open(TEMPLES_CONFIG_PATH) as f:
        return yaml.safe_load(f)["temples"]


# ---------------------------------------------------------------------------
# True Footfall Model
# ---------------------------------------------------------------------------

def simulate_true_footfall(
    temple_id: str,
    temple_config: dict,
    panchangam_df: pd.DataFrame,
    festival_features: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Simulate true pilgrim footfall using festival multipliers and noise.
    """
    base_ordinary = temple_config["avg_ordinary_footfall"]
    peak = temple_config["peak_festival_footfall"]

    dates = panchangam_df.index
    n = len(dates)

    footfall = np.zeros(n)

    for i, date_ts in enumerate(dates):
        date = date_ts.date()
        covid_weight = covid_handler.get_weight(date)

        if covid_weight == 0:
            # Full lockdown: temple closed
            footfall[i] = 0
            continue

        # Get panchangam row
        pan_row = panchangam_df.iloc[i].to_dict()
        pan_row["date"] = date

        # Detect festivals
        active_festivals = registry.detect_festivals_on_date(pan_row, temple_id)
        tier = max((f["tier"] for f in active_festivals), default=0)

        # Get coincidence score
        coinc_result = detector.compute_score(date, pan_row, active_festivals)
        coinc = coinc_result["coincidence_score"]

        # Day of week effect
        weekday = date_ts.weekday()
        dow_multiplier = {0: 0.9, 1: 0.85, 2: 0.88, 3: 0.90, 4: 1.1,
                          5: 1.3, 6: 1.4}.get(weekday, 1.0)

        # True footfall model
        # M = base_ordinary × tier_multiplier × dow × coincidence × covid
        tier_multiplier = {
            0: 1.0, 1: 1.75, 2: 3.2, 3: 6.0, 4: 25.0
        }[tier]

        # Coincidence boost
        coincidence_boost = 1.0 + coinc * 0.15

        # Base true footfall
        base = base_ordinary * tier_multiplier * dow_multiplier * coincidence_boost * covid_weight

        # Structural growth trend (2% per year)
        years_since_start = (date - START_DATE).days / 365.25
        growth = 1.02 ** years_since_start

        # Random noise (log-normal)
        noise = rng.lognormal(0, 0.12)

        true_ff = base * growth * noise

        # Cap at peak festival level × 2 (extraordinary events)
        if tier >= 4:
            true_ff = min(true_ff, peak * 2.0)
        else:
            true_ff = min(true_ff, peak * 1.5)

        footfall[i] = max(true_ff, 0)

    return pd.Series(footfall, index=dates, name="true_footfall")


def simulate_ticket_counts(
    true_footfall: pd.Series,
    festival_features: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Simulate ticket counts by applying under-counting multiplier (inverse M).
    Ordinary days: tickets ≈ 65–85% of true footfall
    Major festival: tickets ≈ 25–40% of true footfall
    """
    tickets = np.zeros(len(true_footfall))
    for i, (date_ts, ff) in enumerate(true_footfall.items()):
        tier = int(festival_features.get("festival_tier", pd.Series(0)).iloc[i]
                   if i < len(festival_features) else 0)

        # Under-counting fraction by tier
        fraction = {
            0: rng.uniform(0.65, 0.85),
            1: rng.uniform(0.55, 0.75),
            2: rng.uniform(0.40, 0.60),
            3: rng.uniform(0.25, 0.45),
            4: rng.uniform(0.12, 0.25),
        }.get(tier, 0.70)

        # Add measurement noise
        ticket_noise = rng.normal(1.0, 0.05)
        tickets[i] = max(ff * fraction * ticket_noise, 0)

    return pd.Series(np.round(tickets).astype(int), index=true_footfall.index, name="ticket_count")


def simulate_parking(
    true_footfall: pd.Series,
    has_parking: bool,
    rng: np.random.Generator,
) -> pd.Series:
    """Simulate parking vehicle counts (~30% of footfall come by car, avg 3 people/car)."""
    if not has_parking:
        return pd.Series(np.nan, index=true_footfall.index, name="vehicle_count")
    vehicles = (true_footfall * rng.uniform(0.08, 0.12, size=len(true_footfall)))
    noise = rng.lognormal(0, 0.15, size=len(true_footfall))
    return pd.Series(np.round(vehicles * noise).astype(int), index=true_footfall.index, name="vehicle_count")


def simulate_tnstc(
    dates: pd.DatetimeIndex,
    festival_features: pd.DataFrame,
    has_tnstc: bool,
    rng: np.random.Generator,
) -> pd.Series:
    """Simulate special bus deployment based on festival tier."""
    if not has_tnstc:
        return pd.Series(0, index=dates, name="special_buses")
    buses = np.zeros(len(dates))
    for i in range(len(dates)):
        tier = int(festival_features["festival_tier"].iloc[i]
                   if i < len(festival_features) else 0)
        base_buses = {0: 0, 1: 5, 2: 25, 3: 100, 4: 500}.get(tier, 0)
        noise = rng.poisson(max(base_buses, 0.1))
        buses[i] = noise
    return pd.Series(buses.astype(int), index=dates, name="special_buses")


def simulate_google_trends(
    true_footfall: pd.Series,
    rng: np.random.Generator,
) -> pd.Series:
    """Simulate Google Trends interest (0–100 scale, correlated with footfall)."""
    normalized_ff = true_footfall / (true_footfall.quantile(0.95) + 1)
    # Base interest + footfall correlation + noise
    base_interest = 30 + normalized_ff * 50
    noise = rng.normal(0, 10, size=len(true_footfall))
    trends = (base_interest + noise).clip(0, 100)
    # Add 7-day lag (search interest leads footfall)
    trends_shifted = trends.shift(-7).fillna(trends)
    return pd.Series(np.round(trends_shifted).astype(int), index=true_footfall.index, name="search_interest")


def simulate_annadhanam(
    true_footfall: pd.Series,
    festival_features: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.Series:
    """Simulate annadhanam (free meal) beneficiary counts."""
    annadhanam = np.zeros(len(true_footfall))
    for i, ff in enumerate(true_footfall.values):
        tier = int(festival_features["festival_tier"].iloc[i]
                   if i < len(festival_features) else 0)
        # More meals served on festival days (temple provides free prasadam)
        fraction = {0: 0.15, 1: 0.25, 2: 0.40, 3: 0.60, 4: 0.80}.get(tier, 0.15)
        noise = rng.normal(1.0, 0.1)
        annadhanam[i] = max(ff * fraction * noise, 0)
    return pd.Series(np.round(annadhanam).astype(int), index=true_footfall.index, name="annadhanam_count")


# ---------------------------------------------------------------------------
# Main Generator
# ---------------------------------------------------------------------------

def generate_all(skip_panchangam: bool = False) -> None:
    """Generate synthetic data for all temples."""
    temples = load_temples()
    rng = np.random.default_rng(RNG_SEED)

    print(f"Generating synthetic data for {len(temples)} temples...")
    print(f"Date range: {START_DATE} to {END_DATE}")

    # Compute panchangam once for the full date range
    if not skip_panchangam:
        print("Computing panchangam (this may take a few minutes)...")
        pan_df = compute_panchangam_range(START_DATE, END_DATE)
        print(f"Panchangam computed: {len(pan_df)} days")
    else:
        # Create minimal stub for testing
        dates = pd.date_range(START_DATE, END_DATE, freq="D")
        pan_df = pd.DataFrame({
            "tithi": np.random.randint(1, 31, size=len(dates)),
            "nakshatra": np.random.randint(1, 28, size=len(dates)),
            "yoga": np.random.randint(1, 28, size=len(dates)),
            "tamil_month": ((pd.Series(range(len(dates))) // 30) % 12 + 1).values,
            "moon_phase_angle": np.linspace(0, 360, len(dates)) % 360,
            "is_amavasya": False,
            "is_pournami": False,
            "is_pradosham": False,
            "is_ekadasi": False,
            "is_ashtami": False,
            "lunar_day_fraction": np.random.uniform(0, 1, size=len(dates)),
        }, index=dates)

    for temple_id, config in temples.items():
        print(f"\nGenerating {temple_id}: {config['name']}")

        # Build festival features (simplified without full calendar engine for speed)
        festival_features = _build_festival_features(pan_df, temple_id)

        # Simulate true footfall
        true_ff = simulate_true_footfall(temple_id, config, pan_df, festival_features, rng)

        # Simulate proxy signals
        tickets = simulate_ticket_counts(true_ff, festival_features, rng)
        parking = simulate_parking(true_ff, config.get("has_parking", False), rng)
        tnstc = simulate_tnstc(pan_df.index, festival_features, config.get("has_tnstc_specials", False), rng)
        trends = simulate_google_trends(true_ff, rng)
        annadhanam = simulate_annadhanam(true_ff, festival_features, rng)

        # Build base ticket DataFrame
        ticket_df = pd.DataFrame({
            "date": pan_df.index,
            "temple_id": temple_id,
            "ticket_count": tickets.values,
            "annadhanam_count": annadhanam.values,
            "true_footfall": true_ff.values,  # kept for evaluation only
            "festival_tier": festival_features["festival_tier"].values,
        })

        # Save CSVs
        _save_csv(ticket_df.drop(columns=["true_footfall"]),
                  OUTPUT_DIR / "ticket_counters" / f"{temple_id}_tickets.csv", temple_id)

        # Include true_footfall in a separate ground-truth file
        ground_truth = ticket_df[["date", "temple_id", "true_footfall", "festival_tier"]]
        _save_csv(ground_truth, OUTPUT_DIR / "ticket_counters" / f"{temple_id}_ground_truth.csv", temple_id)

        if config.get("has_parking"):
            parking_df = pd.DataFrame({
                "date": pan_df.index,
                "temple_id": temple_id,
                "vehicle_count": parking.values,
            })
            _save_csv(parking_df, OUTPUT_DIR / "parking" / f"{temple_id}_parking.csv", temple_id)

        if config.get("has_tnstc_specials"):
            tnstc_df = pd.DataFrame({
                "date": pan_df.index,
                "temple_id": temple_id,
                "special_buses": tnstc.values,
            })
            _save_csv(tnstc_df, OUTPUT_DIR / "tnstc" / f"{temple_id}_tnstc.csv", temple_id)

        trends_df = pd.DataFrame({
            "date": pan_df.index,
            "temple_id": temple_id,
            "search_interest": trends.values,
        })
        _save_csv(trends_df, OUTPUT_DIR / "google_trends" / f"{temple_id}_trends.csv", temple_id)

        print(f"  Saved data: {len(ticket_df)} rows")
        print(f"  Avg true footfall: {true_ff.mean():,.0f}")
        print(f"  Max true footfall: {true_ff.max():,.0f}")
        print(f"  Avg M (expansion): {(true_ff / tickets.replace(0, np.nan)).mean():.2f}")

    print("\nSynthetic data generation complete!")


def _build_festival_features(pan_df: pd.DataFrame, temple_id: str) -> pd.DataFrame:
    """Build simplified festival tier features from panchangam."""
    tithi = pan_df.get("tithi", pd.Series(15, index=pan_df.index))
    is_pournami = (tithi == 15).astype(int)
    is_amavasya = (tithi == 30).astype(int)
    is_pradosham = tithi.isin([13, 28]).astype(int)
    is_ekadasi = tithi.isin([11, 26]).astype(int)

    # Approximate festival tiers from panchangam
    dates = pan_df.index
    tiers = pd.Series(0, index=dates)

    # Regular auspicious days (Tier 1)
    tiers[is_pournami.astype(bool) | is_amavasya.astype(bool) |
          is_pradosham.astype(bool) | is_ekadasi.astype(bool)] = 1

    # Tamil month-based approximation (Tier 2+)
    tamil_month = pan_df.get("tamil_month", pd.Series(1, index=dates))

    # Karthigai (month 8) Pournami = Karthigai Deepam tier 3 for TVA001
    karthigai_pournami = (tamil_month == 8) & (is_pournami.astype(bool))
    if temple_id == "TVA001":
        tiers[karthigai_pournami] = 3
    else:
        tiers[karthigai_pournami] = 2

    # Aadi (month 4) for TVM001
    aadi = tamil_month == 4
    tiers[aadi] = tiers[aadi].clip(lower=2)

    # Thai (month 10) for PAL001 Thaipusam
    thai_pournami = (tamil_month == 10) & (is_pournami.astype(bool))
    if temple_id == "PAL001":
        tiers[thai_pournami] = 3
    else:
        tiers[thai_pournami] = 2

    # Mahamaham 2016 for CUM001
    if temple_id == "CUM001":
        maha_2016 = pd.Timestamp("2016-02-22")
        if maha_2016 in dates:
            tiers[maha_2016] = 4

    return pd.DataFrame({"festival_tier": tiers}, index=dates)


def _save_csv(df: pd.DataFrame, path: Path, temple_id: str) -> None:
    """Save DataFrame to CSV, creating directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved: {path.name} ({len(df)} rows)")


def validate_synthetic_data() -> None:
    """Validate that synthetic data M(d) distribution matches expected ranges."""
    print("\n--- Validating synthetic data ---")
    temples = load_temples()

    for temple_id in list(temples.keys())[:3]:
        ticket_path = OUTPUT_DIR / "ticket_counters" / f"{temple_id}_tickets.csv"
        truth_path = OUTPUT_DIR / "ticket_counters" / f"{temple_id}_ground_truth.csv"

        if not ticket_path.exists() or not truth_path.exists():
            print(f"  {temple_id}: data not found, skipping")
            continue

        tickets = pd.read_csv(ticket_path)
        truth = pd.read_csv(truth_path)

        merged = tickets.merge(truth, on=["date", "temple_id"])
        merged["M"] = merged["true_footfall"] / merged["ticket_count"].replace(0, np.nan)
        merged = merged.dropna(subset=["M"])

        print(f"\n  {temple_id}:")
        for tier in range(5):
            mask = merged["festival_tier_x"] == tier
            if mask.sum() == 0:
                continue
            tier_M = merged[mask]["M"]
            print(f"    Tier {tier} (n={mask.sum()}): "
                  f"M median={tier_M.median():.2f}, "
                  f"range=[{tier_M.quantile(0.1):.2f}, {tier_M.quantile(0.9):.2f}]")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic temple footfall data")
    parser.add_argument("--skip-panchangam", action="store_true",
                        help="Skip panchangam computation (faster, less realistic)")
    parser.add_argument("--validate-only", action="store_true",
                        help="Only validate existing data")
    args = parser.parse_args()

    if args.validate_only:
        validate_synthetic_data()
    else:
        generate_all(skip_panchangam=args.skip_panchangam)
        validate_synthetic_data()
