"""
Evaluation Metrics
===================
Computes MAPE by day type and interval coverage metrics.

Primary metric: MAPE (Mean Absolute Percentage Error) stratified by day type
Secondary metric: Empirical interval coverage (target 80%)
Operational metric: Procurement simulation cost
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# MAPE Targets
# ---------------------------------------------------------------------------

MAPE_TARGETS = {
    "ordinary": 0.15,         # 15%
    "major_festival": 0.25,   # 25%
    "extraordinary": 0.40,    # 40%
}


# ---------------------------------------------------------------------------
# Day-Type Classification (matches conformal module)
# ---------------------------------------------------------------------------

def classify_day_type_by_tier(festival_tier: int) -> str:
    if festival_tier >= 4:
        return "extraordinary"
    elif festival_tier >= 2:
        return "major_festival"
    else:
        return "ordinary"


# ---------------------------------------------------------------------------
# Core Metrics
# ---------------------------------------------------------------------------

def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Mean Absolute Percentage Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > epsilon
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-6) -> float:
    """Symmetric MAPE (more robust to near-zero values)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
    return float(np.mean(np.abs(y_true - y_pred) / denominator))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def compute_mape_by_day_type(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    festival_tiers: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute MAPE separately for ordinary / major_festival / extraordinary days.

    Returns dict with keys:
      mape_ordinary, mape_major_festival, mape_extraordinary,
      mape_overall, n_ordinary, n_major_festival, n_extraordinary
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    result = {
        "mape_overall": mape(y_true, y_pred),
        "mape_ordinary": np.nan,
        "mape_major_festival": np.nan,
        "mape_extraordinary": np.nan,
        "n_ordinary": 0,
        "n_major_festival": 0,
        "n_extraordinary": 0,
        "rmse_overall": rmse(y_true, y_pred),
    }

    if festival_tiers is None:
        return result

    tiers = np.asarray(festival_tiers, dtype=int)

    for day_type, (tier_lo, tier_hi) in [
        ("ordinary", (0, 1)),
        ("major_festival", (2, 3)),
        ("extraordinary", (4, 99)),
    ]:
        mask = (tiers >= tier_lo) & (tiers <= tier_hi)
        n = mask.sum()
        result[f"n_{day_type}"] = int(n)
        if n > 0:
            result[f"mape_{day_type}"] = mape(y_true[mask], y_pred[mask])

    return result


def compute_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    festival_tiers: Optional[np.ndarray] = None,
) -> Dict[str, Dict]:
    """
    Compute empirical interval coverage per stratum.

    Returns dict {stratum: {coverage, n, target, passed}}
    """
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    covered = (y_true >= lower) & (y_true <= upper)

    strata = {
        "overall": (np.ones(len(y_true), dtype=bool), 0.80),
    }

    if festival_tiers is not None:
        tiers = np.asarray(festival_tiers, dtype=int)
        strata["ordinary"] = ((tiers <= 1), 0.80)
        strata["major_festival"] = ((tiers >= 2) & (tiers <= 3), 0.80)
        strata["extraordinary"] = ((tiers >= 4), 0.80)

    results = {}
    for stratum, (mask, target) in strata.items():
        n = int(mask.sum())
        if n == 0:
            results[stratum] = {"n": 0, "coverage": None, "target": target, "passed": None}
            continue
        cov = float(covered[mask].mean())
        results[stratum] = {
            "n": n,
            "coverage": round(cov, 4),
            "target": target,
            "passed": cov >= target,
            "gap": round(cov - target, 4),
        }
    return results


# ---------------------------------------------------------------------------
# Operational Simulation Metrics
# ---------------------------------------------------------------------------

def procurement_simulation(
    y_true: np.ndarray,
    y_upper: np.ndarray,
    unit_waste_cost: float = 1.0,
    unit_shortage_cost: float = 2.0,
    capacity_unit: float = 1.0,
) -> Dict[str, float]:
    """
    Simulate prasadam procurement decisions based on upper bound prediction.

    Assumes: order = y_upper (maximum procurement estimate)
    - Waste: max(order - y_true, 0) × unit_waste_cost
    - Shortage: max(y_true - order, 0) × unit_shortage_cost

    Parameters
    ----------
    unit_shortage_cost : penalty factor for shortfall (> waste cost;
                         devotee dissatisfaction > overspend)
    """
    y_true = np.asarray(y_true, dtype=float)
    order = np.asarray(y_upper, dtype=float)

    waste = np.maximum(order - y_true, 0) / capacity_unit
    shortage = np.maximum(y_true - order, 0) / capacity_unit

    total_waste_cost = float(np.sum(waste * unit_waste_cost))
    total_shortage_cost = float(np.sum(shortage * unit_shortage_cost))
    total_cost = total_waste_cost + total_shortage_cost

    n_shortage_events = int((shortage > 0).sum())
    n_waste_events = int((waste > 0).sum())

    return {
        "total_waste_cost": round(total_waste_cost, 2),
        "total_shortage_cost": round(total_shortage_cost, 2),
        "total_cost": round(total_cost, 2),
        "pct_shortage_cost": round(total_shortage_cost / max(total_cost, 1e-6) * 100, 1),
        "n_shortage_events": n_shortage_events,
        "n_waste_events": n_waste_events,
        "avg_waste_per_day": round(waste.mean(), 1),
        "avg_shortage_per_day": round(shortage.mean(), 1),
        "service_level": round(float((shortage == 0).mean()), 4),
    }


def compare_to_baseline(
    y_true: np.ndarray,
    model_upper: np.ndarray,
    baseline_upper: np.ndarray,
    festival_tiers: Optional[np.ndarray] = None,
    unit_waste_cost: float = 1.0,
    unit_shortage_cost: float = 2.0,
) -> Dict:
    """
    Compare model procurement cost to baseline (same-festival-last-year).
    """
    model_sim = procurement_simulation(y_true, model_upper, unit_waste_cost, unit_shortage_cost)
    baseline_sim = procurement_simulation(y_true, baseline_upper, unit_waste_cost, unit_shortage_cost)

    cost_reduction = baseline_sim["total_cost"] - model_sim["total_cost"]
    cost_reduction_pct = cost_reduction / max(baseline_sim["total_cost"], 1e-6) * 100

    model_mape = compute_mape_by_day_type(y_true, model_upper, festival_tiers)
    baseline_mape = compute_mape_by_day_type(y_true, baseline_upper, festival_tiers)

    return {
        "model_total_cost": model_sim["total_cost"],
        "baseline_total_cost": baseline_sim["total_cost"],
        "cost_reduction": round(cost_reduction, 2),
        "cost_reduction_pct": round(cost_reduction_pct, 1),
        "model_mape_overall": model_mape["mape_overall"],
        "baseline_mape_overall": baseline_mape["mape_overall"],
        "model_service_level": model_sim["service_level"],
        "baseline_service_level": baseline_sim["service_level"],
        "model_n_shortage_events": model_sim["n_shortage_events"],
        "baseline_n_shortage_events": baseline_sim["n_shortage_events"],
    }


