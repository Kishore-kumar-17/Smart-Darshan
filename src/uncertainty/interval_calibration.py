"""
Interval Calibration Utilities
================================
Per-day-type coverage calibration and diagnostics.

Provides:
  - Coverage calibration plots (Matplotlib)
  - Calibration error metrics
  - Adaptive recalibration when coverage drifts
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from src.uncertainty.conformal import SplitConformalPredictor, assign_stratum, STRATA


# ---------------------------------------------------------------------------
# Calibration Diagnostics
# ---------------------------------------------------------------------------

class IntervalCalibrationDiagnostics:
    """
    Computes calibration error and reliability diagrams for prediction intervals.
    """

    def __init__(self, predictor: SplitConformalPredictor):
        self.predictor = predictor

    def calibration_error(
        self,
        y_true: np.ndarray,
        p10: np.ndarray,
        p90: np.ndarray,
        festival_tiers: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute per-stratum calibration error:
            error = |empirical_coverage - target_coverage|

        Returns dict {stratum: calibration_error}
        """
        coverage_results = self.predictor.compute_empirical_coverage(
            y_true, p10, p90, festival_tiers
        )
        errors = {}
        for stratum, res in coverage_results.items():
            if res.get("coverage") is not None:
                target = STRATA[stratum]["coverage_target"]
                errors[stratum] = abs(res["coverage"] - target)
            else:
                errors[stratum] = np.nan
        return errors

    def reliability_data(
        self,
        y_true: np.ndarray,
        p10: np.ndarray,
        p90: np.ndarray,
        festival_tiers: np.ndarray,
        nominal_levels: Optional[List[float]] = None,
    ) -> pd.DataFrame:
        """
        Compute empirical coverage at multiple nominal confidence levels.
        Used for reliability diagram.

        Returns DataFrame with columns: nominal_level, empirical_coverage, stratum
        """
        if nominal_levels is None:
            nominal_levels = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

        rows = []
        strata_names = [assign_stratum(int(t)) for t in festival_tiers]

        for level in nominal_levels:
            # Compute intervals at this nominal level using conformal
            # Create a temporary predictor calibrated to this level
            temp_pred = SplitConformalPredictor(coverage_target=level)
            temp_pred.calibrate(y_true, p10, p90, festival_tiers)
            intervals = temp_pred.predict_interval(p10, p90, festival_tiers)
            covered = (y_true >= intervals[:, 0]) & (y_true <= intervals[:, 1])

            for stratum in STRATA.keys():
                stratum_mask = np.array(strata_names) == stratum
                if stratum_mask.sum() == 0:
                    continue
                emp_coverage = float(covered[stratum_mask].mean())
                rows.append({
                    "nominal_level": level,
                    "empirical_coverage": emp_coverage,
                    "stratum": stratum,
                    "n": int(stratum_mask.sum()),
                })

        return pd.DataFrame(rows)

    def plot_reliability_diagram(
        self,
        reliability_df: pd.DataFrame,
        save_path: Optional[str] = None,
    ) -> None:
        """
        Plot reliability diagram: nominal vs. empirical coverage per stratum.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use("Agg")
        except ImportError:
            print("matplotlib not available; skipping reliability diagram")
            return

        fig, ax = plt.subplots(figsize=(8, 6))

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.5)

        colors = {"ordinary": "steelblue", "major_festival": "orange", "extraordinary": "crimson"}
        for stratum in STRATA.keys():
            stratum_data = reliability_df[reliability_df["stratum"] == stratum]
            if stratum_data.empty:
                continue
            ax.plot(
                stratum_data["nominal_level"],
                stratum_data["empirical_coverage"],
                "o-",
                color=colors.get(stratum, "gray"),
                label=stratum.replace("_", " ").title(),
                linewidth=2,
                markersize=8,
            )

        ax.set_xlabel("Nominal Coverage Level")
        ax.set_ylabel("Empirical Coverage")
        ax.set_title("Prediction Interval Reliability Diagram\nTemple Pilgrim Footfall")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0.4, 1.0)
        ax.set_ylim(0.3, 1.0)

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Adaptive Recalibration
# ---------------------------------------------------------------------------

class AdaptiveRecalibrator:
    """
    Monitors live prediction coverage and recalibrates when coverage drifts
    outside acceptable bounds.

    Triggers recalibration when:
      |empirical_coverage - target| > drift_threshold
    """

    def __init__(
        self,
        predictor: SplitConformalPredictor,
        drift_threshold: float = 0.05,
        recal_window: int = 90,  # days
    ):
        self.predictor = predictor
        self.drift_threshold = drift_threshold
        self.recal_window = recal_window
        self.history: List[Dict] = []

    def update(
        self,
        date: pd.Timestamp,
        y_true: float,
        p10: float,
        p90: float,
        festival_tier: int,
    ) -> bool:
        """
        Add a new observation. Returns True if recalibration triggered.
        """
        stratum = assign_stratum(festival_tier)
        covered = p10 <= y_true <= p90

        self.history.append({
            "date": date,
            "y_true": y_true,
            "p10": p10,
            "p90": p90,
            "festival_tier": festival_tier,
            "stratum": stratum,
            "covered": covered,
        })

        # Check drift after sufficient observations
        if len(self.history) >= self.recal_window:
            return self._check_drift()
        return False

    def _check_drift(self) -> bool:
        """Check if any stratum has drifted beyond threshold."""
        recent = pd.DataFrame(self.history[-self.recal_window:])
        for stratum in STRATA.keys():
            s_data = recent[recent["stratum"] == stratum]
            if len(s_data) < 10:
                continue
            empirical = s_data["covered"].mean()
            target = STRATA[stratum]["coverage_target"]
            if abs(empirical - target) > self.drift_threshold:
                return True
        return False

    def recalibrate(self, min_obs: int = 30) -> "AdaptiveRecalibrator":
        """Recalibrate using recent history."""
        if len(self.history) < min_obs:
            return self

        recent = pd.DataFrame(self.history[-self.recal_window:])
        if recent.empty:
            return self

        y = recent["y_true"].values
        p10 = recent["p10"].values
        p90 = recent["p90"].values
        tiers = recent["festival_tier"].values

        self.predictor.calibrate(y, p10, p90, tiers)
        return self

    def coverage_report(self) -> pd.DataFrame:
        """Return recent coverage statistics per stratum."""
        if not self.history:
            return pd.DataFrame()

        recent = pd.DataFrame(self.history[-self.recal_window:])
        rows = []
        for stratum in STRATA.keys():
            s_data = recent[recent["stratum"] == stratum]
            if s_data.empty:
                continue
            rows.append({
                "stratum": stratum,
                "n": len(s_data),
                "empirical_coverage": round(s_data["covered"].mean(), 4),
                "target_coverage": STRATA[stratum]["coverage_target"],
                "drift": round(s_data["covered"].mean() - STRATA[stratum]["coverage_target"], 4),
            })
        return pd.DataFrame(rows)
