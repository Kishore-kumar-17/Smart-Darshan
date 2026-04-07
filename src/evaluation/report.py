"""
Evaluation Report Generator
=============================
Produces a comprehensive evaluation report comparing model vs. baseline.
Outputs both structured JSON and a human-readable text summary.
"""

import json
import datetime
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any

from src.evaluation.metrics import (
    compute_mape_by_day_type, compute_interval_coverage,
    procurement_simulation, compare_to_baseline, MAPE_TARGETS
)


class EvaluationReport:
    """
    Generates comprehensive evaluation report for a temple prediction model.
    """

    def __init__(self, temple_id: str, model_version: str = "v1"):
        self.temple_id = temple_id
        self.model_version = model_version
        self.generated_at = datetime.datetime.now().isoformat()
        self.sections: Dict[str, Any] = {}

    def add_accuracy_section(
        self,
        y_true: np.ndarray,
        y_pred_p50: np.ndarray,
        festival_tiers: Optional[np.ndarray] = None,
    ) -> "EvaluationReport":
        """Add MAPE accuracy section."""
        mape_results = compute_mape_by_day_type(y_true, y_pred_p50, festival_tiers)

        # Check against targets
        target_results = {}
        for day_type, target in MAPE_TARGETS.items():
            actual = mape_results.get(f"mape_{day_type}")
            if actual is not None and not np.isnan(actual):
                target_results[day_type] = {
                    "mape": round(float(actual), 4),
                    "target": target,
                    "passed": bool(actual <= target),
                    "margin": round(float(target - actual), 4),
                }

        self.sections["accuracy"] = {
            "mape_by_day_type": mape_results,
            "target_evaluation": target_results,
            "all_targets_met": all(v["passed"] for v in target_results.values() if "passed" in v),
        }
        return self

    def add_interval_section(
        self,
        y_true: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        festival_tiers: Optional[np.ndarray] = None,
    ) -> "EvaluationReport":
        """Add interval coverage section."""
        coverage = compute_interval_coverage(y_true, lower, upper, festival_tiers)
        self.sections["interval_coverage"] = {
            "by_stratum": coverage,
            "target_coverage": 0.80,
            "all_strata_pass": all(
                v.get("passed", False) for v in coverage.values() if v.get("n", 0) > 0
            ),
        }
        return self

    def add_baseline_comparison(
        self,
        y_true: np.ndarray,
        model_upper: np.ndarray,
        baseline_upper: np.ndarray,
        festival_tiers: Optional[np.ndarray] = None,
    ) -> "EvaluationReport":
        """Add baseline vs model comparison."""
        comparison = compare_to_baseline(
            y_true, model_upper, baseline_upper, festival_tiers
        )
        self.sections["baseline_comparison"] = comparison
        return self

    def add_procurement_simulation(
        self,
        y_true: np.ndarray,
        model_upper: np.ndarray,
        baseline_upper: np.ndarray,
    ) -> "EvaluationReport":
        """Add operational procurement simulation."""
        model_sim = procurement_simulation(y_true, model_upper,
                                           unit_waste_cost=1.0, unit_shortage_cost=2.0)
        baseline_sim = procurement_simulation(y_true, baseline_upper,
                                              unit_waste_cost=1.0, unit_shortage_cost=2.0)
        self.sections["procurement_simulation"] = {
            "model": model_sim,
            "baseline": baseline_sim,
            "cost_reduction_pct": round(
                (baseline_sim["total_cost"] - model_sim["total_cost"]) /
                max(baseline_sim["total_cost"], 1) * 100, 1
            ),
        }
        return self

    def add_shap_summary(self, shap_df: pd.DataFrame, top_n: int = 10) -> "EvaluationReport":
        """Add SHAP feature importance summary."""
        top_features = shap_df.head(top_n).to_dict(orient="records")
        self.sections["shap_importance"] = {
            "top_features": top_features,
            "top_n": top_n,
        }
        return self

    def add_raw_section(self, section_name: str, data: Any) -> "EvaluationReport":
        """Add arbitrary section."""
        self.sections[section_name] = data
        return self

    def to_dict(self) -> Dict:
        return {
            "temple_id": self.temple_id,
            "model_version": self.model_version,
            "generated_at": self.generated_at,
            "sections": self.sections,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        def default_serializer(obj):
            if isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            return str(obj)
        return json.dumps(self.to_dict(), indent=indent, default=default_serializer)

    def save(self, output_dir: str) -> str:
        """Save report to output directory."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"evaluation_report_{self.temple_id}_{self.model_version}.json"
        path.write_text(self.to_json())
        return str(path)

    def print_summary(self) -> None:
        """Print human-readable summary to stdout."""
        print(f"\n{'='*60}")
        print(f"EVALUATION REPORT — {self.temple_id} ({self.model_version})")
        print(f"Generated: {self.generated_at}")
        print(f"{'='*60}")

        if "accuracy" in self.sections:
            acc = self.sections["accuracy"]
            print("\n--- ACCURACY (MAPE by Day Type) ---")
            for day_type, res in acc.get("target_evaluation", {}).items():
                status = "✓ PASS" if res["passed"] else "✗ FAIL"
                print(f"  {day_type:20s}: MAPE={res['mape']:.1%}  "
                      f"target={res['target']:.0%}  {status}")

        if "interval_coverage" in self.sections:
            cov = self.sections["interval_coverage"]
            print("\n--- INTERVAL COVERAGE (target ≥80%) ---")
            for stratum, res in cov.get("by_stratum", {}).items():
                if res.get("n", 0) == 0:
                    continue
                status = "✓" if res.get("passed") else "✗"
                print(f"  {stratum:20s}: {res['coverage']:.1%}  (n={res['n']})  {status}")

        if "baseline_comparison" in self.sections:
            bc = self.sections["baseline_comparison"]
            print("\n--- vs BASELINE (Same Festival Last Year) ---")
            print(f"  Model MAPE:    {bc.get('model_mape_overall', float('nan')):.1%}")
            print(f"  Baseline MAPE: {bc.get('baseline_mape_overall', float('nan')):.1%}")

        if "procurement_simulation" in self.sections:
            ps = self.sections["procurement_simulation"]
            print("\n--- PROCUREMENT SIMULATION ---")
            print(f"  Model cost reduction vs baseline: {ps['cost_reduction_pct']:.1f}%")
            print(f"  Model service level: {ps['model']['service_level']:.1%}")
            print(f"  Model shortage events: {ps['model']['n_shortage_events']}")
            print(f"  Baseline shortage events: {ps['baseline']['n_shortage_events']}")

        print(f"\n{'='*60}\n")
