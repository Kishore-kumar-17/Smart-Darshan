"""
Architecture Diagram — Prophet + LightGBM + Conformal Prediction
Enhanced version with proper logical connections and visual hierarchy
Run: python dashboard/architecture_diagram.py
Output: dashboard/architecture_diagram.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.patheffects import withSimplePatchShadow
import matplotlib.patheffects as pe
import numpy as np
from pathlib import Path

OUTPUT_PATH = Path(__file__).parent / "architecture_diagram.png"

# ── Colour palette ─────────────────────────────────────────────────────────
C = {
    "data":     "#1a6b8a",
    "data_bg":  "#eaf4f8",
    "process":  "#2d8a4e",
    "proc_bg":  "#eaf6ee",
    "prophet":  "#d35400",
    "prop_bg":  "#fdf2e9",
    "lgbm":     "#7b3fa0",
    "lgbm_bg":  "#f5eef8",
    "conf":     "#1a6bb5",
    "conf_bg":  "#eaf2fb",
    "output":   "#b03a2e",
    "out_bg":   "#fdf0ee",
    "feat":     "#117a65",
    "feat_bg":  "#e8f8f5",
    "bg":       "#f4f6f9",
    "white":    "#ffffff",
    "text":     "#1a1a2e",
    "sub":      "#555577",
    "arrow":    "#2c3e50",
    "grid":     "#dde3ea",
}


# ── Drawing helpers ─────────────────────────────────────────────────────────

def layer_bg(ax, y_top, y_bot, color, alpha=0.06):
    """Subtle full-width background band for each layer."""
    ax.add_patch(FancyBboxPatch((0.3, y_bot), 19.4, y_top - y_bot,
        boxstyle="round,pad=0.0", lw=0,
        facecolor=color, alpha=alpha, zorder=0))


def layer_header(ax, label, y, color, icon=""):
    """Full-width coloured layer header bar."""
    ax.add_patch(FancyBboxPatch((0.3, y - 0.21), 19.4, 0.42,
        boxstyle="round,pad=0.04", lw=0,
        facecolor=color, alpha=0.93, zorder=2))
    ax.text(9.95, y, f"{icon}  {label}" if icon else label,
            ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="white", zorder=5)


def node(ax, x, y, w, h, edge_color, bg_color, label, sub="", fs=8.2):
    """Rounded box with coloured left accent bar."""
    shadow = FancyBboxPatch((x - w/2 + 0.04, y - h/2 - 0.04), w, h,
        boxstyle="round,pad=0.04", lw=0,
        facecolor="#c8cdd5", alpha=0.35, zorder=2)
    ax.add_patch(shadow)

    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.04", lw=1.6,
        edgecolor=edge_color, facecolor=bg_color, alpha=0.97, zorder=3))

    # left accent
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), 0.07, h,
        boxstyle="square,pad=0.0", lw=0,
        facecolor=edge_color, alpha=0.9, zorder=4))

    ty = y + (0.10 if sub else 0)
    ax.text(x + 0.06, ty, label,
            ha="center", va="center", fontsize=fs,
            fontweight="bold", color=C["text"], zorder=5)
    if sub:
        ax.text(x + 0.06, y - 0.13, sub,
                ha="center", va="center", fontsize=6.5,
                color=C["sub"], zorder=5, style="italic")


def hub_node(ax, x, y, w, h, color, bg, label, sub=""):
    """Central aggregation node — double border."""
    ax.add_patch(FancyBboxPatch((x - w/2 - 0.06, y - h/2 - 0.06),
        w + 0.12, h + 0.12,
        boxstyle="round,pad=0.05", lw=0,
        facecolor=color, alpha=0.25, zorder=2))
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.05", lw=2.2,
        edgecolor=color, facecolor=bg, alpha=0.97, zorder=3))
    ax.text(x, y + (0.09 if sub else 0), label,
            ha="center", va="center", fontsize=9,
            fontweight="bold", color=color, zorder=5)
    if sub:
        ax.text(x, y - 0.14, sub,
                ha="center", va="center", fontsize=7,
                color=C["sub"], zorder=5, style="italic")


def arrow(ax, x1, y1, x2, y2, color, lw=1.4, rad=0.0, label="", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color, lw=lw,
            mutation_scale=10,
            connectionstyle=f"arc3,rad={rad}",
            linestyle=ls,
        ), zorder=6)
    if label:
        mx = (x1 + x2) / 2 + (0.18 if rad == 0 else 0.25 * np.sign(rad))
        my = (y1 + y2) / 2
        ax.text(mx, my, label, ha="center", va="center",
                fontsize=6.2, color=color, fontweight="bold", zorder=7,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor=color, lw=0.6, alpha=0.9))


def stage_badge(ax, x, y, color, bg, lines):
    ax.add_patch(FancyBboxPatch((x - 0.52, y - 0.18 * len(lines) - 0.05),
        1.04, 0.18 * len(lines) + 0.22,
        boxstyle="round,pad=0.05", lw=1.8,
        edgecolor=color, facecolor=bg, alpha=0.97, zorder=6))
    for i, ln in enumerate(lines):
        ax.text(x, y - i * 0.18,
                ln, ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=color, zorder=7)


# ── Main diagram ────────────────────────────────────────────────────────────

def generate():
    fig, ax = plt.subplots(figsize=(20, 15))
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 15)
    ax.axis("off")

    # subtle horizontal grid lines
    for yg in [12.55, 10.95, 9.6, 8.25, 6.85, 5.45, 4.05]:
        ax.axhline(yg, color=C["grid"], lw=0.5, zorder=0)

    # ── Title ──────────────────────────────────────────────────────────────
    ax.text(9.95, 14.6, "AI-Powered Pilgrim Crowd Intelligence System",
            ha="center", fontsize=17, fontweight="bold", color=C["text"])
    ax.text(9.95, 14.22,
            "Prophet  ➜  LightGBM  ➜  Conformal Prediction   |   PS 09   |   TNSDC Naan Mudhalvan 2026",
            ha="center", fontsize=10.5, color=C["sub"])

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 1 — DATA SOURCES   y≈13.2
    # ══════════════════════════════════════════════════════════════════════
    layer_bg(ax, 13.55, 12.62, C["data"])
    layer_header(ax, "LAYER 1 — DATA SOURCES", 13.38, C["data"])

    src = [
        (1.55,  12.95, "Ticket Counter\nTransactions",     "HR&CE CSVs · 5+ yrs",    "S1"),
        (4.0,   12.95, "Tamil Panchangam\n(Astronomical)", "ephem · Lahiri ayanamsha","S2"),
        (6.45,  12.95, "Parking\nEntry Counts",            "Vehicle counts",          "S3"),
        (8.9,   12.95, "TNSTC Bus\nDeployment",            "Announced 30d ahead",     "S4"),
        (11.35, 12.95, "Google Trends\nSearch Interest",   "28-day lag (safe)",       "S5"),
        (13.8,  12.95, "Weather &\nRoad Events",           "Climatological norms",    "S6"),
        (16.5,  12.95, "Police / Anchor\nEstimates",       "Ground-truth counts",     "S7"),
    ]
    for x, y, lb, sb, _ in src:
        node(ax, x, y, 2.3, 0.62, C["data"], C["data_bg"], lb, sb, fs=7.8)

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 2 — PROCESSING   y≈11.7
    # ══════════════════════════════════════════════════════════════════════
    layer_bg(ax, 12.60, 11.0, C["process"])
    layer_header(ax, "LAYER 2 — DATA PROCESSING & FEATURE ENGINEERING", 11.82, C["process"])

    prc = [
        (2.15,  11.32, "Panchangam\nFeature Builder",       "Festival tier 0-4\nCoincidence score"),
        (5.4,   11.32, "Proxy Signal\nFusion",               "Parking · TNSTC · Trends\nAnnadhanam ratio"),
        (9.0,   11.32, "Under-Counting\nCorrection  M(d)",   "true = ticket × M(d)\nFit on anchor days"),
        (12.6,  11.32, "Temporal &\nLag Features",           "Lag-21/28/365\nSame-festival LY"),
        (16.5,  11.32, "COVID & Structural\nBreak Handling", "Regime weights\nChow-test breaks"),
    ]
    for x, y, lb, sb in prc:
        node(ax, x, y, 2.9, 0.66, C["process"], C["proc_bg"], lb, sb, fs=7.8)

    # --- Logical arrows: Data → Processing ---
    # S1 Ticket → Under-Counting
    arrow(ax, 1.55, 12.64, 9.0, 11.65,   C["data"], lw=1.2, rad=0.15)
    # S2 Panchangam → Panchangam Feature Builder
    arrow(ax, 4.0,  12.64, 2.15, 11.65,  C["data"], lw=1.2, rad=-0.1)
    # S3 Parking → Proxy Fusion
    arrow(ax, 6.45, 12.64, 5.4, 11.65,   C["data"], lw=1.2, rad=-0.05)
    # S4 TNSTC → Proxy Fusion
    arrow(ax, 8.9,  12.64, 5.4, 11.65,   C["data"], lw=1.2, rad=0.1)
    # S5 Trends → Proxy Fusion
    arrow(ax, 11.35,12.64, 5.4, 11.65,   C["data"], lw=1.2, rad=0.18)
    # S6 Weather → COVID & Break
    arrow(ax, 13.8, 12.64, 16.5, 11.65,  C["data"], lw=1.2, rad=0.1)
    # S6 Weather → Temporal Features
    arrow(ax, 13.8, 12.64, 12.6, 11.65,  C["data"], lw=1.2, rad=-0.05)
    # S7 Police → Under-Counting
    arrow(ax, 16.5, 12.64, 9.0, 11.65,   C["data"], lw=1.2, rad=-0.2)

    # ══════════════════════════════════════════════════════════════════════
    # FEATURE MATRIX HUB   y=10.35
    # ══════════════════════════════════════════════════════════════════════
    hub_node(ax, 9.95, 10.35, 5.5, 0.52, C["feat"], C["feat_bg"],
             "UNIFIED FEATURE MATRIX", "~50 features · 21-day-ahead safe · per temple")

    # Processing → Hub
    for px, py in [(2.15, 11.32), (5.4, 11.32), (9.0, 11.32), (12.6, 11.32), (16.5, 11.32)]:
        arrow(ax, px, py - 0.33, 9.95, 10.61, C["process"], lw=1.1, rad=0.0)

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 3 — PROPHET   y≈9.3
    # ══════════════════════════════════════════════════════════════════════
    layer_bg(ax, 10.08, 8.68, C["prophet"], alpha=0.07)
    layer_header(ax, "LAYER 3 — STAGE 1: PROPHET  (Trend + Seasonality Baseline)", 9.93, C["prophet"])

    prop = [
        (3.0,  9.38, "Long-Term Trend\nDetection",   "2-4% annual growth\nChangepoint detection"),
        (7.1,  9.38, "Weekly &\nSeasonality",        "Fri–Sun surge\nMon–Wed trough"),
        (11.5, 9.38, "Holiday\nRegressors",          "Govt holidays\nas known events"),
        (16.2, 9.38, "BASE PREDICTION\nOUTPUT",      "Trend component\n➜ fed to LightGBM"),
    ]
    for x, y, lb, sb in prop:
        node(ax, x, y, 3.4, 0.66, C["prophet"], C["prop_bg"], lb, sb, fs=7.8)

    # Hub → Prophet (feeds historical footfall trend data)
    arrow(ax, 7.7, 10.09, 7.1, 9.71,  C["feat"], lw=1.4, label="historical\nfootfall")
    # Prophet internal flow: components → base output
    for fx in [3.0, 7.1, 11.5]:
        arrow(ax, fx + 1.7, 9.38, 16.2 - 1.7, 9.38, C["prophet"], lw=1.0)

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 4 — LIGHTGBM   y≈7.9
    # ══════════════════════════════════════════════════════════════════════
    layer_bg(ax, 8.66, 7.22, C["lgbm"], alpha=0.07)
    layer_header(ax, "LAYER 4 — STAGE 2: LightGBM Festival Intelligence  (Per-Temple Models)", 8.50, C["lgbm"])

    lgbm = [
        (3.0,  7.95, "LightGBM  p50\nPoint Estimate",      "Regression objective\nlog-scale target"),
        (7.5,  7.95, "LightGBM  p10\nMin Staffing Bound",  "Quantile  α=0.10\nLower bound"),
        (12.4, 7.95, "LightGBM  p90\nMax Procure Bound",   "Quantile  α=0.90\nUpper bound"),
        (17.0, 7.95, "Rare Event\nExtrapolator",           "Log-linear Tier 4\nMahamaham scaling"),
    ]
    for x, y, lb, sb in lgbm:
        node(ax, x, y, 3.4, 0.66, C["lgbm"], C["lgbm_bg"], lb, sb, fs=7.8)

    # Feature Matrix → LightGBM (all 4 heads)
    arrow(ax, 9.95, 10.09, 9.95, 8.18, C["feat"], lw=1.5, label="21-day\nfeatures")
    arrow(ax, 9.95, 8.18, 3.0,  8.28, C["lgbm"], lw=1.2)
    arrow(ax, 9.95, 8.18, 7.5,  8.28, C["lgbm"], lw=1.2)
    arrow(ax, 9.95, 8.18, 12.4, 8.28, C["lgbm"], lw=1.2)
    arrow(ax, 9.95, 8.18, 17.0, 8.28, C["lgbm"], lw=1.2)

    # Prophet base prediction → LightGBM centre (key connection)
    arrow(ax, 16.2, 9.05, 9.95, 8.18, C["prophet"], lw=2.0, rad=-0.2,
          label="base_prediction")

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 5 — CONFORMAL   y≈6.6
    # ══════════════════════════════════════════════════════════════════════
    layer_bg(ax, 7.20, 5.82, C["conf"], alpha=0.07)
    layer_header(ax, "LAYER 5 — CONFORMAL PREDICTION  (80% Coverage Calibration per Stratum)", 7.04, C["conf"])

    conf = [
        (3.0,  6.54, "Ordinary Days\nCalibration",      "n_cal ordinary\ndays holdout"),
        (7.5,  6.54, "Major Festival\nCalibration",     "Festival days\nholdout set"),
        (12.4, 6.54, "Extraordinary\nCalibration",      "Anchor + rare\nevent holdout"),
        (17.0, 6.54, "Adaptive\nRecalibration",         "Drift detection\nOnline update"),
    ]
    for x, y, lb, sb in conf:
        node(ax, x, y, 3.4, 0.66, C["conf"], C["conf_bg"], lb, sb, fs=7.8)

    # LightGBM → Conformal (logical matching)
    arrow(ax, 3.0,  7.62, 3.0,  6.87,  C["lgbm"], lw=1.3)   # p50  → ordinary
    arrow(ax, 7.5,  7.62, 7.5,  6.87,  C["lgbm"], lw=1.3)   # p10  → major festival
    arrow(ax, 12.4, 7.62, 12.4, 6.87,  C["lgbm"], lw=1.3)   # p90  → extraordinary
    arrow(ax, 17.0, 7.62, 17.0, 6.87,  C["lgbm"], lw=1.3)   # rare → adaptive
    # cross-connections (p10/p90 also cover ordinary)
    arrow(ax, 3.0,  7.62, 7.5,  6.87,  C["lgbm"], lw=0.8, rad=-0.15, ls="--")
    arrow(ax, 7.5,  7.62, 3.0,  6.87,  C["lgbm"], lw=0.8, rad=0.15,  ls="--")

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 6 — OUTPUT   y≈5.2
    # ══════════════════════════════════════════════════════════════════════
    layer_bg(ax, 5.80, 4.38, C["output"], alpha=0.07)
    layer_header(ax, "LAYER 6 — OPERATIONAL OUTPUT", 5.64, C["output"])

    out = [
        (2.0,  5.14, "Expected\nFootfall  p50",      "Point estimate"),
        (5.0,  5.14, "Min Staffing\nBound  p10",     "Lower conformal"),
        (8.0,  5.14, "Max Procurement\nBound  p90",  "Upper conformal"),
        (11.0, 5.14, "Risk\nClassification",         "Low / Med / High / Extreme"),
        (14.2, 5.14, "Action\nRecommendations",      "Staff · Buses · Police"),
        (17.6, 5.14, "SHAP\nExplainability",         "Feature importance\nper prediction"),
    ]
    for x, y, lb, sb in out:
        node(ax, x, y, 2.65, 0.62, C["output"], C["out_bg"], lb, sb, fs=7.8)

    # Conformal → Output (collect to fan-out)
    for cx in [3.0, 7.5, 12.4, 17.0]:
        arrow(ax, cx, 6.21, cx, 5.74, C["conf"], lw=1.1)
    # fan-out to output boxes
    for cx in [3.0, 7.5, 12.4, 17.0]:
        for ox in [2.0, 5.0, 8.0, 11.0, 14.2, 17.6]:
            pass  # skip individual — use hub
    # collect to centre then fan
    arrow(ax, 9.95, 5.74, 9.95, 5.43, C["conf"], lw=1.5)
    for ox in [2.0, 5.0, 8.0, 11.0, 14.2, 17.6]:
        arrow(ax, 9.95, 5.43, ox, 5.45, C["output"], lw=1.0)

    # ══════════════════════════════════════════════════════════════════════
    # STREAMLIT DASHBOARD BANNER
    # ══════════════════════════════════════════════════════════════════════
    ax.add_patch(FancyBboxPatch((0.3, 3.62), 19.4, 0.60,
        boxstyle="round,pad=0.06", lw=2.2,
        edgecolor=C["output"], facecolor="#fff8f7", zorder=3))
    ax.text(9.95, 3.92,
        "Streamlit Dashboard  —  21-Day Forecast Table  |  Risk Alerts  |"
        "  Festival Calendar  |  Procurement Planner  |  SHAP Charts",
        ha="center", va="center", fontsize=10, fontweight="bold",
        color=C["output"], zorder=5)
    for ox in [2.0, 5.0, 8.0, 11.0, 14.2, 17.6]:
        arrow(ax, ox, 4.83, ox, 4.23, C["output"], lw=0.9)

    # ══════════════════════════════════════════════════════════════════════
    # STAGE BADGES (left margin)
    # ══════════════════════════════════════════════════════════════════════
    # Stage 1
    ax.add_patch(FancyBboxPatch((0.02, 8.82), 0.78, 0.96,
        boxstyle="round,pad=0.05", lw=1.8,
        edgecolor=C["prophet"], facecolor=C["prop_bg"], zorder=6))
    ax.text(0.41, 9.42, "STAGE", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=C["prophet"], zorder=7)
    ax.text(0.41, 9.22, "1", ha="center", va="center",
            fontsize=16, fontweight="bold", color=C["prophet"], zorder=7)
    ax.text(0.41, 8.97, "Prophet", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=C["prophet"], zorder=7)

    # Stage 2
    ax.add_patch(FancyBboxPatch((0.02, 7.38), 0.78, 0.96,
        boxstyle="round,pad=0.05", lw=1.8,
        edgecolor=C["lgbm"], facecolor=C["lgbm_bg"], zorder=6))
    ax.text(0.41, 7.98, "STAGE", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=C["lgbm"], zorder=7)
    ax.text(0.41, 7.78, "2", ha="center", va="center",
            fontsize=16, fontweight="bold", color=C["lgbm"], zorder=7)
    ax.text(0.41, 7.53, "LightGBM", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=C["lgbm"], zorder=7)

    # Arrow between stage badges
    arrow(ax, 0.41, 8.82, 0.41, 8.34, C["prophet"], lw=2.0)

    # ══════════════════════════════════════════════════════════════════════
    # MAPE TARGET CALLOUTS (right margin)
    # ══════════════════════════════════════════════════════════════════════
    targets = [
        (19.55, 6.54, "MAPE\nTargets", C["conf"]),
        (19.55, 6.20, "Ordinary\n< 15%",  C["process"]),
        (19.55, 5.85, "Festival\n< 25%",  C["prophet"]),
        (19.55, 5.50, "Extreme\n< 40%",   C["output"]),
    ]
    ax.add_patch(FancyBboxPatch((18.85, 5.32), 1.10, 1.50,
        boxstyle="round,pad=0.05", lw=1.2,
        edgecolor=C["sub"], facecolor="white", alpha=0.9, zorder=6))
    for x, y, lbl, col in targets:
        ax.text(x, y, lbl, ha="center", va="center",
                fontsize=6.5, fontweight="bold", color=col, zorder=7)

    # ══════════════════════════════════════════════════════════════════════
    # LEGEND
    # ══════════════════════════════════════════════════════════════════════
    legend = [
        (C["data"],    "Data Sources"),
        (C["process"], "Processing / Features"),
        (C["feat"],    "Feature Matrix (hub)"),
        (C["prophet"], "Stage 1: Prophet"),
        (C["lgbm"],    "Stage 2: LightGBM"),
        (C["conf"],    "Conformal Calibration"),
        (C["output"],  "Operational Output"),
    ]
    lx0 = 1.0
    ax.add_patch(FancyBboxPatch((0.5, 2.82), 19.0, 0.52,
        boxstyle="round,pad=0.05", lw=0.8,
        edgecolor=C["grid"], facecolor="white", alpha=0.9, zorder=6))
    for i, (color, lbl) in enumerate(legend):
        lx = lx0 + i * 2.7
        ax.add_patch(FancyBboxPatch((lx, 2.99), 0.28, 0.18,
            boxstyle="round,pad=0.02", facecolor=color, lw=0, zorder=7))
        ax.text(lx + 0.38, 3.08, lbl, va="center",
                fontsize=7.5, color=C["sub"], zorder=7)

    # ── Arrow legend ──
    ax.text(1.0, 2.72, "→ Solid: primary data flow     - - → Dashed: cross-stratum coverage",
            fontsize=7, color=C["sub"], zorder=7)

    plt.tight_layout(pad=0.2)
    plt.savefig(str(OUTPUT_PATH), dpi=180, bbox_inches="tight",
                facecolor=C["bg"])
    plt.close()
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    generate()
