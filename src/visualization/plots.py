"""Publication-quality astrophysical diagnostic and evaluation plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASSES
from src.features.extractor import AnalysisBundle
from src.features.physical_fitter import evaluate_transit_light_curve
from src.preprocessing.detrender import build_transit_mask

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 150,
    }
)

CLASS_COLORS = {
    "Transit": "#0f766e",
    "EB": "#b45309",
    "Blend": "#be123c",
    "Other": "#475569",
}


def plot_light_curve_diagnostic(
    bundle: AnalysisBundle,
    prediction: Dict[str, Any],
    out_path: Optional[Path] = None,
    title_prefix: str = "",
) -> plt.Figure:
    """Create a 4-panel astrophysical vetting & parameter-fit figure for one star."""
    plc = bundle.plc
    psr = bundle.psr
    fit = bundle.fit

    fig = plt.figure(figsize=(11.5, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])

    p = fit.period_days
    t0 = fit.t0
    dur_d = fit.duration_hr / 24.0
    in_tr = build_transit_mask(plc.time, p, t0, dur_d, pad_factor=1.0)
    oot = ~build_transit_mask(plc.time, p, t0, dur_d, pad_factor=2.0)

    # Panel A: Full detrended light curve with transit markers
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(plc.time[oot], (plc.flux[oot] - 1.0) * 1e3, s=2.5, c="#64748b", alpha=0.35, label="Out-of-transit", rasterized=True)
    ax1.scatter(plc.time[in_tr], (plc.flux[in_tr] - 1.0) * 1e3, s=6.0, c="#dc2626", alpha=0.85, label="In-transit cadences", rasterized=True)
    ax1.axhline(0.0, color="#0f172a", lw=0.8, ls="--", alpha=0.5)
    ax1.set_xlabel("Time (BTJD - days)")
    ax1.set_ylabel("Relative Flux (ppt)")
    ax1.set_title("A. Detrended Light Curve & Detected Dips")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: BLS Periodogram
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(psr.period_grid, psr.power_grid, color="#1d4ed8", lw=0.9, label="BLS Power (SNR)")
    ax2.axvline(psr.period_days, color="#dc2626", ls="--", lw=1.2, label=f"Best P = {p:.4f} d")
    if 2.0 * p <= psr.period_grid.max():
        ax2.axvline(2.0 * p, color="#d97706", ls=":", lw=1.0, label="2P harmonic")
    ax2.set_xlabel("Period (days)")
    ax2.set_ylabel("BLS SNR Power")
    ax2.set_title(f"B. BLS Periodogram (SDE={psr.bls_sde:.1f}, Red-SNR={psr.red_noise_snr:.1f})")
    ax2.legend(loc="upper right", fontsize=8, frameon=True)

    # Panel C: Phase-folded transit + Physical Model + Uncertainty Band + Parameter Box
    ax3 = fig.add_subplot(gs[1, 0])
    phase_hr = (((plc.time - t0 + 0.5 * p) % p) - 0.5 * p) * 24.0
    win_hr = max(4.5, 3.2 * fit.duration_hr)
    zoom = np.abs(phase_hr) <= win_hr
    ax3.scatter(phase_hr[zoom], (plc.flux[zoom] - 1.0) * 1e6, s=5, c="#94a3b8", alpha=0.45, label="Cadences", rasterized=True)

    # Binned phase curve
    bins = np.linspace(-win_hr, win_hr, 45)
    b_x, b_y, b_e = [], [], []
    for i in range(len(bins) - 1):
        m = zoom & (phase_hr >= bins[i]) & (phase_hr < bins[i + 1])
        if m.sum() >= 3:
            b_x.append(0.5 * (bins[i] + bins[i + 1]))
            vals = (plc.flux[m] - 1.0) * 1e6
            b_y.append(float(np.median(vals)))
            b_e.append(float(1.4826 * np.median(np.abs(vals - np.median(vals))) / np.sqrt(m.sum())))
    if b_x:
        ax3.errorbar(b_x, b_y, yerr=b_e, fmt="o", ms=4, color="#0f172a", ecolor="#334155", elinewidth=0.9, label="Phase-binned", zorder=4)

    t_model_grid = t0 + np.linspace(-win_hr, win_hr, 400) / 24.0
    m_best = evaluate_transit_light_curve(
        t_model_grid, p, t0, fit.rp_rs, dur_d, fit.impact_b, 1.0, fit.u1, fit.u2
    )
    rel_d_err = min(0.5, fit.depth_err_ppm / max(fit.depth_ppm, 1.0))
    m_hi = 1.0 - (1.0 - m_best) * max(0.0, 1.0 - rel_d_err)
    m_lo = 1.0 - (1.0 - m_best) * (1.0 + rel_d_err)
    grid_hr = (t_model_grid - t0) * 24.0
    ax3.fill_between(grid_hr, (m_lo - 1.0) * 1e6, (m_hi - 1.0) * 1e6, color="#0f766e", alpha=0.22, label="1-sigma Model Band")
    ax3.plot(grid_hr, (m_best - 1.0) * 1e6, color="#0f766e", lw=2.0, label="Limb-Darkened Fit", zorder=5)

    param_txt = (
        f"P = {fit.period_days:.5f} +/- {fit.period_err_days:.5f} d\n"
        f"T14 = {fit.duration_hr:.2f} +/- {fit.duration_err_hr:.2f} hr\n"
        f"Depth = {fit.depth_ppm:.0f} +/- {fit.depth_err_ppm:.0f} ppm\n"
        f"Rp/R* = {fit.rp_rs:.4f}, b = {fit.impact_b:.2f}"
    )
    ax3.text(
        0.03,
        0.05,
        param_txt,
        transform=ax3.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
    )
    ax3.set_xlabel("Phase from Mid-Transit (hours)")
    ax3.set_ylabel("Relative Flux (ppm)")
    ax3.set_title("C. Phase-Folded Transit & Physical Fit")
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel D: Vetting Diagnostics (Centroid Shift + Class Probabilities)
    ax4 = fig.add_subplot(gs[1, 1])
    probs = prediction["class_probabilities"]
    cls_names = list(probs.keys())
    cls_vals = [probs[c] * 100.0 for c in cls_names]
    bar_colors = [CLASS_COLORS[c] for c in cls_names]
    bars = ax4.barh(cls_names[::-1], cls_vals[::-1], color=bar_colors[::-1], alpha=0.88)
    ax4.set_xlim(0, 108)
    ax4.set_xlabel("Classifier Probability (%)")
    ax4.set_title("D. AI Classification & Vetting Metrics")
    for b, val in zip(bars, cls_vals[::-1]):
        ax4.text(val + 1.5, b.get_y() + b.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=8.5)

    vet_txt = (
        f"Odd-Even Diff: {bundle.features['odd_even_depth_diff_sigma']:.2f} sigma\n"
        f"Secondary SNR: {bundle.features['secondary_eclipse_snr']:.2f}\n"
        f"Centroid Shift: {bundle.features['centroid_shift_tot_sigma']:.2f} sigma\n"
        f"CROWDSAP: {bundle.features['crowdsap']:.3f} | Beta: {psr.red_noise_beta:.2f}"
    )
    ax4.text(
        0.97,
        0.06,
        vet_txt,
        transform=ax4.transAxes,
        fontsize=8,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.94),
    )

    pred_cls = prediction["predicted_class"]
    conf = prediction["overall_confidence"] * 100.0
    fig.suptitle(
        f"{title_prefix}TIC {plc.tic_id} (Sector {plc.sector})  |  Prediction: {pred_cls} "
        f"(Confidence: {conf:.1f}%, Red-Noise SNR: {psr.red_noise_snr:.1f})",
        fontsize=11.5,
        fontweight="bold",
    )

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=160, bbox_inches="tight")
    return fig


def plot_evaluation_summary(
    metrics: Dict[str, Any], out_path: Optional[Path] = None
) -> plt.Figure:
    """Plot confusion matrix, PR curves, model comparison, and global SHAP importance."""
    ens = metrics["models"]["Ensemble"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)

    # 1. Confusion Matrix
    cm = np.array(ens["confusion_matrix"], dtype=float)
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    ax = axes[0]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"Confusion Matrix (Macro-F1={ens['macro_f1']:.3f})")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
            ax.text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 2. Transit Precision-Recall Curve across models
    ax2 = axes[1]
    palette = {"Ensemble": "#0f766e", "XGBoost": "#1d4ed8", "HistGradientBoosting": "#b45309", "ExtraTrees": "#64748b"}
    for m_name, m_dict in metrics["models"].items():
        lw = 2.2 if m_name == "Ensemble" else 1.2
        ls = "-" if m_name == "Ensemble" else "--"
        ax2.plot(
            m_dict["pr_curve_recall"],
            m_dict["pr_curve_precision"],
            color=palette.get(m_name, "#334155"),
            lw=lw,
            ls=ls,
            label=f"{m_name} (AP={m_dict['transit_pr_auc']:.3f})",
        )
    ax2.set_xlabel("Recall (Transit)")
    ax2.set_ylabel("Precision (Transit)")
    ax2.set_title(f"Transit PR Curve (FPR={ens['transit_fpr']:.3f})")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 1.04)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True)

    # 3. Top 12 SHAP Feature Importances
    ax3 = axes[2]
    shap_top = metrics["global_shap_importance"][:12][::-1]
    feats = [d["feature"] for d in shap_top]
    vals = [d["mean_abs_shap"] for d in shap_top]
    ax3.barh(feats, vals, color="#0f766e", alpha=0.85)
    ax3.set_xlabel("Mean |SHAP value|")
    ax3.set_title("Top 12 Astrophysical Features (SHAP)")

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=160, bbox_inches="tight")
    return fig


def plot_parameter_recovery(
    oof_df: pd.DataFrame, out_path: Optional[Path] = None
) -> plt.Figure:
    """Plot fitted vs ExoFOP catalog Period, Duration, and Depth for Transit targets."""
    sub = oof_df[(oof_df["label"] == "Transit") & oof_df["ref_period_days"].notna()].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), constrained_layout=True)

    specs = [
        ("ref_period_days", "period_days", "period_err_days", "Orbital Period (days)", True),
        ("ref_duration_hr", "duration_hr", "duration_err_hr", "Transit Duration T14 (hr)", False),
        ("ref_depth_ppm", "depth_ppm", "depth_err_ppm", "Transit Depth (ppm)", True),
    ]

    for ax, (ref_col, fit_col, err_col, title, use_log) in zip(axes, specs):
        valid = sub[sub[ref_col].notna() & sub[fit_col].notna() & (sub[ref_col] > 0) & (sub[fit_col] > 0)].copy()
        x = valid[ref_col].to_numpy()
        y = valid[fit_col].to_numpy()
        yerr = valid[err_col].to_numpy() if err_col in valid.columns else None

        ax.errorbar(x, y, yerr=yerr, fmt="o", ms=4, alpha=0.72, color="#0f766e", ecolor="#94a3b8", elinewidth=0.8)
        lo = min(np.min(x), np.min(y)) * 0.85
        hi = max(np.max(x), np.max(y)) * 1.15
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="1:1 Reference")
        if use_log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

        rel_err = np.median(np.abs(y - x) / np.maximum(x, 1e-8)) * 100.0
        ax.set_xlabel(f"ExoFOP {title}")
        ax.set_ylabel(f"Fitted {title}")
        ax.set_title(f"{title}\n(Median |Rel Err| = {rel_err:.2f}%)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=160, bbox_inches="tight")
    return fig
