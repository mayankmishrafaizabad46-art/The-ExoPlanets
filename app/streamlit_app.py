"""Interactive Streamlit & Plotly Vetting Dashboard for Exoplanet Transit Detection."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASSES, MODELS_DIR, RESULTS_DIR
from src.data.fits_loader import LightCurveData, load_tess_fits
from src.features.physical_fitter import evaluate_transit_light_curve
from src.models.classifier import load_classifier
from src.models.pipeline import predict_light_curve
from src.preprocessing.detrender import build_transit_mask

st.set_page_config(
    page_title="TESS Exoplanet Transit AI Pipeline",
    page_icon="🪐",
    layout="wide",
)

CLASS_COLORS = {
    "Transit": "#0f766e",
    "EB": "#d97706",
    "Blend": "#e11d48",
    "Other": "#64748b",
}


@st.cache_resource
def get_classifier():
    return load_classifier()


@st.cache_data
def load_results():
    metrics_path = RESULTS_DIR / "cv_metrics.json"
    oof_path = RESULTS_DIR / "oof_predictions.csv"
    sci_path = RESULTS_DIR / "sector6_science_results.csv"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    oof = pd.read_csv(oof_path) if oof_path.exists() else pd.DataFrame()
    sci = pd.read_csv(sci_path) if sci_path.exists() else pd.DataFrame()
    return metrics, oof, sci


def render_diagnostic_view(pred: dict) -> None:
    bundle = pred["bundle"]
    plc = bundle.plc
    psr = bundle.psr
    fit = bundle.fit

    p = fit.period_days
    t0 = fit.t0
    dur_d = fit.duration_hr / 24.0
    in_tr = build_transit_mask(plc.time, p, t0, dur_d, pad_factor=1.0)
    oot = ~in_tr

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Predicted Class", pred["predicted_class"], f"{pred['classification_confidence']*100:.1f}% prob")
    c2.metric("Overall Confidence", f"{pred['overall_confidence']*100:.1f}%", f"Red-Noise SNR: {psr.red_noise_snr:.1f}")
    c3.metric("Orbital Period (d)", f"{fit.period_days:.5f}", f"± {fit.period_err_days:.5f} d")
    c4.metric("Duration T14 (hr)", f"{fit.duration_hr:.2f}", f"± {fit.duration_err_hr:.2f} hr")
    c5.metric("Depth (ppm)", f"{fit.depth_ppm:.0f}", f"± {fit.depth_err_ppm:.0f} ppm")

    # Probability bars + SHAP Explanation
    col_l, col_r = st.columns(2)
    with col_l:
        probs = pred["class_probabilities"]
        fig_prob = go.Figure(
            go.Bar(
                x=[probs[c] * 100 for c in CLASSES[::-1]],
                y=CLASSES[::-1],
                orientation="h",
                marker_color=[CLASS_COLORS[c] for c in CLASSES[::-1]],
                text=[f"{probs[c]*100:.1f}%" for c in CLASSES[::-1]],
                textposition="outside",
            )
        )
        fig_prob.update_layout(
            title="AI Class Probabilities",
            xaxis=dict(range=[0, 112], title="Probability (%)"),
            height=260,
            margin=dict(l=10, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_prob, use_container_width=True)

    with col_r:
        reasons = pred["shap_reasons"]
        feats = [r["feature"] for r in reasons][::-1]
        imps = [r["shap_impact"] for r in reasons][::-1]
        colors = ["#0f766e" if v >= 0 else "#e11d48" for v in imps]
        fig_shap = go.Figure(
            go.Bar(
                x=imps,
                y=feats,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f}" for v in imps],
                textposition="outside",
            )
        )
        fig_shap.update_layout(
            title=f"Top SHAP Feature Drivers for '{pred['predicted_class']}'",
            xaxis_title="SHAP Log-Odds Impact",
            height=260,
            margin=dict(l=10, r=10, t=40, b=20),
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    # Interactive 2x2 Diagnostic Plotly
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Detrended Light Curve (PDCSAP)",
            f"BLS Periodogram (SDE = {psr.bls_sde:.1f})",
            "Phase-Folded Transit & Limb-Darkened Fit",
            "Centroid Shift (In-Transit vs Out-of-Transit)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )

    # 1. Full LC (subsample OOT for snappy browser rendering)
    step = max(1, int(oot.sum() // 3500))
    t_oot = plc.time[oot][::step]
    f_oot = (plc.flux[oot][::step] - 1.0) * 1e3
    fig.add_trace(
        go.Scattergl(x=t_oot, y=f_oot, mode="markers", marker=dict(size=3, color="#94a3b8", opacity=0.5), name="OOT"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scattergl(
            x=plc.time[in_tr],
            y=(plc.flux[in_tr] - 1.0) * 1e3,
            mode="markers",
            marker=dict(size=4.5, color="#dc2626"),
            name="In-Transit",
        ),
        row=1,
        col=1,
    )

    # 2. BLS Periodogram
    bls_step = max(1, len(psr.period_grid) // 3000)
    fig.add_trace(
        go.Scatter(
            x=psr.period_grid[::bls_step],
            y=psr.power_grid[::bls_step],
            mode="lines",
            line=dict(color="#1d4ed8", width=1.3),
            name="BLS Power",
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=p, line_dash="dash", line_color="#dc2626", row=1, col=2)

    # 3. Phase-folded + Model
    phase_hr = (((plc.time - t0 + 0.5 * p) % p) - 0.5 * p) * 24.0
    win_hr = max(4.5, 3.2 * fit.duration_hr)
    zoom = np.abs(phase_hr) <= win_hr
    fig.add_trace(
        go.Scattergl(
            x=phase_hr[zoom],
            y=(plc.flux[zoom] - 1.0) * 1e6,
            mode="markers",
            marker=dict(size=4, color="#94a3b8", opacity=0.45),
            name="Folded Flux",
        ),
        row=2,
        col=1,
    )
    t_grid = t0 + np.linspace(-win_hr, win_hr, 300) / 24.0
    m_best = evaluate_transit_light_curve(
        t_grid, p, t0, fit.rp_rs, dur_d, fit.impact_b, 1.0, fit.u1, fit.u2
    )
    fig.add_trace(
        go.Scatter(
            x=(t_grid - t0) * 24.0,
            y=(m_best - 1.0) * 1e6,
            mode="lines",
            line=dict(color="#0f766e", width=2.5),
            name="Physical Fit",
        ),
        row=2,
        col=1,
    )

    # 4. Centroid Shift
    local_oot = build_transit_mask(plc.time, p, t0, dur_d, pad_factor=3.5) & (~in_tr)
    fig.add_trace(
        go.Scattergl(
            x=plc.cx_detrended[local_oot],
            y=plc.cy_detrended[local_oot],
            mode="markers",
            marker=dict(size=4, color="#64748b", opacity=0.4),
            name="Local OOT Centroid",
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scattergl(
            x=plc.cx_detrended[in_tr],
            y=plc.cy_detrended[in_tr],
            mode="markers",
            marker=dict(size=5, color="#e11d48", opacity=0.8),
            name="In-Transit Centroid",
        ),
        row=2,
        col=2,
    )

    fig.update_xaxes(title_text="Time (BTJD)", row=1, col=1)
    fig.update_yaxes(title_text="Flux (ppt)", row=1, col=1)
    fig.update_xaxes(title_text="Period (days)", row=1, col=2)
    fig.update_yaxes(title_text="BLS SNR", row=1, col=2)
    fig.update_xaxes(title_text="Phase from T0 (hr)", row=2, col=1)
    fig.update_yaxes(title_text="Flux (ppm)", row=2, col=1)
    fig.update_xaxes(title_text="Delta X (px)", row=2, col=2)
    fig.update_yaxes(title_text="Delta Y (px)", row=2, col=2)
    fig.update_layout(height=680, showlegend=False, margin=dict(l=15, r=15, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Detailed Physical Fit & Vetting Diagnostics"):
        diag_df = pd.DataFrame(
            [
                ("Epoch T0 (BTJD)", f"{fit.t0:.5f} ± {fit.t0_err:.5f}"),
                ("Radius Ratio Rp/R*", f"{fit.rp_rs:.4f} ± {fit.rp_rs_err:.4f}"),
                ("Impact Parameter b", f"{fit.impact_b:.3f} ± {fit.impact_b_err:.3f}"),
                ("Reduced Chi-Squared", f"{fit.reduced_chi2:.2f}"),
                ("Red-Noise Beta Factor", f"{psr.red_noise_beta:.2f}"),
                ("Odd-Even Depth Diff", f"{bundle.features['odd_even_depth_diff_sigma']:.2f} sigma"),
                ("Secondary Eclipse SNR", f"{bundle.features['secondary_eclipse_snr']:.2f}"),
                ("Total Centroid Shift", f"{bundle.features['centroid_shift_tot_sigma']:.2f} sigma"),
                ("Aperture CROWDSAP", f"{bundle.features['crowdsap']:.3f}"),
                ("Shape BIC Diff (V - U)", f"{fit.shape_bic_diff:.1f}"),
            ],
            columns=["Metric", "Value"],
        )
        st.dataframe(diag_df, use_container_width=True, hide_index=True)


def main():
    st.title("🪐 AI-Enabled Exoplanet Transit Detection & Vetting Pipeline")
    st.caption("TESS 2-Minute Cadence Light Curves • Transit-Safe Detrending • Physical Limb-Darkened Fitting • Star-Grouped ML + SHAP")

    if not (MODELS_DIR / "exoplanet_classifier.joblib").exists():
        st.warning("Trained classifier not found yet. Run `python scripts/run_full_pipeline.py` first.")
        return

    clf = get_classifier()
    metrics, oof_df, sci_df = load_results()

    tab1, tab2, tab3 = st.tabs(["📊 Survey & Model Evaluation", "🔭 Star Light Curve Inspector", "🧪 Synthetic Injection Lab"])

    with tab1:
        if metrics:
            ens = metrics["models"]["Ensemble"]
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Curated Stars (5-Fold CV)", f"{metrics['n_unique_stars']}")
            k2.metric("Transit PR-AUC", f"{ens['transit_pr_auc']:.3f}")
            k3.metric("Macro F1-Score", f"{ens['macro_f1']:.3f}")
            k4.metric("Transit FPR", f"{ens['transit_fpr']*100:.2f}%")
            k5.metric("Blind Sector 6 Stars", f"{len(sci_df)}")

            c_left, c_right = st.columns(2)
            with c_left:
                cm = np.array(ens["confusion_matrix"])
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=CLASSES,
                        y=CLASSES,
                        text=cm,
                        texttemplate="%{text}",
                        colorscale="Blues",
                    )
                )
                fig_cm.update_layout(title="5-Fold Out-of-Fold Confusion Matrix", xaxis_title="Predicted", yaxis_title="True", height=360)
                st.plotly_chart(fig_cm, use_container_width=True)

            with c_right:
                shap_top = metrics["global_shap_importance"][:12][::-1]
                fig_gs = go.Figure(
                    go.Bar(
                        x=[d["mean_abs_shap"] for d in shap_top],
                        y=[d["feature"] for d in shap_top],
                        orientation="h",
                        marker_color="#0f766e",
                    )
                )
                fig_gs.update_layout(title="Global Top 12 SHAP Features", xaxis_title="Mean |SHAP|", height=360)
                st.plotly_chart(fig_gs, use_container_width=True)

        if not sci_df.empty:
            st.subheader("Blind TESS Sector 6 Science Survey Detections")
            cols_show = [
                "tic_id", "predicted_class", "overall_confidence", "red_noise_snr", "bls_sde",
                "period_days", "duration_hr", "depth_ppm", "odd_even_depth_diff_sigma",
                "secondary_eclipse_snr", "centroid_shift_tot_sigma"
            ]
            avail = [c for c in cols_show if c in sci_df.columns]
            st.dataframe(
                sci_df[avail].sort_values("overall_confidence", ascending=False),
                use_container_width=True,
                hide_index=True,
            )

    with tab2:
        src_choice = st.radio("Light Curve Source", ["Curated Catalog", "Sector 6 Blind Survey", "Upload TESS FITS"], horizontal=True)
        if src_choice == "Upload TESS FITS":
            uploaded = st.file_uploader("Upload a TESS `_lc.fits` file", type=["fits", "fit"])
            if uploaded is not None:
                with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name
                lc = load_tess_fits(tmp_path)
                if lc is None:
                    st.error("Could not parse valid cadences from uploaded FITS.")
                else:
                    with st.spinner("Running detrending, BLS search, physical fit, and AI classifier..."):
                        pred = predict_light_curve(lc, classifier=clf)
                    render_diagnostic_view(pred)
        else:
            df_src = oof_df if src_choice == "Curated Catalog" else sci_df
            if df_src.empty:
                st.info("No processed dataset found for this source.")
            else:
                cls_col = "label" if "label" in df_src.columns else "predicted_class"
                sel_cls = st.multiselect("Filter Class", CLASSES, default=CLASSES)
                sub = df_src[df_src[cls_col].isin(sel_cls)].copy()
                if not sub.empty:
                    sub["_opt"] = sub.apply(
                        lambda r: f"TIC {int(r['tic_id'])} | {r[cls_col]} -> {r.get('predicted_label', r.get('predicted_class', ''))} (P={r['period_days']:.3f}d, SNR={r['red_noise_snr']:.1f})",
                        axis=1,
                    )
                    choice = st.selectbox("Select Target Star", sub["_opt"].tolist())
                    row = sub[sub["_opt"] == choice].iloc[0]
                    if Path(str(row["fits_path"])).exists():
                        with st.spinner("Running interactive fit & SHAP attribution..."):
                            lc = load_tess_fits(row["fits_path"])
                            pred = predict_light_curve(lc, classifier=clf)
                        render_diagnostic_view(pred)
                    else:
                        st.warning(f"FITS file not found locally at {row['fits_path']}")

    with tab3:
        st.subheader("Inject a Synthetic Signal into Noisy TESS-like Time Series")
        sc1, sc2, sc3 = st.columns(3)
        syn_p = sc1.slider("Period (days)", 0.8, 12.0, 3.40, 0.05)
        syn_k = sc2.slider("Radius Ratio Rp/R*", 0.015, 0.25, 0.06, 0.005)
        syn_dur = sc3.slider("Duration T14 (hours)", 1.0, 7.0, 3.0, 0.2)
        sc4, sc5, sc6 = st.columns(3)
        syn_noise = sc4.slider("Photometric Noise (ppm)", 100, 1500, 350, 50)
        syn_cent = sc5.slider("In-Transit Centroid Shift (px)", 0.0, 0.25, 0.0, 0.02)
        syn_sec = sc6.slider("Secondary Eclipse Depth", 0.0, 0.02, 0.0, 0.002)

        if st.button("Run Detection & AI Classification", type="primary"):
            rng = np.random.default_rng(42)
            time = np.arange(1468.0, 1495.0, 2.0 / 1440.0)
            time = time[~((time > 1480.8) & (time < 1481.9))]
            var = 1.0 + 0.003 * np.sin(2.0 * np.pi * time / 5.7)
            tr = evaluate_transit_light_curve(time, syn_p, 1470.5, syn_k, syn_dur / 24.0, 0.25)
            if syn_sec > 0:
                tr = tr * evaluate_transit_light_curve(time, syn_p, 1470.5 + 0.5 * syn_p, np.sqrt(syn_sec), syn_dur / 24.0, 0.2)
            flux = 10000.0 * (var * tr + rng.normal(0.0, syn_noise * 1e-6, len(time)))
            err = np.full_like(time, 10000.0 * syn_noise * 1e-6)
            cx = 500.0 + rng.normal(0.0, 0.004, len(time)) + syn_cent * np.clip(1.0 - tr, 0, 1) / max(np.max(1.0 - tr), 1e-6)
            cy = 250.0 + rng.normal(0.0, 0.004, len(time))
            syn_lc = LightCurveData(
                tic_id=9999999, sector=6, time=time,
                pdcsap_flux=flux, pdcsap_flux_err=err, sap_flux=flux.copy(), sap_flux_err=err.copy(),
                mom_centr1=cx, mom_centr2=cy, crowdsap=0.95 if syn_cent == 0 else 0.45,
                flfrcsap=0.9, teff=5800.0, stellar_radius=1.0, stellar_logg=4.4, tmag=10.0,
            )
            with st.spinner("Analyzing injected light curve..."):
                pred = predict_light_curve(syn_lc, classifier=clf)
            render_diagnostic_view(pred)


if __name__ == "__main__":
    main()
