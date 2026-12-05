"""Generate a publication-grade <=3-page PDF report from pipeline results using Playwright."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def _img_b64(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main() -> None:
    metrics = json.loads((RESULTS_DIR / "cv_metrics.json").read_text(encoding="utf-8"))
    oof_df = pd.read_csv(RESULTS_DIR / "oof_predictions.csv")
    sci_path = RESULTS_DIR / "sector6_science_results.csv"
    sci_df = pd.read_csv(sci_path) if sci_path.exists() else pd.DataFrame()

    ens = metrics["models"]["Ensemble"]
    n_stars = metrics["n_unique_stars"]
    cls_counts = metrics["class_counts"]

    # Parameter recovery statistics on confirmed/known Transits
    tr_sub = oof_df[(oof_df["label"] == "Transit") & oof_df["ref_period_days"].notna()].copy()
    p_err = np.median(
        np.abs(tr_sub["period_days"] - tr_sub["ref_period_days"]) / np.maximum(tr_sub["ref_period_days"], 1e-6)
    ) * 100.0
    d_sub = tr_sub[tr_sub["ref_duration_hr"].notna() & (tr_sub["ref_duration_hr"] > 0)]
    dur_err = np.median(
        np.abs(d_sub["duration_hr"] - d_sub["ref_duration_hr"]) / d_sub["ref_duration_hr"]
    ) * 100.0
    dep_sub = tr_sub[tr_sub["ref_depth_ppm"].notna() & (tr_sub["ref_depth_ppm"] > 0)]
    dep_err = np.median(
        np.abs(dep_sub["depth_ppm"] - dep_sub["ref_depth_ppm"]) / dep_sub["ref_depth_ppm"]
    ) * 100.0

    tr_det = tr_sub[tr_sub["dip_detected"] == True]
    det_p_err = np.median(
        np.abs(tr_det["period_days"] - tr_det["ref_period_days"]) / np.maximum(tr_det["ref_period_days"], 1e-6)
    ) * 100.0
    det_d = tr_det[tr_det["ref_duration_hr"].notna() & (tr_det["ref_duration_hr"] > 0)]
    det_dur_err = np.median(
        np.abs(det_d["duration_hr"] - det_d["ref_duration_hr"]) / det_d["ref_duration_hr"]
    ) * 100.0
    det_dep = tr_det[tr_det["ref_depth_ppm"].notna() & (tr_det["ref_depth_ppm"] > 0)]
    det_dep_err = np.median(
        np.abs(det_dep["depth_ppm"] - det_dep["ref_depth_ppm"]) / det_dep["ref_depth_ppm"]
    ) * 100.0
    sub_m = metrics.get("periodic_dip_subset", {})
    sub_n = sub_m.get("n_stars", 0)
    sub_pr = sub_m.get("transit_pr_auc", 0.0)
    sub_roc = sub_m.get("transit_roc_auc", 0.0)
    # Pick showcase images
    eval_img = _img_b64(FIGURES_DIR / "evaluation_summary.png")
    rec_img = _img_b64(FIGURES_DIR / "parameter_recovery.png")
    transit_examples = sorted(FIGURES_DIR.glob("example_transit_tic*.png"))
    blend_examples = sorted(FIGURES_DIR.glob("example_blend_tic*.png"))
    ex_transit_img = _img_b64(transit_examples[0]) if transit_examples else ""
    ex_blend_img = _img_b64(blend_examples[0]) if blend_examples else ""

    # Model comparison rows
    model_rows = ""
    for m_name in ["XGBoost", "HistGradientBoosting", "ExtraTrees", "Ensemble"]:
        m = metrics["models"][m_name]
        bold_s = "font-weight:700;background:#f0fdfa;" if m_name == "Ensemble" else ""
        model_rows += (
            f"<tr style='{bold_s}'>"
            f"<td>{m_name}</td>"
            f"<td>{m['transit_pr_auc']:.3f}</td>"
            f"<td>{m['transit_roc_auc']:.3f}</td>"
            f"<td>{m['macro_f1']:.3f}</td>"
            f"<td>{m['transit_fpr']*100:.2f}%</td>"
            f"<td>{m['per_class_pr_auc']['EB']:.3f}</td>"
            f"<td>{m['per_class_pr_auc']['Blend']:.3f}</td>"
            f"<td>{m['per_class_pr_auc']['Other']:.3f}</td>"
            f"</tr>"
        )

    # Top blind Sector 6 Transit / EB candidates table
    sci_counts = sci_df["predicted_class"].value_counts().to_dict() if not sci_df.empty else {}
    sci_top = (
        sci_df[sci_df["predicted_class"].isin(["Transit", "EB", "Blend"])]
        .sort_values("overall_confidence", ascending=False)
        .head(5)
        if not sci_df.empty
        else pd.DataFrame()
    )
    sci_rows = ""
    for _, r in sci_top.iterrows():
        sci_rows += (
            f"<tr>"
            f"<td>TIC {int(r['tic_id'])}</td>"
            f"<td><b>{r['predicted_class']}</b></td>"
            f"<td>{r['overall_confidence']*100:.1f}%</td>"
            f"<td>{r['red_noise_snr']:.1f}</td>"
            f"<td>{r['period_days']:.4f} &plusmn; {r['period_err_days']:.4f}</td>"
            f"<td>{r['duration_hr']:.2f} &plusmn; {r['duration_err_hr']:.2f}</td>"
            f"<td>{r['depth_ppm']:.0f} &plusmn; {r['depth_err_ppm']:.0f}</td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  @page {{ size: A4; margin: 11mm 12mm 11mm 12mm; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.6pt;
    line-height: 1.32;
    color: #0f172a;
    margin: 0;
  }}
  h1 {{ font-size: 13.5pt; margin: 0 0 2px 0; color: #0f766e; }}
  .subtitle {{ font-size: 8.5pt; color: #475569; margin-bottom: 7px; border-bottom: 1.5px solid #0f766e; padding-bottom: 4px; }}
  h2 {{ font-size: 10pt; margin: 7px 0 3px 0; color: #0f172a; border-left: 3px solid #0f766e; padding-left: 6px; }}
  p {{ margin: 0 0 4px 0; text-align: justify; }}
  ul {{ margin: 2px 0 5px 15px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 5px 0 6px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 4px; padding: 4px 6px; text-align: center; }}
  .kpi .val {{ font-size: 11pt; font-weight: 700; color: #0f766e; }}
  .kpi .lbl {{ font-size: 7.4pt; color: #475569; }}
  table {{ width: 100%; border-collapse: collapse; margin: 4px 0 6px 0; font-size: 7.9pt; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 3px 5px; text-align: center; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .fig {{ text-align: center; margin: 4px 0; }}
  .fig img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 3px; }}
  .cap {{ font-size: 7.5pt; color: #475569; margin-top: 2px; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>AI-Enabled Detection &amp; Classification of Exoplanet Transits from Noisy TESS Light Curves</h1>
<div class="subtitle">
  Technical Report &bull; TESS 2-Minute Cadence Science Pipeline &bull; Star-Grouped ML &amp; Physical Limb-Darkened Fitting
</div>

<div class="kpi-row">
  <div class="kpi"><div class="val">{n_stars}</div><div class="lbl">Curated TESS Stars (5-Fold CV)</div></div>
  <div class="kpi"><div class="val">{ens['transit_pr_auc']:.3f}</div><div class="lbl">Transit PR-AUC (Ensemble)</div></div>
  <div class="kpi"><div class="val">{ens['macro_f1']:.3f}</div><div class="lbl">4-Class Macro-F1</div></div>
  <div class="kpi"><div class="val">{ens['transit_fpr']*100:.2f}%</div><div class="lbl">Transit False Positive Rate</div></div>
</div>

<h2>1. Objective, Dataset Curation &amp; TESS Sector Data</h2>
<p>
  We developed an end-to-end automated pipeline to detect periodic transit-like dips in noisy, crowded-field TESS 2-minute cadence photometry, disentangle genuine exoplanet transits from eclipsing binaries (EBs), blended off-target contaminants (NEBs/BEBs), and stellar variability/noise, and estimate physical transit parameters with correlated-noise uncertainties.
  Using the official STScI TESS Sector bulk manifests (including Sector 6 with 19,995 2-minute light curves) and the ExoFOP-TESS TOI catalog, we curated a Star-ID-deduplicated dataset of <b>{n_stars} real TESS FITS light curves</b>:
  <b>Transit</b> ({cls_counts.get('Transit', 0)} Confirmed/Known Planets), <b>EB</b> ({cls_counts.get('EB', 0)} Eclipsing Binaries), <b>Blend</b> ({cls_counts.get('Blend', 0)} verified NEB/BEB/centroid-offset FPs), and <b>Other</b> ({cls_counts.get('Other', 0)} false alarms, variables, and non-TOI Sector 6 field stars), plus an independent <b>{len(sci_df)}-star blind Sector 6 science sample</b>.
</p>

<h2>2. Methodology &amp; Pipeline Architecture</h2>
<div class="grid2">
  <div>
    <ul>
      <li><b>Transit-Safe Preprocessing:</b> Cadences are filtered by TESS <code>QUALITY==0</code>, split across &gt;0.4 d downlink gaps, and cleaned via asymmetric upward-only flare clipping (&gt;4.5&sigma;) plus isolated single-point cosmic-ray removal. A two-pass rolling-median + Gaussian continuum filter uses window <i>W</i> &ge; max(0.75 d, 3&times;<i>T</i><sub>14</sub>) and masks in-transit cadences in Pass 2 to prevent dip flattening.</li>
      <li><b>BLS Period Search &amp; Aliasing:</b> <code>astropy.timeseries.BoxLeastSquares</code> scans <i>P</i> &isin; [0.4, 22.0] d. We evaluate Signal Detection Efficiency (SDE), white/red-noise SNR, 2<i>P</i> and <i>P</i>/2 harmonic ratios, and <code>LombScargle</code> sinusoidal power to distinguish spots/pulsations from box-shaped dips.</li>
    </ul>
  </div>
  <div>
    <ul>
      <li><b>Physical Fitting &amp; 48 Vetting Features:</b> We fit a trapezoidal morphology model (measuring U-vs-V shape &Delta;BIC and flat-bottom ratio) followed by a quadratic limb-darkened transit model (18-point Gauss-Legendre chord quadrature) solving for (<i>P</i>, <i>T</i><sub>0</sub>, <i>R</i><sub>p</sub>/<i>R</i><sub>*</sub>, <i>T</i><sub>14</sub>, <i>b</i>). Vetting features include odd-even depth difference (&sigma;), secondary eclipse SNR, pixel centroid shifts (<code>MOM_CENTR1/2</code>), <code>SAP/PDCSAP</code> depth ratio, and <code>CROWDSAP</code>.</li>
      <li><b>Star-Grouped AI Ensemble:</b> A soft-voting ensemble (0.50 XGBoost + 0.25 HistGradientBoosting + 0.25 ExtraTrees) is evaluated via 5-fold <code>StratifiedGroupKFold</code> grouped strictly by <code>tic_id</code> with class-balanced weights and SHAP TreeExplainer attribution.</li>
    </ul>
  </div>
</div>

<h2>3. Tools, Libraries &amp; Key Assumptions</h2>
<p>
  <b>Tools &amp; Libraries:</b> Python 3.14, <code>astropy</code> (FITS I/O, BLS, LombScargle), <code>numpy</code>, <code>scipy</code> (<code>least_squares</code>, signal filters), <code>pandas</code>, <code>scikit-learn</code>, <code>xgboost</code>, <code>shap</code>, <code>matplotlib</code>, <code>plotly</code>, <code>streamlit</code>, and <code>pytest</code>.
  <b>Assumptions:</b> (i) Circular orbits (<i>e</i> = 0) during phase-folded parameter fitting; (ii) single dominant periodic signal per light curve per pass; (iii) TESS quadratic limb darkening (<i>u</i><sub>1</sub>, <i>u</i><sub>2</sub>) parameterized smoothly from TIC <i>T</i><sub>eff</sub>; (iv) single-sector ~27.4 d baselines require &ge;2 observed transits (<i>P</i> &le; 22 d); and (v) ExoFOP TFOPWG dispositions/comments faithfully separate on-target EBs from off-target blends.
</p>

<h2>4. Uncertainty Estimation Methodology</h2>
<p>
  Photometric residuals in TESS exhibit time-correlated red noise from granulation, starspots, and scattered light, causing naive white-noise covariance to underestimate errors. We estimate parameter uncertainties in three stages:
  <b>(1)</b> Non-linear least-squares Jacobian covariance &Sigma;<sub>white</sub> = (<i>J</i><sup>T</sup><i>J</i>)<sup>&minus;1</sup> max(1, &chi;<sup>2</sup><sub>&nu;</sub>) from the converged limb-darkened fit;
  <b>(2)</b> Correlated-noise inflation via the Pont et al. (2006) &beta;-factor measured by binning out-of-transit residuals on the transit duration timescale: &sigma;<sub>final</sub> = &beta;&sigma;<sub>white</sub>; and
  <b>(3)</b> Delta-method propagation &sigma;<sub>&delta;</sub> = &beta;(&nabla;<sub><i>k,b</i></sub>&delta;<sup>T</sup> &Sigma;<sub><i>k,b</i></sub> &nabla;<sub><i>k,b</i></sub>&delta;)<sup>1/2</sup> for mid-transit depth uncertainty.
</p>

<div class="page-break"></div>

<h2>5. Quantitative Classification &amp; Parameter Recovery Results</h2>
<table>
  <thead>
    <tr>
      <th>Model (5-Fold Star-Grouped CV)</th>
      <th>Transit PR-AUC</th>
      <th>Transit ROC-AUC</th>
      <th>Macro-F1</th>
      <th>Transit FPR</th>
      <th>EB PR-AUC</th>
      <th>Blend PR-AUC</th>
      <th>Other PR-AUC</th>
    </tr>
  </thead>
  <tbody>{model_rows}</tbody>
</table>

<div class="fig">
  <img src="{eval_img}" style="max-height: 76mm;" />
  <div class="cap"><b>Figure 1:</b> 5-fold Star-grouped out-of-fold Confusion Matrix (left), Transit Precision-Recall curves across model families (center), and global top-12 SHAP vetting drivers (right). On the {sub_n}-star BLS periodic-dip subset, the Ensemble reaches Transit PR-AUC = <b>{sub_pr:.3f}</b> and ROC-AUC = <b>{sub_roc:.3f}</b>.</div>
</div>

<div class="fig">
  <img src="{rec_img}" style="max-height: 68mm;" />
  <div class="cap"><b>Figure 2:</b> Physical parameter recovery on confirmed/known TESS Transits vs. ExoFOP catalog values with 1&sigma; red-noise-inflated error bars. Median absolute relative errors across all {len(tr_sub)} Transits: Period = <b>{p_err:.3f}%</b>, Duration <i>T</i><sub>14</sub> = <b>{dur_err:.2f}%</b>, Depth &delta; = <b>{dep_err:.2f}%</b> (improving to <b>{det_p_err:.3f}%</b>, <b>{det_dur_err:.2f}%</b>, and <b>{det_dep_err:.2f}%</b> among the {len(tr_det)} BLS-detected Transits).</div>
</div>

<div class="page-break"></div>

<h2>6. Blind TESS Sector 6 Science Survey &amp; Signal Visualizations</h2>
<p>
  Applying the trained pipeline to the independent <b>{len(sci_df)}-star blind Sector 6 sample</b> yielded class counts:
  <b>Transit</b>: {sci_counts.get('Transit', 0)}, <b>EB</b>: {sci_counts.get('EB', 0)}, <b>Blend</b>: {sci_counts.get('Blend', 0)}, <b>Other</b> (quiet/variable): {sci_counts.get('Other', 0)}.
  Table 2 lists the highest-confidence periodic detections with fitted parameters and 1&sigma; uncertainties.
</p>
<table>
  <thead>
    <tr>
      <th>Target</th>
      <th>Predicted Class</th>
      <th>Confidence</th>
      <th>Red-Noise SNR</th>
      <th>Period (days)</th>
      <th>Duration T14 (hr)</th>
      <th>Depth (ppm)</th>
    </tr>
  </thead>
  <tbody>{sci_rows}</tbody>
</table>

<div class="fig">
  <img src="{ex_transit_img}" style="max-height: 92mm;" />
  <div class="cap"><b>Figure 3:</b> End-to-end diagnostic visualization for a verified TESS Transit (full detrended flux, BLS periodogram, phase-folded limb-darkened fit with 1&sigma; uncertainty band, and AI vetting probability/centroid summary).</div>
</div>

<div class="fig">
  <img src="{ex_blend_img}" style="max-height: 92mm;" />
  <div class="cap"><b>Figure 4:</b> Diagnostic showcase for a verified off-target/blended contaminant (Blend), illustrating grazing V-shape, odd-even asymmetry, and centroid/crowding vetting signals captured by the AI classifier.</div>
</div>

</body>
</html>"""

    html_path = DOCS_DIR / "report.html"
    pdf_path = DOCS_DIR / "report.pdf"
    html_path.write_text(html, encoding="utf-8")

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="load")
        page.pdf(path=str(pdf_path), format="A4", print_background=True)
        browser.close()

    print(f"Generated {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
