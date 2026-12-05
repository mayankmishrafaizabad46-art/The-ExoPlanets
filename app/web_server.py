"""NASA-inspired web portal & REST API for the Exoplanet Transit AI Pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASSES, DOCS_DIR, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.data.fits_loader import LightCurveData, load_tess_fits
from src.features.physical_fitter import evaluate_transit_light_curve
from src.models.classifier import load_classifier
from src.models.pipeline import predict_light_curve
from src.preprocessing.detrender import build_transit_mask

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

_CLF = None
_CACHE: Dict[str, Any] = {}


def _get_clf():
    global _CLF
    if _CLF is None and (MODELS_DIR / "exoplanet_classifier.joblib").exists():
        _CLF = load_classifier()
    return _CLF


def _load_tables() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if "loaded" not in _CACHE:
        metrics_path = RESULTS_DIR / "cv_metrics.json"
        oof_path = RESULTS_DIR / "oof_predictions.csv"
        sci_path = RESULTS_DIR / "sector6_science_results.csv"

        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        oof = pd.read_csv(oof_path) if oof_path.exists() else pd.DataFrame()
        sci = pd.read_csv(sci_path) if sci_path.exists() else pd.DataFrame()
        _CACHE["metrics"] = metrics
        _CACHE["oof"] = oof
        _CACHE["sci"] = sci
        _CACHE["loaded"] = True
    return _CACHE["metrics"], _CACHE["oof"], _CACHE["sci"]


def _clean_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _serialize_prediction(pred: dict) -> dict:
    bundle = pred["bundle"]
    plc = bundle.plc
    psr = bundle.psr
    fit = bundle.fit

    p = fit.period_days
    t0 = fit.t0
    dur_d = fit.duration_hr / 24.0
    in_tr = build_transit_mask(plc.time, p, t0, dur_d, pad_factor=1.0)
    oot = ~in_tr

    # Downsample OOT cadences for snappy browser rendering while keeping all in-transit cadences
    oot_idx = np.where(oot)[0]
    step = max(1, len(oot_idx) // 2500)
    oot_keep = oot_idx[::step]

    phase_hr = (((plc.time - t0 + 0.5 * p) % p) - 0.5 * p) * 24.0
    win_hr = max(4.5, 3.2 * fit.duration_hr)
    zoom = np.abs(phase_hr) <= win_hr
    zoom_idx = np.where(zoom)[0]
    if len(zoom_idx) > 2200:
        zoom_idx = zoom_idx[np.linspace(0, len(zoom_idx) - 1, 2200, dtype=int)]

    # Binned phase curve
    bins = np.linspace(-win_hr, win_hr, 41)
    bx, by, be = [], [], []
    for i in range(len(bins) - 1):
        m = zoom & (phase_hr >= bins[i]) & (phase_hr < bins[i + 1])
        if m.sum() >= 3:
            vals = (plc.flux[m] - 1.0) * 1e6
            bx.append(float(0.5 * (bins[i] + bins[i + 1])))
            by.append(float(np.median(vals)))
            be.append(float(1.4826 * np.median(np.abs(vals - np.median(vals))) / np.sqrt(m.sum())))

    t_grid = t0 + np.linspace(-win_hr, win_hr, 260) / 24.0
    m_best = evaluate_transit_light_curve(
        t_grid, p, t0, fit.rp_rs, dur_d, fit.impact_b, 1.0, fit.u1, fit.u2
    )
    rel_d_err = min(0.5, fit.depth_err_ppm / max(fit.depth_ppm, 1.0))
    m_hi = 1.0 - (1.0 - m_best) * max(0.0, 1.0 - rel_d_err)
    m_lo = 1.0 - (1.0 - m_best) * (1.0 + rel_d_err)

    bls_step = max(1, len(psr.period_grid) // 1800)
    local_oot = build_transit_mask(plc.time, p, t0, dur_d, pad_factor=3.5) & (~in_tr)
    lo_idx = np.where(local_oot)[0]
    if len(lo_idx) > 800:
        lo_idx = lo_idx[np.linspace(0, len(lo_idx) - 1, 800, dtype=int)]
    in_idx = np.where(in_tr)[0]
    if len(in_idx) > 600:
        in_idx = in_idx[np.linspace(0, len(in_idx) - 1, 600, dtype=int)]

    return {
        "fits_available": True,
        "tic_id": int(pred["tic_id"]),
        "sector": int(pred["sector"]),
        "dip_detected": bool(pred["dip_detected"]),
        "predicted_class": pred["predicted_class"],
        "class_probabilities": pred["class_probabilities"],
        "detection_confidence": _clean_float(pred["detection_confidence"]),
        "classification_confidence": _clean_float(pred["classification_confidence"]),
        "overall_confidence": _clean_float(pred["overall_confidence"]),
        "bls_sde": _clean_float(pred["bls_sde"]),
        "white_snr": _clean_float(pred["white_snr"]),
        "red_noise_snr": _clean_float(pred["red_noise_snr"]),
        "red_noise_beta": _clean_float(pred["red_noise_beta"], 1.0),
        "params": {
            "period_days": _clean_float(fit.period_days),
            "period_err_days": _clean_float(fit.period_err_days),
            "duration_hr": _clean_float(fit.duration_hr),
            "duration_err_hr": _clean_float(fit.duration_err_hr),
            "depth_ppm": _clean_float(fit.depth_ppm),
            "depth_err_ppm": _clean_float(fit.depth_err_ppm),
            "t0": _clean_float(fit.t0),
            "t0_err": _clean_float(fit.t0_err),
            "rp_rs": _clean_float(fit.rp_rs),
            "rp_rs_err": _clean_float(fit.rp_rs_err),
            "impact_b": _clean_float(fit.impact_b),
            "impact_b_err": _clean_float(fit.impact_b_err),
            "reduced_chi2": _clean_float(fit.reduced_chi2, 1.0),
        },
        "vetting": {
            "odd_even_sigma": _clean_float(bundle.features.get("odd_even_depth_diff_sigma")),
            "secondary_snr": _clean_float(bundle.features.get("secondary_eclipse_snr")),
            "centroid_shift_sigma": _clean_float(bundle.features.get("centroid_shift_tot_sigma")),
            "crowdsap": _clean_float(bundle.features.get("crowdsap"), 1.0),
            "shape_bic_diff": _clean_float(fit.shape_bic_diff),
            "cdpp_2hr_ppm": _clean_float(plc.cdpp_2hr_ppm),
            "teff": _clean_float(plc.teff, 5778.0),
            "tmag": _clean_float(plc.tmag, 10.0),
        },
        "shap_reasons": [
            {
                "feature": r["feature"],
                "value": _clean_float(r["value"]),
                "shap_impact": _clean_float(r["shap_impact"]),
            }
            for r in pred["shap_reasons"]
        ],
        "plots": {
            "oot_time": plc.time[oot_keep].tolist(),
            "oot_flux_ppt": ((plc.flux[oot_keep] - 1.0) * 1e3).tolist(),
            "in_time": plc.time[in_idx].tolist(),
            "in_flux_ppt": ((plc.flux[in_idx] - 1.0) * 1e3).tolist(),
            "bls_period": psr.period_grid[::bls_step].tolist(),
            "bls_power": psr.power_grid[::bls_step].tolist(),
            "phase_hr": phase_hr[zoom_idx].tolist(),
            "phase_flux_ppm": ((plc.flux[zoom_idx] - 1.0) * 1e6).tolist(),
            "bin_hr": bx,
            "bin_flux_ppm": by,
            "bin_err_ppm": be,
            "model_hr": ((t_grid - t0) * 24.0).tolist(),
            "model_ppm": ((m_best - 1.0) * 1e6).tolist(),
            "model_hi_ppm": ((m_hi - 1.0) * 1e6).tolist(),
            "model_lo_ppm": ((m_lo - 1.0) * 1e6).tolist(),
            "cx_oot": plc.cx_detrended[lo_idx].tolist(),
            "cy_oot": plc.cy_detrended[lo_idx].tolist(),
            "cx_in": plc.cx_detrended[in_idx].tolist(),
            "cy_in": plc.cy_detrended[in_idx].tolist(),
        },
    }


def _row_summary(df: pd.DataFrame, is_curated: bool) -> list[dict]:
    if df.empty:
        return []
    rows = []
    for _, r in df.iterrows():
        pred_cls = r.get("predicted_label", r.get("predicted_class", "Other"))
        true_cls = r.get("label", pred_cls) if is_curated else "Blind"
        conf = r.get("overall_confidence", r.get(f"prob_{pred_cls}", 0.5))
        rows.append(
            {
                "tic_id": int(r["tic_id"]),
                "sector": int(r.get("sector", 6)),
                "true_class": str(true_cls),
                "predicted_class": str(pred_cls),
                "confidence": _clean_float(conf),
                "red_noise_snr": _clean_float(r.get("red_noise_snr")),
                "bls_sde": _clean_float(r.get("bls_sde")),
                "period_days": _clean_float(r.get("period_days")),
                "duration_hr": _clean_float(r.get("duration_hr")),
                "depth_ppm": _clean_float(r.get("depth_ppm")),
                "dip_detected": bool(r.get("dip_detected", False)),
            }
        )
    return rows


async def index_page(request):
    return FileResponse(STATIC_DIR / "index.html")


async def api_overview(request):
    metrics, oof, sci = _load_tables()
    clf_ready = _get_clf() is not None
    ens = metrics.get("models", {}).get("Ensemble", {})

    curated_rows = _row_summary(oof, is_curated=True)
    sci_rows = _row_summary(sci, is_curated=False)

    return JSONResponse(
        {
            "pipeline_ready": clf_ready,
            "n_curated": int(metrics.get("n_unique_stars", len(oof))),
            "n_science": int(len(sci)),
            "class_counts": metrics.get("class_counts", {}),
            "science_counts": sci["predicted_class"].value_counts().to_dict() if not sci.empty else {},
            "ensemble": {
                "transit_pr_auc": ens.get("transit_pr_auc", 0.0),
                "transit_roc_auc": ens.get("transit_roc_auc", 0.0),
                "macro_f1": ens.get("macro_f1", 0.0),
                "transit_fpr": ens.get("transit_fpr", 0.0),
                "per_class_pr_auc": ens.get("per_class_pr_auc", {}),
                "confusion_matrix": ens.get("confusion_matrix", []),
                "pr_curve_precision": ens.get("pr_curve_precision", [])[::4],
                "pr_curve_recall": ens.get("pr_curve_recall", [])[::4],
            },
            "models_table": {
                k: {
                    "transit_pr_auc": v.get("transit_pr_auc", 0.0),
                    "transit_roc_auc": v.get("transit_roc_auc", 0.0),
                    "macro_f1": v.get("macro_f1", 0.0),
                    "transit_fpr": v.get("transit_fpr", 0.0),
                }
                for k, v in metrics.get("models", {}).items()
            },
            "top_shap": metrics.get("global_shap_importance", [])[:15],
            "curated_targets": curated_rows,
            "science_targets": sci_rows,
        }
    )


async def api_inspect(request):
    dataset = request.path_params["dataset"]
    tic_id = int(request.path_params["tic_id"])
    _, oof, sci = _load_tables()
    df = oof if dataset == "curated" else sci
    sub = df[df["tic_id"].astype(int) == tic_id]
    if sub.empty:
        return JSONResponse({"error": f"TIC {tic_id} not found in {dataset}"}, status_code=404)

    row = sub.iloc[0]
    fits_path = str(row.get("fits_path", ""))
    clf = _get_clf()
    if fits_path and Path(fits_path).exists() and clf is not None:
        lc = load_tess_fits(fits_path)
        if lc is not None:
            pred = predict_light_curve(lc, classifier=clf)
            return JSONResponse(_serialize_prediction(pred))

    # Fallback when running from a fresh git clone without local FITS files
    pred_cls = str(row.get("predicted_label", row.get("predicted_class", "Other")))
    probs = {c: _clean_float(row.get(f"prob_{c}", 0.25)) for c in CLASSES}
    p = max(0.4, _clean_float(row.get("period_days"), 3.0))
    dur_hr = max(0.5, _clean_float(row.get("duration_hr"), 2.5))
    win_hr = max(4.5, 3.2 * dur_hr)
    t_grid = np.linspace(-win_hr, win_hr, 260) / 24.0
    m_best = evaluate_transit_light_curve(
        t_grid,
        p,
        0.0,
        max(0.005, _clean_float(row.get("rp_rs"), 0.05)),
        dur_hr / 24.0,
        _clean_float(row.get("impact_b"), 0.3),
    )
    return JSONResponse(
        {
            "fits_available": False,
            "tic_id": tic_id,
            "sector": int(row.get("sector", 6)),
            "dip_detected": bool(row.get("dip_detected", False)),
            "predicted_class": pred_cls,
            "class_probabilities": probs,
            "detection_confidence": _clean_float(row.get("confidence_score")),
            "classification_confidence": probs.get(pred_cls, 0.5),
            "overall_confidence": _clean_float(row.get("overall_confidence", probs.get(pred_cls, 0.5))),
            "bls_sde": _clean_float(row.get("bls_sde")),
            "white_snr": _clean_float(row.get("white_snr")),
            "red_noise_snr": _clean_float(row.get("red_noise_snr")),
            "red_noise_beta": _clean_float(row.get("red_noise_beta"), 1.0),
            "params": {
                "period_days": p,
                "period_err_days": _clean_float(row.get("period_err_days")),
                "duration_hr": dur_hr,
                "duration_err_hr": _clean_float(row.get("duration_err_hr")),
                "depth_ppm": _clean_float(row.get("depth_ppm")),
                "depth_err_ppm": _clean_float(row.get("depth_err_ppm")),
                "t0": _clean_float(row.get("t0")),
                "t0_err": _clean_float(row.get("t0_err")),
                "rp_rs": _clean_float(row.get("rp_rs")),
                "rp_rs_err": _clean_float(row.get("rp_rs_err")),
                "impact_b": _clean_float(row.get("impact_b")),
                "impact_b_err": _clean_float(row.get("impact_b_err")),
                "reduced_chi2": _clean_float(row.get("reduced_chi2"), 1.0),
            },
            "vetting": {
                "odd_even_sigma": _clean_float(row.get("odd_even_depth_diff_sigma")),
                "secondary_snr": _clean_float(row.get("secondary_eclipse_snr")),
                "centroid_shift_sigma": _clean_float(row.get("centroid_shift_tot_sigma")),
                "crowdsap": _clean_float(row.get("crowdsap"), 1.0),
                "shape_bic_diff": _clean_float(row.get("shape_bic_diff")),
                "cdpp_2hr_ppm": _clean_float(row.get("cdpp_2hr_ppm")),
                "teff": _clean_float(row.get("teff"), 5778.0),
                "tmag": _clean_float(row.get("tmag"), 10.0),
            },
            "shap_reasons": [],
            "plots": {
                "model_hr": (t_grid * 24.0).tolist(),
                "model_ppm": ((m_best - 1.0) * 1e6).tolist(),
            },
        }
    )


async def api_analyze(request):
    clf = _get_clf()
    if clf is None:
        return JSONResponse({"error": "Trained classifier not loaded."}, status_code=503)

    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "Missing FITS file upload."}, status_code=400)

    raw_bytes = await upload.read()
    with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        lc = load_tess_fits(tmp_path)
        if lc is None:
            return JSONResponse({"error": "Invalid or insufficient cadences in TESS FITS file."}, status_code=400)
        pred = predict_light_curve(lc, classifier=clf)
        return JSONResponse(_serialize_prediction(pred))
    finally:
        tmp_path.unlink(missing_ok=True)


async def api_simulate(request):
    clf = _get_clf()
    if clf is None:
        return JSONResponse({"error": "Trained classifier not loaded."}, status_code=503)

    body = await request.json()
    period_days = float(np.clip(body.get("period_days", 3.4), 0.6, 14.0))
    rp_rs = float(np.clip(body.get("rp_rs", 0.06), 0.015, 0.28))
    duration_hr = float(np.clip(body.get("duration_hr", 3.0), 0.8, 8.0))
    noise_ppm = float(np.clip(body.get("noise_ppm", 350.0), 80.0, 2500.0))
    centroid_shift_px = float(np.clip(body.get("centroid_shift_px", 0.0), 0.0, 0.35))
    secondary_depth = float(np.clip(body.get("secondary_depth", 0.0), 0.0, 0.03))

    rng = np.random.default_rng(42)
    time = np.arange(1468.0, 1495.0, 2.0 / 1440.0)
    time = time[~((time > 1480.8) & (time < 1481.9))]
    var = 1.0 + 0.003 * np.sin(2.0 * np.pi * time / 5.7)
    tr = evaluate_transit_light_curve(time, period_days, 1470.5, rp_rs, duration_hr / 24.0, 0.25)
    if secondary_depth > 0:
        tr = tr * evaluate_transit_light_curve(
            time, period_days, 1470.5 + 0.5 * period_days, np.sqrt(secondary_depth), duration_hr / 24.0, 0.2
        )

    flux = 10000.0 * (var * tr + rng.normal(0.0, noise_ppm * 1e-6, len(time)))
    err = np.full_like(time, 10000.0 * noise_ppm * 1e-6)
    dip = np.clip(1.0 - tr, 0.0, 1.0)
    cx = 500.0 + rng.normal(0.0, 0.004, len(time)) + centroid_shift_px * dip / max(float(np.max(dip)), 1e-6)
    cy = 250.0 + rng.normal(0.0, 0.004, len(time))

    syn_lc = LightCurveData(
        tic_id=9990001,
        sector=6,
        time=time,
        pdcsap_flux=flux,
        pdcsap_flux_err=err,
        sap_flux=flux.copy(),
        sap_flux_err=err.copy(),
        mom_centr1=cx,
        mom_centr2=cy,
        crowdsap=0.96 if centroid_shift_px == 0 else 0.44,
        flfrcsap=0.90,
        teff=5800.0,
        stellar_radius=1.0,
        stellar_logg=4.44,
        tmag=10.1,
    )
    pred = predict_light_curve(syn_lc, classifier=clf)
    return JSONResponse(_serialize_prediction(pred))


async def api_report(request):
    pdf_path = DOCS_DIR / "report.pdf"
    if not pdf_path.exists():
        return JSONResponse({"error": "Report PDF not generated yet."}, status_code=404)
    return FileResponse(pdf_path, media_type="application/pdf", filename="TESS_Exoplanet_AI_Report.pdf")


routes = [
    Route("/", index_page),
    Route("/api/overview", api_overview),
    Route("/api/inspect/{dataset}/{tic_id:int}", api_inspect),
    Route("/api/analyze", api_analyze, methods=["POST"]),
    Route("/api/simulate", api_simulate, methods=["POST"]),
    Route("/api/report", api_report),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
    Mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures"),
]

app = Starlette(routes=routes)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
