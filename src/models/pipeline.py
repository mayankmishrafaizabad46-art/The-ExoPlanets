"""Parallel batch feature extraction and end-to-end single/survey inference pipeline."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import CLASSES
from src.data.fits_loader import LightCurveData, load_tess_fits
from src.features.extractor import AnalysisBundle, analyze_light_curve
from src.models.classifier import ClassifierArtifacts, load_classifier


def _process_one_row(row: dict) -> Optional[dict]:
    """Worker-safe function to load one FITS file, fit parameters, and extract all features."""
    fits_path = row.get("fits_path")
    if not fits_path or not Path(str(fits_path)).exists():
        return None
    lc = load_tess_fits(str(fits_path))
    if lc is None:
        return None

    try:
        bundle = analyze_light_curve(lc)
    except Exception:
        return None

    out = dict(row)
    out["tic_id"] = lc.tic_id
    out["sector"] = lc.sector
    out["n_cadences"] = len(bundle.plc.time)
    out["dip_detected"] = bool(bundle.psr.dip_detected)
    out["significance_sigma"] = float(bundle.psr.significance_sigma)
    out["period_err_days"] = float(bundle.fit.period_err_days)
    out["duration_err_hr"] = float(bundle.fit.duration_err_hr)
    out["depth_err_ppm"] = float(bundle.fit.depth_err_ppm)
    out["t0"] = float(bundle.fit.t0)
    out["t0_err"] = float(bundle.fit.t0_err)
    out["rp_rs_err"] = float(bundle.fit.rp_rs_err)
    out["impact_b_err"] = float(bundle.fit.impact_b_err)
    out.update(bundle.features)
    return out


def extract_features_batch(
    catalog_df: pd.DataFrame,
    max_workers: Optional[int] = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Process a DataFrame of downloaded FITS paths in parallel into a feature matrix."""
    if max_workers is None:
        max_workers = max(1, min(8, (os.cpu_count() or 4) - 1))

    records = catalog_df.to_dict("records")
    results = []

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_one_row, rec) for rec in records]
        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=len(futures), desc="Extracting features & fitting")
        for fut in iterator:
            res = fut.result()
            if res is not None:
                results.append(res)

    return pd.DataFrame(results)


def predict_light_curve(
    lc: LightCurveData,
    classifier: Optional[ClassifierArtifacts] = None,
) -> Dict[str, Any]:
    """Run full detection, parameter estimation, classification, and SHAP explanation on one LC."""
    clf = classifier or load_classifier()
    bundle: AnalysisBundle = analyze_light_curve(lc)
    X_row = pd.DataFrame([bundle.features])
    probs = clf.predict_proba(X_row)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASSES[pred_idx]
    class_probs = {cls: float(probs[i]) for i, cls in enumerate(CLASSES)}
    shap_reasons = clf.explain_row(X_row, pred_class, top_k=6)

    # Combined detection & classification confidence
    cls_conf = float(probs[pred_idx])
    det_conf = float(bundle.psr.confidence_score)
    overall_conf = float(cls_conf * det_conf) if pred_class != "Other" else cls_conf

    return {
        "tic_id": lc.tic_id,
        "sector": lc.sector,
        "dip_detected": bundle.psr.dip_detected,
        "predicted_class": pred_class,
        "class_probabilities": class_probs,
        "detection_confidence": det_conf,
        "classification_confidence": cls_conf,
        "overall_confidence": overall_conf,
        "bls_sde": bundle.psr.bls_sde,
        "white_snr": bundle.psr.white_snr,
        "red_noise_snr": bundle.psr.red_noise_snr,
        "red_noise_beta": bundle.psr.red_noise_beta,
        "period_days": bundle.fit.period_days,
        "period_err_days": bundle.fit.period_err_days,
        "duration_hr": bundle.fit.duration_hr,
        "duration_err_hr": bundle.fit.duration_err_hr,
        "depth_ppm": bundle.fit.depth_ppm,
        "depth_err_ppm": bundle.fit.depth_err_ppm,
        "t0": bundle.fit.t0,
        "t0_err": bundle.fit.t0_err,
        "rp_rs": bundle.fit.rp_rs,
        "rp_rs_err": bundle.fit.rp_rs_err,
        "impact_b": bundle.fit.impact_b,
        "impact_b_err": bundle.fit.impact_b_err,
        "shap_reasons": shap_reasons,
        "bundle": bundle,
    }


def run_science_survey(
    science_catalog_df: pd.DataFrame,
    classifier: Optional[ClassifierArtifacts] = None,
    max_workers: Optional[int] = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Apply the end-to-end detector and classifier across an unlabeled science survey."""
    clf = classifier or load_classifier()
    feat_df = extract_features_batch(
        science_catalog_df, max_workers=max_workers, show_progress=show_progress
    )
    if feat_df.empty:
        return feat_df

    probs = clf.predict_proba(feat_df)
    for i, cls in enumerate(CLASSES):
        feat_df[f"prob_{cls}"] = probs[:, i]
    pred_idx = np.argmax(probs, axis=1)
    feat_df["predicted_class"] = [CLASSES[i] for i in pred_idx]
    feat_df["classification_confidence"] = np.max(probs, axis=1)
    feat_df["overall_confidence"] = np.where(
        feat_df["predicted_class"] == "Other",
        feat_df["classification_confidence"],
        feat_df["classification_confidence"] * feat_df["confidence_score"],
    )
    return feat_df
