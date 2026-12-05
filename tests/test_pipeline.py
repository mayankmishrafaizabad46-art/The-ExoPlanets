"""Unit and end-to-end verification tests for the exoplanet transit pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CLASSES, DETREND_MIN_WINDOW_RATIO
from src.data.fits_loader import LightCurveData
from src.features.extractor import analyze_light_curve
from src.features.physical_fitter import evaluate_transit_light_curve
from src.models.classifier import train_and_evaluate
from src.preprocessing.detrender import preprocess_light_curve


def _make_synthetic_lc(
    tic_id: int = 999001,
    period_days: float = 3.25,
    t0: float = 1470.5,
    rp_rs: float = 0.05,
    dur14_days: float = 0.12,
    impact_b: float = 0.25,
    noise_ppm: float = 300.0,
    centroid_shift_px: float = 0.0,
    secondary_depth: float = 0.0,
    odd_even_delta: float = 0.0,
    seed: int = 42,
) -> LightCurveData:
    rng = np.random.default_rng(seed)
    time = np.arange(1468.0, 1495.0, 2.0 / 1440.0)
    # Remove 1-day mid-sector downlink gap
    keep = ~((time > 1480.8) & (time < 1481.9))
    time = time[keep]

    # Smooth rotational stellar variability (P_rot = 6.4 d)
    stellar_var = 1.0 + 0.004 * np.sin(2.0 * np.pi * time / 6.4) + 0.0015 * np.cos(2.0 * np.pi * time / 3.2)

    transit = evaluate_transit_light_curve(
        time, period_days=period_days, t0=t0, rp_rs=rp_rs, dur14_days=dur14_days, impact_b=impact_b
    )

    if secondary_depth > 0.0:
        sec = evaluate_transit_light_curve(
            time,
            period_days=period_days,
            t0=t0 + 0.5 * period_days,
            rp_rs=np.sqrt(secondary_depth),
            dur14_days=dur14_days,
            impact_b=0.2,
        )
        transit = transit * sec

    if odd_even_delta != 0.0:
        phase = ((time - t0 + 0.5 * period_days) % period_days) - 0.5 * period_days
        epochs = np.round((time - t0) / period_days).astype(int)
        in_tr = np.abs(phase) <= 0.4 * dur14_days
        transit[(epochs % 2 == 0) & in_tr] -= odd_even_delta

    noise = rng.normal(0.0, noise_ppm * 1e-6, size=len(time))
    flux = 10000.0 * (stellar_var * transit + noise)
    flux_err = np.full_like(time, 10000.0 * noise_ppm * 1e-6)

    cx = 512.0 + 0.01 * np.sin(2.0 * np.pi * time / 9.0) + rng.normal(0.0, 0.004, len(time))
    cy = 240.0 + 0.01 * np.cos(2.0 * np.pi * time / 9.0) + rng.normal(0.0, 0.004, len(time))
    if centroid_shift_px != 0.0:
        dip_frac = np.clip(1.0 - transit, 0.0, 1.0)
        cx += centroid_shift_px * (dip_frac / max(dip_frac.max(), 1e-6))

    return LightCurveData(
        tic_id=tic_id,
        sector=6,
        time=time,
        pdcsap_flux=flux,
        pdcsap_flux_err=flux_err,
        sap_flux=flux.copy(),
        sap_flux_err=flux_err.copy(),
        mom_centr1=cx,
        mom_centr2=cy,
        crowdsap=0.95 if centroid_shift_px == 0.0 else 0.45,
        flfrcsap=0.90,
        teff=5750.0,
        stellar_radius=1.0,
        stellar_logg=4.44,
        tmag=10.2,
    )


def test_detrending_window_and_depth_preservation() -> None:
    lc = _make_synthetic_lc(rp_rs=0.05, dur14_days=0.14)
    plc = preprocess_light_curve(lc, expected_max_duration_days=0.25)
    assert plc.detrend_window_days >= DETREND_MIN_WINDOW_RATIO * 0.25

    bundle = analyze_light_curve(lc)
    expected_depth_ppm = (0.05 ** 2) * 1e6 * 1.1  # ~2500-2800 ppm with limb darkening
    assert bundle.psr.dip_detected is True
    assert abs(bundle.fit.depth_ppm - expected_depth_ppm) / expected_depth_ppm < 0.25


def test_physical_parameter_recovery_on_injected_transit() -> None:
    lc = _make_synthetic_lc(period_days=3.25, rp_rs=0.055, dur14_days=0.12, noise_ppm=280.0, seed=7)
    bundle = analyze_light_curve(lc)

    assert abs(bundle.fit.period_days - 3.25) < 0.02
    assert abs(bundle.fit.duration_hr - 2.88) < 0.45
    assert bundle.fit.period_err_days > 0
    assert bundle.fit.duration_err_hr > 0
    assert bundle.fit.depth_err_ppm > 0
    assert bundle.psr.red_noise_snr > 5.0


def test_eb_and_blend_diagnostic_features() -> None:
    eb_lc = _make_synthetic_lc(
        rp_rs=0.14, secondary_depth=0.008, odd_even_delta=0.006, noise_ppm=300.0, seed=11
    )
    eb_bundle = analyze_light_curve(eb_lc)
    assert eb_bundle.features["secondary_eclipse_snr"] > 4.0
    assert eb_bundle.features["odd_even_depth_diff_sigma"] > 3.0

    blend_lc = _make_synthetic_lc(
        rp_rs=0.06, centroid_shift_px=0.12, noise_ppm=300.0, seed=12
    )
    blend_bundle = analyze_light_curve(blend_lc)
    assert blend_bundle.features["centroid_shift_tot_sigma"] > 4.0


def test_star_grouped_classifier_training_no_leakage() -> None:
    rng = np.random.default_rng(123)
    rows = []
    from src.features.extractor import FEATURE_COLUMNS

    for i in range(60):
        lbl = CLASSES[i % len(CLASSES)]
        row = {c: float(rng.normal(0.0, 1.0)) for c in FEATURE_COLUMNS}
        if lbl == "Transit":
            row["bls_sde"] += 4.0
            row["shape_bic_diff"] += 3.0
        elif lbl == "EB":
            row["odd_even_depth_diff_sigma"] += 4.0
            row["secondary_eclipse_snr"] += 4.0
        elif lbl == "Blend":
            row["centroid_shift_tot_sigma"] += 4.0
            row["crowdsap"] -= 2.0
        row["tic_id"] = 1000 + (i // 2)  # Intentional duplicate TICs to test GroupKFold
        row["label"] = lbl
        rows.append(row)

    df = pd.DataFrame(rows)
    clf, metrics, oof = train_and_evaluate(df, n_splits=5, save=False)
    assert metrics["models"]["Ensemble"]["transit_pr_auc"] > 0.70
    assert len(oof) == len(df)
    probs = clf.predict_proba(df[FEATURE_COLUMNS])
    assert probs.shape == (len(df), len(CLASSES))
