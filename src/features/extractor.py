"""End-to-end 2-pass preprocessing, physical fitting, and 35+ astrophysical vetting feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.stats import kurtosis, skew

from src.data.fits_loader import LightCurveData
from src.features.period_search import PeriodSearchResult, run_period_search
from src.features.physical_fitter import PhysicalFitResult, evaluate_transit_light_curve, fit_physical_transit
from src.preprocessing.detrender import (
    PreprocessedLightCurve,
    build_transit_mask,
    preprocess_light_curve,
)

FEATURE_COLUMNS: List[str] = [
    "period_days",
    "bls_power",
    "bls_sde",
    "white_snr",
    "red_noise_snr",
    "red_noise_beta",
    "n_transits",
    "in_transit_points",
    "duty_cycle",
    "confidence_score",
    "depth_ppm",
    "duration_hr",
    "rp_rs",
    "impact_b",
    "reduced_chi2",
    "trap_depth_ppm",
    "trap_duration_hr",
    "ingress_ratio",
    "flat_bottom_ratio",
    "shape_bic_diff",
    "in_transit_skewness",
    "in_transit_kurtosis",
    "transit_symmetry_ratio",
    "odd_even_depth_diff_sigma",
    "odd_even_depth_ratio",
    "secondary_eclipse_snr",
    "secondary_depth_ratio",
    "double_period_power_ratio",
    "half_period_power_ratio",
    "estimated_rp_rjup",
    "centroid_shift_x_sigma",
    "centroid_shift_y_sigma",
    "centroid_shift_tot_sigma",
    "flux_centroid_corr",
    "sap_vs_pdc_depth_ratio",
    "crowdsap",
    "flfrcsap",
    "cdpp_2hr_ppm",
    "oot_std_ppm",
    "oot_mad_ppm",
    "rms_before_after_ratio",
    "positive_excursion_ratio",
    "ls_max_power",
    "ls_to_bls_ratio",
    "autocorr_lag1",
    "teff",
    "stellar_radius",
    "tmag",
]


@dataclass
class AnalysisBundle:
    """Complete processed artifacts for a single light curve."""

    plc: PreprocessedLightCurve
    psr: PeriodSearchResult
    fit: PhysicalFitResult
    features: Dict[str, float]
    model_flux: np.ndarray


def _compute_odd_even_metrics(
    time: np.ndarray, flux: np.ndarray, period_days: float, t0: float, duration_days: float
) -> tuple[float, float]:
    """Compare odd vs even transit depths to detect 2x-period eclipsing binaries."""
    in_tr = build_transit_mask(time, period_days, t0, duration_days, pad_factor=0.9)
    oot = ~build_transit_mask(time, period_days, t0, duration_days, pad_factor=2.0)
    if in_tr.sum() < 6 or oot.sum() < 30:
        return 0.0, 1.0

    oot_med = float(np.median(flux[oot]))
    oot_sigma = max(1.4826 * float(np.median(np.abs(flux[oot] - oot_med))), 1e-6)

    epochs = np.round((time[in_tr] - t0) / period_days).astype(int)
    odd_flux = flux[in_tr][epochs % 2 != 0]
    even_flux = flux[in_tr][epochs % 2 == 0]
    if len(odd_flux) < 3 or len(even_flux) < 3:
        return 0.0, 1.0

    d_odd = max(0.0, oot_med - float(np.median(odd_flux)))
    d_even = max(0.0, oot_med - float(np.median(even_flux)))
    err_diff = oot_sigma * np.sqrt(1.0 / len(odd_flux) + 1.0 / len(even_flux))
    diff_sigma = float(abs(d_odd - d_even) / max(err_diff, 1e-8))
    ratio = float(min(d_odd, d_even) / max(d_odd, d_even, 1e-8))
    return diff_sigma, ratio


def _compute_secondary_eclipse_metrics(
    time: np.ndarray,
    flux: np.ndarray,
    period_days: float,
    t0: float,
    duration_days: float,
    primary_depth: float,
) -> tuple[float, float]:
    """Scan out-of-primary phases [0.15, 0.85] for secondary eclipses (EBs)."""
    phase_unit = ((time - t0) / period_days) % 1.0
    primary_half_phase = min(0.14, 1.3 * duration_days / max(period_days, 1e-6))
    oot_mask = (phase_unit > primary_half_phase) & (phase_unit < 1.0 - primary_half_phase)
    if oot_mask.sum() < 60:
        return 0.0, 0.0

    oot_med = float(np.median(flux[oot_mask]))
    oot_sigma = max(1.4826 * float(np.median(np.abs(flux[oot_mask] - oot_med))), 1e-6)
    half_win = max(0.015, 0.5 * duration_days / max(period_days, 1e-6))

    best_snr = 0.0
    best_depth = 0.0
    for center in np.linspace(0.20, 0.80, 37):
        if abs(center - 0.0) < primary_half_phase or abs(center - 1.0) < primary_half_phase:
            continue
        sec_mask = np.abs(phase_unit - center) <= half_win
        if sec_mask.sum() < 4:
            continue
        d_sec = max(0.0, oot_med - float(np.median(flux[sec_mask])))
        snr = float((d_sec / oot_sigma) * np.sqrt(sec_mask.sum()))
        if snr > best_snr:
            best_snr = snr
            best_depth = d_sec

    ratio = float(best_depth / max(primary_depth, 1e-7))
    return float(best_snr), float(np.clip(ratio, 0.0, 2.0))


def _compute_centroid_and_sap_metrics(
    plc: PreprocessedLightCurve, period_days: float, t0: float, duration_days: float, pdc_depth: float
) -> tuple[float, float, float, float, float]:
    """Compute in-transit pixel centroid shift (NEB/BEB indicator) and SAP/PDCSAP depth ratio."""
    in_tr = build_transit_mask(plc.time, period_days, t0, duration_days, pad_factor=0.9)
    local_oot = build_transit_mask(plc.time, period_days, t0, duration_days, pad_factor=3.5) & (~in_tr)
    if in_tr.sum() < 5 or local_oot.sum() < 20:
        return 0.0, 0.0, 0.0, 0.0, 1.0

    def _shift_sig(arr: np.ndarray) -> float:
        vin = arr[in_tr]
        vout = arr[local_oot]
        if not (np.isfinite(vin).any() and np.isfinite(vout).any()):
            return 0.0
        scale = max(1.4826 * float(np.nanmedian(np.abs(vout - np.nanmedian(vout)))), 1e-6)
        err = scale * np.sqrt(1.0 / len(vin) + 1.0 / len(vout))
        return float(abs(np.nanmedian(vin) - np.nanmedian(vout)) / max(err, 1e-8))

    sx = _shift_sig(plc.cx_detrended)
    sy = _shift_sig(plc.cy_detrended)
    stot = float(np.hypot(sx, sy))

    # Correlation between flux dip and radial centroid displacement near transits
    near = in_tr | local_oot
    rad_c = np.hypot(plc.cx_detrended[near], plc.cy_detrended[near])
    f_near = plc.flux[near]
    if np.std(rad_c) > 1e-8 and np.std(f_near) > 1e-8:
        corr = float(abs(np.corrcoef(f_near, rad_c)[0, 1]))
        if not np.isfinite(corr):
            corr = 0.0
    else:
        corr = 0.0

    # SAP vs PDCSAP transit depth comparison
    sap_oot = float(np.median(plc.sap_flux[local_oot]))
    sap_in = float(np.median(plc.sap_flux[in_tr]))
    sap_depth = max(0.0, sap_oot - sap_in)
    sap_pdc_ratio = float(np.clip(sap_depth / max(pdc_depth, 1e-6), 0.0, 5.0))

    return sx, sy, stot, corr, sap_pdc_ratio


def analyze_light_curve(lc: LightCurveData) -> AnalysisBundle:
    """Run full 2-pass transit-safe detrending, BLS period search, physical fit, and feature extraction."""
    # Pass 1: initial detrending & fast BLS discovery
    plc1 = preprocess_light_curve(lc, expected_max_duration_days=0.25)
    psr1 = run_period_search(plc1, fast_discovery=True)

    # Pass 2: transit-masked re-detrending with window >= 3x detected duration
    dur_est = float(np.clip(psr1.duration_days, 0.05, 0.8))
    raw_mask = build_transit_mask(lc.time, psr1.period_days, psr1.t0, dur_est, pad_factor=1.6)
    plc = preprocess_light_curve(lc, expected_max_duration_days=dur_est, in_transit_mask=raw_mask)
    psr = run_period_search(plc)
    fit = fit_physical_transit(plc, psr)

    p_best = fit.period_days
    t0_best = fit.t0
    dur_best_days = fit.duration_hr / 24.0
    depth_best = fit.depth_ppm * 1e-6

    model_flux = evaluate_transit_light_curve(
        plc.time,
        period_days=p_best,
        t0=t0_best,
        rp_rs=fit.rp_rs,
        dur14_days=dur_best_days,
        impact_b=fit.impact_b,
        baseline=1.0,
        u1=fit.u1,
        u2=fit.u2,
    )

    in_tr = build_transit_mask(plc.time, p_best, t0_best, dur_best_days, pad_factor=1.0)
    phase = ((plc.time - t0_best + 0.5 * p_best) % p_best) - 0.5 * p_best

    # In-transit morphology statistics
    in_vals = plc.flux[in_tr] - 1.0
    if len(in_vals) >= 8 and np.std(in_vals) > 1e-9:
        in_skew = float(skew(in_vals))
        in_kurt = float(kurtosis(in_vals))
    else:
        in_skew, in_kurt = 0.0, 0.0

    left_mask = in_tr & (phase < 0.0)
    right_mask = in_tr & (phase >= 0.0)
    if left_mask.sum() >= 3 and right_mask.sum() >= 3:
        rms_l = float(np.sqrt(np.mean((plc.flux[left_mask] - model_flux[left_mask]) ** 2)))
        rms_r = float(np.sqrt(np.mean((plc.flux[right_mask] - model_flux[right_mask]) ** 2)))
        sym_ratio = float(max(rms_l, rms_r) / max(min(rms_l, rms_r), 1e-8))
        sym_ratio = float(np.clip(sym_ratio, 1.0, 10.0))
    else:
        sym_ratio = 1.0

    odd_even_sig, odd_even_ratio = _compute_odd_even_metrics(plc.time, plc.flux, p_best, t0_best, dur_best_days)
    sec_snr, sec_ratio = _compute_secondary_eclipse_metrics(
        plc.time, plc.flux, p_best, t0_best, dur_best_days, depth_best
    )
    sx, sy, stot, fc_corr, sap_pdc_ratio = _compute_centroid_and_sap_metrics(
        plc, p_best, t0_best, dur_best_days, depth_best
    )

    # Lag-1 autocorrelation of detrended flux (high for coherent starspots/pulsations)
    f0 = plc.flux - np.mean(plc.flux)
    denom = float(np.dot(f0, f0))
    autocorr1 = float(np.dot(f0[:-1], f0[1:]) / denom) if denom > 1e-12 and len(f0) > 10 else 0.0

    est_rp_rjup = (
        float(9.731 * fit.rp_rs * plc.stellar_radius)
        if np.isfinite(plc.stellar_radius) and plc.stellar_radius > 0
        else float("nan")
    )

    features: Dict[str, float] = {
        "period_days": p_best,
        "bls_power": psr.bls_power,
        "bls_sde": psr.bls_sde,
        "white_snr": psr.white_snr,
        "red_noise_snr": psr.red_noise_snr,
        "red_noise_beta": psr.red_noise_beta,
        "n_transits": float(psr.n_transits),
        "in_transit_points": float(psr.in_transit_points),
        "duty_cycle": dur_best_days / max(p_best, 1e-6),
        "confidence_score": psr.confidence_score,
        "depth_ppm": fit.depth_ppm,
        "duration_hr": fit.duration_hr,
        "rp_rs": fit.rp_rs,
        "impact_b": fit.impact_b,
        "reduced_chi2": fit.reduced_chi2,
        "trap_depth_ppm": fit.trap_depth_ppm,
        "trap_duration_hr": fit.trap_duration_hr,
        "ingress_ratio": fit.ingress_ratio,
        "flat_bottom_ratio": fit.flat_bottom_ratio,
        "shape_bic_diff": fit.shape_bic_diff,
        "in_transit_skewness": in_skew,
        "in_transit_kurtosis": in_kurt,
        "transit_symmetry_ratio": sym_ratio,
        "odd_even_depth_diff_sigma": odd_even_sig,
        "odd_even_depth_ratio": odd_even_ratio,
        "secondary_eclipse_snr": sec_snr,
        "secondary_depth_ratio": sec_ratio,
        "double_period_power_ratio": psr.double_period_power_ratio,
        "half_period_power_ratio": psr.half_period_power_ratio,
        "estimated_rp_rjup": est_rp_rjup,
        "centroid_shift_x_sigma": sx,
        "centroid_shift_y_sigma": sy,
        "centroid_shift_tot_sigma": stot,
        "flux_centroid_corr": fc_corr,
        "sap_vs_pdc_depth_ratio": sap_pdc_ratio,
        "crowdsap": plc.crowdsap,
        "flfrcsap": plc.flfrcsap,
        "cdpp_2hr_ppm": plc.cdpp_2hr_ppm,
        "oot_std_ppm": plc.oot_std_ppm,
        "oot_mad_ppm": plc.oot_mad_ppm,
        "rms_before_after_ratio": plc.rms_before_after_ratio,
        "positive_excursion_ratio": plc.positive_excursion_ratio,
        "ls_max_power": psr.ls_max_power,
        "ls_to_bls_ratio": psr.ls_to_bls_ratio,
        "autocorr_lag1": autocorr1,
        "teff": plc.teff,
        "stellar_radius": plc.stellar_radius,
        "tmag": plc.tmag,
    }

    return AnalysisBundle(plc=plc, psr=psr, fit=fit, features=features, model_flux=model_flux)
