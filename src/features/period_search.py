"""BLS periodic dip detection, harmonic alias checks, red-noise SNR, and Lomb-Scargle variability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares, LombScargle

from src.config import (
    BLS_MAX_PERIOD_DAYS,
    BLS_MIN_PERIOD_DAYS,
    DIP_DETECTION_SDE_THRESHOLD,
    DIP_DETECTION_SNR_THRESHOLD,
)
from src.preprocessing.detrender import PreprocessedLightCurve, build_transit_mask


@dataclass
class PeriodSearchResult:
    """Outputs of BLS periodic dip search and variability periodogram."""

    period_days: float
    t0: float
    duration_days: float
    depth_ppm: float
    bls_power: float
    bls_sde: float
    white_snr: float
    red_noise_beta: float
    red_noise_snr: float
    n_transits: int
    in_transit_points: int
    duty_cycle: float
    double_period_power_ratio: float
    half_period_power_ratio: float
    ls_max_power: float
    ls_best_period_days: float
    ls_to_bls_ratio: float
    dip_detected: bool
    confidence_score: float
    significance_sigma: float
    period_grid: np.ndarray
    power_grid: np.ndarray


def compute_red_noise_beta(
    time: np.ndarray, flux: np.ndarray, in_transit_mask: np.ndarray, duration_days: float
) -> float:
    """Estimate Pont et al. (2006) correlated red-noise inflation factor beta >= 1.0."""
    oot_flux = flux[~in_transit_mask] - 1.0
    if len(oot_flux) < 100:
        return 1.0
    dt = float(np.median(np.diff(time)))
    pts_bin = max(2, int(round(max(duration_days, 0.04) / max(dt, 1e-4))))
    n_bins = len(oot_flux) // pts_bin
    if n_bins < 8:
        return 1.0

    sigma1 = 1.4826 * float(np.median(np.abs(oot_flux - np.median(oot_flux))))
    if sigma1 <= 0:
        return 1.0

    trimmed = oot_flux[: n_bins * pts_bin].reshape(n_bins, pts_bin)
    bin_means = np.mean(trimmed, axis=1)
    sigma_n = float(np.std(bin_means, ddof=1))
    expected = (sigma1 / np.sqrt(pts_bin)) * np.sqrt(n_bins / max(1, n_bins - 1))
    beta = sigma_n / max(expected, 1e-10)
    return float(np.clip(beta, 1.0, 10.0))


def _count_observed_transits(
    time: np.ndarray, period_days: float, t0: float, duration_days: float
) -> int:
    """Count distinct orbital epochs that have actual in-transit cadences."""
    if period_days <= 0 or not np.isfinite(period_days):
        return 0
    in_tr = build_transit_mask(time, period_days, t0, duration_days, pad_factor=1.0)
    if not in_tr.any():
        return 0
    epochs = np.round((time[in_tr] - t0) / period_days).astype(int)
    unique_epochs, counts = np.unique(epochs, return_counts=True)
    return int((counts >= 3).sum())


def run_period_search(
    plc: PreprocessedLightCurve,
    min_period: float = BLS_MIN_PERIOD_DAYS,
    max_period: float = BLS_MAX_PERIOD_DAYS,
    fast_discovery: bool = False,
) -> PeriodSearchResult:
    """Run Box Least Squares transit search and Lomb-Scargle sinusoidal check."""
    time = plc.time
    flux = plc.flux
    flux_err = plc.flux_err
    t_span = float(time[-1] - time[0])
    max_p = min(max_period, max(min_period + 0.5, 0.85 * t_span))

    durations = (
        np.array([0.04, 0.08, 0.14, 0.22])
        if fast_discovery
        else np.array([0.03, 0.06, 0.10, 0.15, 0.21, 0.28])
    )
    durations = durations[durations < 0.45 * min_period]
    if len(durations) == 0:
        durations = np.array([0.04, 0.08, 0.12])

    bls = BoxLeastSquares(time, flux, dy=flux_err)
    freq_factor = 1.0 if fast_discovery else 1.5
    max_grid = 2200 if fast_discovery else 4500
    pgrid = bls.autoperiod(durations, minimum_period=min_period, maximum_period=max_p, frequency_factor=freq_factor)
    if len(pgrid) > max_grid:
        idx = np.linspace(0, len(pgrid) - 1, max_grid, dtype=int)
        pgrid = pgrid[idx]

    res = bls.power(pgrid, durations, objective="snr")
    powers = np.nan_to_num(np.asarray(res.power, dtype=np.float64), nan=0.0)

    best_idx = int(np.argmax(powers))
    best_period = float(res.period[best_idx])
    best_t0 = float(res.transit_time[best_idx])
    best_dur = float(res.duration[best_idx])
    best_depth = float(max(0.0, res.depth[best_idx]))
    best_power = float(powers[best_idx])

    med_p = float(np.median(powers))
    mad_p = max(1.4826 * float(np.median(np.abs(powers - med_p))), 1e-6)
    bls_sde = float((best_power - med_p) / mad_p)

    # Check 2P and P/2 harmonic powers
    double_ratio = 0.0
    if 2.0 * best_period <= max_p:
        p2_res = bls.power(np.array([2.0 * best_period]), durations, objective="snr")
        double_ratio = float(p2_res.power[0]) / max(best_power, 1e-8)

    half_ratio = 0.0
    if 0.5 * best_period >= min_period:
        ph_res = bls.power(np.array([0.5 * best_period]), durations[durations < 0.22 * best_period] if (durations < 0.22 * best_period).any() else np.array([0.03]), objective="snr")
        half_ratio = float(ph_res.power[0]) / max(best_power, 1e-8)

    in_tr = build_transit_mask(time, best_period, best_t0, best_dur, pad_factor=1.0)
    oot = ~build_transit_mask(time, best_period, best_t0, best_dur, pad_factor=2.0)
    n_in = int(in_tr.sum())
    n_transits = _count_observed_transits(time, best_period, best_t0, best_dur)

    oot_flux = flux[oot] if oot.sum() > 50 else flux
    oot_sigma = max(1.4826 * float(np.median(np.abs(oot_flux - np.median(oot_flux)))), 1e-6)
    measured_depth = max(0.0, float(np.median(oot_flux) - np.median(flux[in_tr]))) if n_in >= 3 else best_depth
    depth_ppm = measured_depth * 1e6

    white_snr = float((measured_depth / oot_sigma) * np.sqrt(max(1, n_in)))
    beta = compute_red_noise_beta(time, flux, ~oot, best_dur)
    red_snr = float(white_snr / beta)

    # Lomb-Scargle sinusoidal variability check (skip on fast Pass 1 discovery)
    if fast_discovery:
        ls_max = 0.0
        ls_best_p = best_period
        ls_to_bls = 0.0
    else:
        step = max(1, len(time) // 2000)
        ls = LombScargle(time[::step], flux[::step] - 1.0)
        freq, ls_power = ls.autopower(
            minimum_frequency=1.0 / max_p, maximum_frequency=1.0 / min_period, samples_per_peak=3
        )
        ls_max = float(np.nanmax(ls_power)) if len(ls_power) else 0.0
        ls_best_p = float(1.0 / freq[int(np.argmax(ls_power))]) if len(ls_power) else best_period
        ls_to_bls = ls_max / max(best_power / max(1.0, np.sqrt(len(time)) * 0.05), 1e-4)

    dip_detected = bool(
        (bls_sde >= DIP_DETECTION_SDE_THRESHOLD)
        and (red_snr >= DIP_DETECTION_SNR_THRESHOLD)
        and (n_transits >= 2)
    )
    significance_sigma = float(min(red_snr, max(0.0, bls_sde)))
    # Smooth calibrated confidence score in [0, 1] combining SDE, red-noise SNR, and >=2 transits
    raw_z = 0.45 * (red_snr - 5.0) + 0.35 * (bls_sde - 5.5) + (0.5 if n_transits >= 2 else -2.0)
    confidence_score = float(1.0 / (1.0 + np.exp(-np.clip(raw_z, -20.0, 20.0))))

    return PeriodSearchResult(
        period_days=best_period,
        t0=best_t0,
        duration_days=best_dur,
        depth_ppm=depth_ppm,
        bls_power=best_power,
        bls_sde=bls_sde,
        white_snr=white_snr,
        red_noise_beta=beta,
        red_noise_snr=red_snr,
        n_transits=n_transits,
        in_transit_points=n_in,
        duty_cycle=best_dur / max(best_period, 1e-6),
        double_period_power_ratio=double_ratio,
        half_period_power_ratio=half_ratio,
        ls_max_power=ls_max,
        ls_best_period_days=ls_best_p,
        ls_to_bls_ratio=ls_to_bls,
        dip_detected=dip_detected,
        confidence_score=confidence_score,
        significance_sigma=significance_sigma,
        period_grid=np.asarray(res.period, dtype=np.float64),
        power_grid=powers,
    )
