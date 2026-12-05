"""Transit-safe light-curve preprocessing, detrending, and noise characterization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from src.config import DETREND_MIN_WINDOW_RATIO
from src.data.fits_loader import LightCurveData


@dataclass
class PreprocessedLightCurve:
    """Normalized, outlier-clipped, and transit-safely detrended light curve."""

    tic_id: int
    sector: int
    time: np.ndarray
    flux: np.ndarray  # Detrended relative PDCSAP flux (centered around 1.0)
    flux_err: np.ndarray
    sap_flux: np.ndarray  # Detrended relative SAP flux (centered around 1.0)
    raw_norm_flux: np.ndarray  # Normalized PDCSAP before detrending
    trend: np.ndarray
    cx_detrended: np.ndarray  # Detrended MOM_CENTR1 (pixels)
    cy_detrended: np.ndarray  # Detrended MOM_CENTR2 (pixels)
    detrend_window_days: float
    cdpp_2hr_ppm: float
    oot_std_ppm: float
    oot_mad_ppm: float
    rms_before_after_ratio: float
    positive_excursion_ratio: float
    crowdsap: float
    flfrcsap: float
    teff: float
    stellar_radius: float
    stellar_logg: float
    tmag: float


def _split_segments(time: np.ndarray, gap_days: float = 0.4) -> list[slice]:
    """Split sorted timestamps into contiguous orbital segments separated by gaps."""
    if len(time) == 0:
        return []
    gaps = np.where(np.diff(time) > gap_days)[0] + 1
    bounds = np.concatenate(([0], gaps, [len(time)]))
    return [slice(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]


def _estimate_segment_trend(
    t_seg: np.ndarray,
    y_seg: np.ndarray,
    window_days: float,
    in_transit_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate smooth stellar continuum per contiguous segment without flattening transits."""
    n = len(t_seg)
    if n < 15:
        return np.full(n, np.nanmedian(y_seg))

    dt = float(np.median(np.diff(t_seg)))
    dt = max(dt, 1.0 / 1440.0)
    win_pts = int(round(window_days / dt))
    win_pts = max(win_pts, 31)
    if win_pts % 2 == 0:
        win_pts += 1
    win_pts = min(win_pts, n if n % 2 == 1 else max(3, n - 1))

    y_work = y_seg.copy()
    if in_transit_mask is not None and (~in_transit_mask).sum() >= 15:
        oot = ~in_transit_mask
        y_work[in_transit_mask] = np.interp(
            t_seg[in_transit_mask], t_seg[oot], y_seg[oot]
        )

    med_trend = median_filter(y_work, size=win_pts, mode="nearest")
    smooth_sigma = max(5.0, win_pts / 6.0)
    trend = gaussian_filter1d(med_trend, sigma=smooth_sigma, mode="nearest")
    # Guard against zeros
    med_val = float(np.nanmedian(y_work)) if np.isfinite(np.nanmedian(y_work)) else 1.0
    trend = np.where(np.isfinite(trend) & (trend > 0), trend, med_val)
    return trend


def _mask_single_point_dropouts(flux: np.ndarray, sigma_thresh: float = 12.0) -> np.ndarray:
    """Identify isolated single-cadence cosmic-ray dropouts without touching real transits."""
    if len(flux) < 5:
        return np.ones(len(flux), dtype=bool)
    local_med = median_filter(flux, size=11, mode="nearest")
    resid = flux - local_med
    mad = float(np.median(np.abs(resid)))
    scale = max(1.4826 * mad, 1e-8)

    # An isolated dropout is >12 sigma below local median while both neighbors are within 3 sigma
    left_ok = np.abs(np.roll(resid, 1)) < 3.5 * scale
    right_ok = np.abs(np.roll(resid, -1)) < 3.5 * scale
    isolated_drop = (resid < -sigma_thresh * scale) & left_ok & right_ok
    isolated_drop[0] = False
    isolated_drop[-1] = False
    return ~isolated_drop


def compute_cdpp_2hr_ppm(time: np.ndarray, rel_flux: np.ndarray) -> float:
    """Estimate 2-hour Combined Differential Photometric Precision (CDPP) in ppm."""
    if len(time) < 60:
        return float("nan")
    dt_hr = float(np.median(np.diff(time))) * 24.0
    pts_per_2hr = max(3, int(round(2.0 / max(dt_hr, 1e-3))))
    n_bins = len(rel_flux) // pts_per_2hr
    if n_bins < 10:
        return float(1.4826 * np.median(np.abs(rel_flux - 1.0)) * 1e6)
    trimmed = rel_flux[: n_bins * pts_per_2hr].reshape(n_bins, pts_per_2hr)
    binned = np.nanmedian(trimmed, axis=1)
    diff = np.diff(binned) / np.sqrt(2.0)
    return float(1.4826 * np.nanmedian(np.abs(diff - np.nanmedian(diff))) * 1e6)


def preprocess_light_curve(
    lc: LightCurveData,
    expected_max_duration_days: float = 0.25,
    in_transit_mask: Optional[np.ndarray] = None,
    edge_trim_days: float = 0.12,
) -> PreprocessedLightCurve:
    """Normalize, clip positive flares/isolated dropouts, and detrend safely.

    Enforces DETREND_MIN_WINDOW_RATIO (>= 3x expected transit duration) so planetary
    dips are preserved without flattening. Trims short scattered-light ramps near
    orbital segment edges when segments span > 2.5 days.
    """
    window_days = max(0.75, DETREND_MIN_WINDOW_RATIO * expected_max_duration_days)

    time = lc.time.copy()
    pdc_med = float(np.nanmedian(lc.pdcsap_flux))
    if not np.isfinite(pdc_med) or pdc_med <= 0:
        pdc_med = 1.0
    raw_norm = lc.pdcsap_flux / pdc_med
    raw_err = lc.pdcsap_flux_err / pdc_med

    sap_med = float(np.nanmedian(lc.sap_flux))
    if not np.isfinite(sap_med) or sap_med <= 0:
        sap_med = pdc_med
    sap_norm = lc.sap_flux / sap_med

    # Remove isolated single-point negative dropouts and segment-edge scattered-light ramps
    keep_mask = _mask_single_point_dropouts(raw_norm)
    if edge_trim_days > 0:
        for seg in _split_segments(time, gap_days=0.4):
            t_seg = time[seg]
            if len(t_seg) > 100 and (t_seg[-1] - t_seg[0]) > 2.5:
                edge_bad = (t_seg - t_seg[0] < edge_trim_days) | (t_seg[-1] - t_seg < edge_trim_days)
                keep_mask[seg] &= ~edge_bad
    if keep_mask.sum() < 200:
        keep_mask = _mask_single_point_dropouts(raw_norm)
    if in_transit_mask is not None and len(in_transit_mask) == len(time):
        t_mask_cur = in_transit_mask[keep_mask]
    else:
        t_mask_cur = None

    time = time[keep_mask]
    raw_norm = raw_norm[keep_mask]
    raw_err = raw_err[keep_mask]
    sap_norm = sap_norm[keep_mask]
    cx = lc.mom_centr1[keep_mask]
    cy = lc.mom_centr2[keep_mask]

    segments = _split_segments(time, gap_days=0.4)
    trend = np.ones_like(raw_norm)
    sap_trend = np.ones_like(sap_norm)
    cx_trend = np.zeros_like(cx)
    cy_trend = np.zeros_like(cy)

    for seg in segments:
        seg_tmask = t_mask_cur[seg] if t_mask_cur is not None else None
        trend[seg] = _estimate_segment_trend(time[seg], raw_norm[seg], window_days, seg_tmask)
        sap_trend[seg] = _estimate_segment_trend(time[seg], sap_norm[seg], window_days, seg_tmask)
        if np.isfinite(cx[seg]).sum() > 20:
            cx_med = float(np.nanmedian(cx[seg]))
            cx_fill = np.where(np.isfinite(cx[seg]), cx[seg], cx_med)
            cx_trend[seg] = _estimate_segment_trend(time[seg], cx_fill - cx_med + 100.0, window_days, seg_tmask) + cx_med - 100.0
        if np.isfinite(cy[seg]).sum() > 20:
            cy_med = float(np.nanmedian(cy[seg]))
            cy_fill = np.where(np.isfinite(cy[seg]), cy[seg], cy_med)
            cy_trend[seg] = _estimate_segment_trend(time[seg], cy_fill - cy_med + 100.0, window_days, seg_tmask) + cy_med - 100.0

    rel_flux = raw_norm / trend
    rel_err = raw_err / trend
    rel_sap = sap_norm / sap_trend

    # Asymmetric upward-only flare clipping (>4.5 sigma above 1.0, never clipping dips)
    mad_scale = max(1.4826 * float(np.median(np.abs(rel_flux - np.median(rel_flux)))), 1e-6)
    non_flare = rel_flux <= (1.0 + 4.5 * mad_scale)
    if non_flare.sum() >= 300:
        time = time[non_flare]
        rel_flux = rel_flux[non_flare]
        rel_err = rel_err[non_flare]
        rel_sap = rel_sap[non_flare]
        raw_norm = raw_norm[non_flare]
        trend = trend[non_flare]
        cx = cx[non_flare]
        cy = cy[non_flare]
        cx_trend = cx_trend[non_flare]
        cy_trend = cy_trend[non_flare]

    # Re-center median to 1.0
    med_rel = float(np.nanmedian(rel_flux))
    rel_flux = rel_flux / med_rel
    rel_err = rel_err / med_rel
    rel_sap = rel_sap / float(np.nanmedian(rel_sap))

    cx_det = np.where(np.isfinite(cx) & np.isfinite(cx_trend), cx - cx_trend, 0.0)
    cy_det = np.where(np.isfinite(cy) & np.isfinite(cy_trend), cy - cy_trend, 0.0)

    oot_std_ppm = float(np.nanstd(rel_flux) * 1e6)
    oot_mad_ppm = float(1.4826 * np.nanmedian(np.abs(rel_flux - 1.0)) * 1e6)
    raw_mad_ppm = float(1.4826 * np.nanmedian(np.abs(raw_norm - np.nanmedian(raw_norm))) * 1e6)
    rms_ratio = raw_mad_ppm / max(oot_mad_ppm, 1.0)

    upper_tail = float(np.nanpercentile(rel_flux - 1.0, 99.5))
    lower_tail = float(np.nanpercentile(1.0 - rel_flux, 99.5))
    pos_exc_ratio = upper_tail / max(lower_tail, 1e-7)

    return PreprocessedLightCurve(
        tic_id=lc.tic_id,
        sector=lc.sector,
        time=time,
        flux=rel_flux,
        flux_err=rel_err,
        sap_flux=rel_sap,
        raw_norm_flux=raw_norm,
        trend=trend,
        cx_detrended=cx_det,
        cy_detrended=cy_det,
        detrend_window_days=window_days,
        cdpp_2hr_ppm=compute_cdpp_2hr_ppm(time, rel_flux),
        oot_std_ppm=oot_std_ppm,
        oot_mad_ppm=oot_mad_ppm,
        rms_before_after_ratio=rms_ratio,
        positive_excursion_ratio=pos_exc_ratio,
        crowdsap=lc.crowdsap,
        flfrcsap=lc.flfrcsap,
        teff=lc.teff,
        stellar_radius=lc.stellar_radius,
        stellar_logg=lc.stellar_logg,
        tmag=lc.tmag,
    )


def build_transit_mask(
    time: np.ndarray, period_days: float, t0: float, duration_days: float, pad_factor: float = 1.5
) -> np.ndarray:
    """Boolean mask of cadences falling inside [t0 - pad*dur/2, t0 + pad*dur/2] modulo period."""
    if not (np.isfinite(period_days) and period_days > 0 and np.isfinite(t0) and np.isfinite(duration_days)):
        return np.zeros(len(time), dtype=bool)
    phase = ((time - t0 + 0.5 * period_days) % period_days) - 0.5 * period_days
    return np.abs(phase) <= 0.5 * pad_factor * duration_days
