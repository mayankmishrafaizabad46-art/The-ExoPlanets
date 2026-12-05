"""Physical limb-darkened and trapezoidal transit model fitting with uncertainty estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import least_squares

from src.features.period_search import PeriodSearchResult
from src.preprocessing.detrender import PreprocessedLightCurve, build_transit_mask

# Precompute 18-point Gauss-Legendre nodes/weights on [0, 1] for fast exact chord quadrature
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(18)
_GL_X = 0.5 * (_GL_NODES + 1.0)
_GL_W = 0.5 * _GL_WEIGHTS


def estimate_tess_limb_darkening(teff: float) -> Tuple[float, float]:
    """Approximate quadratic limb-darkening coefficients (u1, u2) for the TESS bandpass."""
    if not np.isfinite(teff):
        return 0.35, 0.25
    t = float(np.clip(teff, 3000.0, 9000.0))
    # Smooth empirical trend for TESS T-band dwarfs (Claret 2017 approximation)
    u1 = float(np.clip(0.55 - 0.000045 * (t - 4000.0), 0.15, 0.65))
    u2 = float(np.clip(0.18 + 0.000020 * (t - 4000.0), 0.10, 0.35))
    return u1, u2


def limb_darkened_flux_drop(
    z: np.ndarray, k: float, u1: float = 0.35, u2: float = 0.25
) -> np.ndarray:
    """Compute exact fractional flux blocked by an opaque disk of radius k=Rp/R* at separation z."""
    z = np.asarray(z, dtype=np.float64)
    drop = np.zeros_like(z)
    occ = (z < 1.0 + k) & (k > 0.0)
    if not occ.any():
        return drop

    z_occ = np.maximum(z[occ], 1e-9)
    r_min = np.maximum(0.0, z_occ - k)
    r_max = np.minimum(1.0, z_occ + k)
    valid = r_max > r_min
    if not valid.any():
        return drop

    # Map Gauss-Legendre quadrature nodes onto [r_min, r_max] for each cadence
    half_span = 0.5 * (r_max[:, None] - r_min[:, None])
    mid = 0.5 * (r_max[:, None] + r_min[:, None])
    r = mid + half_span * _GL_X[None, :]  # (M, 36)
    r = np.clip(r, 1e-8, 1.0 - 1e-10)

    mu = np.sqrt(1.0 - r * r)
    intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2

    # Covered angle 2*alpha(r)
    z_col = z_occ[:, None]
    cos_arg = (r * r + z_col * z_col - k * k) / (2.0 * r * z_col)
    full_cov = (r + z_col) <= k
    alpha = np.where(full_cov, np.pi, np.arccos(np.clip(cos_arg, -1.0, 1.0)))

    integrand = 2.0 * alpha * r * intensity
    blocked = np.sum(integrand * _GL_W[None, :], axis=1) * (r_max - r_min)
    total_flux = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)
    drop[occ] = np.clip(blocked / total_flux, 0.0, 1.0)
    return drop


def evaluate_transit_light_curve(
    time: np.ndarray,
    period_days: float,
    t0: float,
    rp_rs: float,
    dur14_days: float,
    impact_b: float,
    baseline: float = 1.0,
    u1: float = 0.35,
    u2: float = 0.25,
) -> np.ndarray:
    """Evaluate a limb-darkened circular-orbit transit light curve at arbitrary timestamps."""
    phase = ((time - t0 + 0.5 * period_days) % period_days) - 0.5 * period_days
    theta = 2.0 * np.pi * phase / max(period_days, 1e-6)
    half_theta_dur = np.pi * np.clip(dur14_days / max(period_days, 1e-6), 1e-4, 0.45)

    # Geometric conversion from (T14, b, k) to sky-projected separation z(t)
    chord_sq = max(1e-6, (1.0 + rp_rs) ** 2 - impact_b ** 2)
    a_rs = np.sqrt(chord_sq) / max(np.sin(half_theta_dur), 1e-6)

    # Only compute flux drop on the near side of the orbit (|phase| < 0.25*P)
    near_side = np.abs(phase) < 0.25 * period_days
    model = np.full_like(time, baseline, dtype=np.float64)
    if near_side.any():
        x_proj = a_rs * np.sin(theta[near_side])
        z = np.sqrt(impact_b ** 2 + x_proj ** 2)
        drop = limb_darkened_flux_drop(z, rp_rs, u1=u1, u2=u2)
        model[near_side] = baseline * (1.0 - drop)
    return model


def _trapezoid_model(
    phase_days: np.ndarray, t0_off: float, dur14: float, depth: float, ingress_frac: float, baseline: float
) -> np.ndarray:
    """Symmetric trapezoidal transit dip parameterized by duration and ingress fraction tau/T14."""
    tau = np.clip(ingress_frac, 0.01, 0.495) * dur14
    half_t14 = 0.5 * dur14
    half_t23 = max(0.0, half_t14 - tau)
    dt = np.abs(phase_days - t0_off)
    drop = np.zeros_like(dt)
    in_flat = dt <= half_t23
    in_slope = (dt > half_t23) & (dt < half_t14)
    drop[in_flat] = depth
    if tau > 1e-7:
        drop[in_slope] = depth * (half_t14 - dt[in_slope]) / tau
    return baseline - drop


@dataclass
class PhysicalFitResult:
    """Fitted physical transit parameters, uncertainties, and morphology diagnostics."""

    period_days: float
    period_err_days: float
    t0: float
    t0_err: float
    duration_hr: float
    duration_err_hr: float
    depth_ppm: float
    depth_err_ppm: float
    rp_rs: float
    rp_rs_err: float
    impact_b: float
    impact_b_err: float
    reduced_chi2: float
    trap_depth_ppm: float
    trap_duration_hr: float
    ingress_ratio: float
    flat_bottom_ratio: float
    shape_bic_diff: float  # BIC(V-shape) - BIC(U-shape); positive favors U-shaped planet transit
    u1: float
    u2: float


def fit_physical_transit(
    plc: PreprocessedLightCurve,
    psr: PeriodSearchResult,
) -> PhysicalFitResult:
    """Fit trapezoidal morphology + quadratic limb-darkened physical transit model."""
    time = plc.time
    flux = plc.flux
    err = np.where(np.isfinite(plc.flux_err) & (plc.flux_err > 0), plc.flux_err, plc.oot_mad_ppm * 1e-6)
    u1, u2 = estimate_tess_limb_darkening(plc.teff)

    p_init = float(psr.period_days)
    t0_init = float(psr.t0)
    dur_init = float(np.clip(psr.duration_days, 0.02, 0.45 * p_init))
    depth_init = float(np.clip(psr.depth_ppm * 1e-6, 5e-5, 0.5))

    # Window data around all transits (+- 1.8x duration) for crisp local fitting
    fit_mask = build_transit_mask(time, p_init, t0_init, dur_init, pad_factor=3.6)
    if fit_mask.sum() < 25:
        fit_mask = np.ones(len(time), dtype=bool)

    t_fit = time[fit_mask]
    y_fit = flux[fit_mask]
    e_fit = err[fit_mask]
    phase = ((t_fit - t0_init + 0.5 * p_init) % p_init) - 0.5 * p_init

    # Stage 1: Trapezoidal fit + U-vs-V BIC comparison
    def _res_trap(params: np.ndarray) -> np.ndarray:
        return (_trapezoid_model(phase, *params) - y_fit) / e_fit

    x0_trap = np.array([0.0, dur_init, depth_init, 0.15])
    lo_trap = np.array([-0.5 * dur_init, 0.01, 1e-6, 0.01])
    hi_trap = np.array([0.5 * dur_init, min(0.6 * p_init, 4.0 * dur_init), 0.8, 0.49])
    # Append baseline=1.0
    x0_trap = np.append(x0_trap, 1.0)
    lo_trap = np.append(lo_trap, 0.98)
    hi_trap = np.append(hi_trap, 1.02)

    trap_fit = least_squares(_res_trap, x0_trap, bounds=(lo_trap, hi_trap), loss="soft_l1", f_scale=2.0, max_nfev=150)
    t_off, t_dur, t_dep, t_ing, _ = trap_fit.x

    # U-shape (ingress_frac=0.10) vs V-shape (ingress_frac=0.49) BIC comparison
    def _res_fixed_ing(p_sub: np.ndarray, ing_fixed: float) -> np.ndarray:
        return (_trapezoid_model(phase, p_sub[0], p_sub[1], p_sub[2], ing_fixed, p_sub[3]) - y_fit) / e_fit

    res_u = least_squares(
        _res_fixed_ing,
        [t_off, t_dur, t_dep, 1.0],
        args=(0.10,),
        bounds=([lo_trap[0], lo_trap[1], lo_trap[2], 0.98], [hi_trap[0], hi_trap[1], hi_trap[2], 1.02]),
        max_nfev=80,
    )
    res_v = least_squares(
        _res_fixed_ing,
        [t_off, t_dur, t_dep, 1.0],
        args=(0.49,),
        bounds=([lo_trap[0], lo_trap[1], lo_trap[2], 0.98], [hi_trap[0], hi_trap[1], hi_trap[2], 1.02]),
        max_nfev=80,
    )
    chi2_u = float(np.sum(res_u.fun ** 2))
    chi2_v = float(np.sum(res_v.fun ** 2))
    shape_bic_diff = float(chi2_v - chi2_u)

    # Stage 2: Physical quadratic limb-darkened model fit [period, t0, rp_rs, dur14, b, baseline]
    k_init = float(np.clip(np.sqrt(max(t_dep, 1e-5)), 0.005, 0.65))
    dur_phys_init = float(np.clip(t_dur, 0.015, 0.45 * p_init))
    t0_phys_init = t0_init + t_off

    # Skip expensive 6-D nonlinear quadrature optimization on pure noise (no dip candidate)
    if psr.bls_sde < 4.0 and psr.white_snr < 4.0:
        return PhysicalFitResult(
            period_days=float(p_init),
            period_err_days=float(0.01 * p_init),
            t0=float(t0_phys_init),
            t0_err=float(0.25 * dur_phys_init),
            duration_hr=float(dur_phys_init * 24.0),
            duration_err_hr=float(0.25 * dur_phys_init * 24.0),
            depth_ppm=float(t_dep * 1e6),
            depth_err_ppm=float(plc.oot_mad_ppm / np.sqrt(max(1, psr.in_transit_points))),
            rp_rs=float(k_init),
            rp_rs_err=float(0.5 * k_init),
            impact_b=0.5,
            impact_b_err=0.4,
            reduced_chi2=1.0,
            trap_depth_ppm=float(t_dep * 1e6),
            trap_duration_hr=float(t_dur * 24.0),
            ingress_ratio=float(t_ing),
            flat_bottom_ratio=float(max(0.0, 1.0 - 2.0 * t_ing)),
            shape_bic_diff=shape_bic_diff,
            u1=u1,
            u2=u2,
        )

    p_tol = max(0.01 * p_init, 0.02)

    x0_phys = np.array([p_init, t0_phys_init, k_init, dur_phys_init, 0.3, 1.0])
    lo_phys = np.array([max(0.2, p_init - p_tol), t0_phys_init - 0.5 * dur_phys_init, 0.003, 0.01, 0.0, 0.98])
    hi_phys = np.array([p_init + p_tol, t0_phys_init + 0.5 * dur_phys_init, 0.75, min(0.55 * p_init, 3.0 * dur_phys_init), 0.95, 1.02])
    x0_phys = np.clip(x0_phys, lo_phys + 1e-6, hi_phys - 1e-6)

    def _res_phys(theta: np.ndarray) -> np.ndarray:
        pred = evaluate_transit_light_curve(
            t_fit,
            period_days=theta[0],
            t0=theta[1],
            rp_rs=theta[2],
            dur14_days=theta[3],
            impact_b=theta[4],
            baseline=theta[5],
            u1=u1,
            u2=u2,
        )
        return (pred - y_fit) / e_fit

    phys_fit = least_squares(_res_phys, x0_phys, bounds=(lo_phys, hi_phys), loss="soft_l1", f_scale=2.5, max_nfev=65)
    p_best, t0_best, k_best, dur_best, b_best, base_best = phys_fit.x

    # Covariance matrix and red-noise beta uncertainty scaling (Pont et al. 2006)
    dof = max(1, len(y_fit) - len(phys_fit.x))
    chi2 = float(np.sum(phys_fit.fun ** 2))
    red_chi2 = chi2 / dof
    s_sq = max(1.0, red_chi2)  # Inflate by reduced chi2 if errors underestimated

    jac = phys_fit.jac
    try:
        jtj_inv = np.linalg.pinv(jac.T @ jac)
        cov = jtj_inv * s_sq
        errs = np.sqrt(np.maximum(np.diag(cov), 0.0)) * max(1.0, psr.red_noise_beta)
    except Exception:
        cov = np.zeros((6, 6))
        errs = np.array([1e-3, 1e-3, 0.01, 0.01, 0.2, 1e-4])

    # Mid-transit limb-darkened depth and propagated error via delta method
    def _central_depth(k_val: float, b_val: float) -> float:
        return float(limb_darkened_flux_drop(np.array([b_val]), k_val, u1=u1, u2=u2)[0])

    depth_best = _central_depth(k_best, b_best)
    eps = 1e-4
    dd_dk = (_central_depth(k_best + eps, b_best) - _central_depth(max(1e-4, k_best - eps), b_best)) / (2.0 * eps)
    dd_db = (_central_depth(k_best, min(0.99, b_best + eps)) - _central_depth(k_best, max(0.0, b_best - eps))) / (2.0 * eps)
    grad = np.array([dd_dk, dd_db])
    cov_kb = cov[np.ix_([2, 4], [2, 4])]
    depth_var = float(grad @ cov_kb @ grad)
    depth_err = float(np.sqrt(max(depth_var, 0.0)) * max(1.0, psr.red_noise_beta))
    if not np.isfinite(depth_err) or depth_err <= 0:
        depth_err = float(plc.oot_mad_ppm * 1e-6 / np.sqrt(max(1, psr.in_transit_points))) * max(1.0, psr.red_noise_beta)

    return PhysicalFitResult(
        period_days=float(p_best),
        period_err_days=float(errs[0]),
        t0=float(t0_best),
        t0_err=float(errs[1]),
        duration_hr=float(dur_best * 24.0),
        duration_err_hr=float(errs[3] * 24.0),
        depth_ppm=float(depth_best * 1e6),
        depth_err_ppm=float(depth_err * 1e6),
        rp_rs=float(k_best),
        rp_rs_err=float(errs[2]),
        impact_b=float(b_best),
        impact_b_err=float(errs[4]),
        reduced_chi2=float(red_chi2),
        trap_depth_ppm=float(t_dep * 1e6),
        trap_duration_hr=float(t_dur * 24.0),
        ingress_ratio=float(t_ing),
        flat_bottom_ratio=float(max(0.0, 1.0 - 2.0 * t_ing)),
        shape_bic_diff=shape_bic_diff,
        u1=u1,
        u2=u2,
    )
