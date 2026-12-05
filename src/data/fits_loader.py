"""TESS 2-minute cadence FITS light-curve loader and quality filter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from astropy.io import fits


@dataclass
class LightCurveData:
    """Structured container for raw and SAP/PDCSAP TESS light-curve arrays and metadata."""

    tic_id: int
    sector: int
    time: np.ndarray
    pdcsap_flux: np.ndarray
    pdcsap_flux_err: np.ndarray
    sap_flux: np.ndarray
    sap_flux_err: np.ndarray
    mom_centr1: np.ndarray
    mom_centr2: np.ndarray
    crowdsap: float
    flfrcsap: float
    teff: float
    stellar_radius: float
    stellar_logg: float
    tmag: float
    file_path: Optional[str] = None


def load_tess_fits(fits_path: str | Path, min_valid_points: int = 500) -> Optional[LightCurveData]:
    """Load a TESS _lc.fits file, applying standard quality and finiteness filtering."""
    path = Path(fits_path)
    if not path.exists():
        return None

    with fits.open(path, memmap=False) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header
        data = hdul[1].data

        time = np.asarray(data["TIME"], dtype=np.float64)
        pdc = np.asarray(data["PDCSAP_FLUX"], dtype=np.float64)
        pdc_err = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=np.float64)
        sap = np.asarray(data["SAP_FLUX"], dtype=np.float64)
        sap_err = np.asarray(data["SAP_FLUX_ERR"], dtype=np.float64)
        quality = np.asarray(data["QUALITY"], dtype=np.int64)

        col_names = set(data.columns.names)
        if "MOM_CENTR1" in col_names and "MOM_CENTR2" in col_names:
            cx = np.asarray(data["MOM_CENTR1"], dtype=np.float64)
            cy = np.asarray(data["MOM_CENTR2"], dtype=np.float64)
        elif "PSF_CENTR1" in col_names and "PSF_CENTR2" in col_names:
            cx = np.asarray(data["PSF_CENTR1"], dtype=np.float64)
            cy = np.asarray(data["PSF_CENTR2"], dtype=np.float64)
        else:
            cx = np.full_like(time, np.nan)
            cy = np.full_like(time, np.nan)

        # Fallback to SAP if PDCSAP is predominantly NaN
        if np.isfinite(pdc).sum() < min_valid_points and np.isfinite(sap).sum() >= min_valid_points:
            pdc = sap.copy()
            pdc_err = sap_err.copy()

        mask = (
            (quality == 0)
            & np.isfinite(time)
            & np.isfinite(pdc)
            & np.isfinite(pdc_err)
            & (pdc_err > 0)
        )
        if mask.sum() < min_valid_points:
            # Relax quality bitmask to allow minor flags if strict mask leaves too few points
            mask = (
                ((quality & 175) == 0)
                & np.isfinite(time)
                & np.isfinite(pdc)
                & np.isfinite(pdc_err)
                & (pdc_err > 0)
            )
        if mask.sum() < min_valid_points:
            return None

        time = time[mask]
        order = np.argsort(time)
        time = time[order]
        pdc = pdc[mask][order]
        pdc_err = pdc_err[mask][order]
        sap = sap[mask][order]
        sap_err = sap_err[mask][order]
        cx = cx[mask][order]
        cy = cy[mask][order]

        # Fill isolated NaNs in SAP or centroids smoothly for diagnostics
        sap_med = np.nanmedian(sap) if np.isfinite(sap).any() else np.nanmedian(pdc)
        sap = np.where(np.isfinite(sap), sap, sap_med)
        sap_err = np.where(np.isfinite(sap_err) & (sap_err > 0), sap_err, pdc_err)

        def _safe_float(val: object, default: float = float("nan")) -> float:
            try:
                return float(val) if val is not None else default
            except (TypeError, ValueError):
                return default

        return LightCurveData(
            tic_id=int(hdr0.get("TICID", -1)),
            sector=int(hdr0.get("SECTOR", -1)),
            time=time,
            pdcsap_flux=pdc,
            pdcsap_flux_err=pdc_err,
            sap_flux=sap,
            sap_flux_err=sap_err,
            mom_centr1=cx,
            mom_centr2=cy,
            crowdsap=_safe_float(hdr1.get("CROWDSAP"), 1.0),
            flfrcsap=_safe_float(hdr1.get("FLFRCSAP"), 1.0),
            teff=_safe_float(hdr0.get("TEFF")),
            stellar_radius=_safe_float(hdr0.get("RADIUS")),
            stellar_logg=_safe_float(hdr0.get("LOGG")),
            tmag=_safe_float(hdr0.get("TESSMAG")),
            file_path=str(path),
        )
