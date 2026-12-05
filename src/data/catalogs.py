"""Curated ground-truth catalog builder and STScI TESS sector manifest parser."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests

from src.config import (
    DEFAULT_SECTOR,
    EXOFOP_TOI_CSV_URL,
    MANIFESTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_DIR,
    STSCI_SECTOR_CURL_TEMPLATE,
)

BLEND_RE = re.compile(
    r"\b(neb|beb|blend|blended|nearby|background|off[- ]?target|centroid|contam|vpc)\b",
    re.IGNORECASE,
)
EB_RE = re.compile(
    r"\b(eb|eclipsing|sb1|sb2|binary|eccentric eb|secondary)\b",
    re.IGNORECASE,
)
VAR_RE = re.compile(
    r"\b(var|variab|starspot|spot|rotat|pulsat|flare|systemat|artifact|noise)\b",
    re.IGNORECASE,
)
SECTOR_CURL_LINE_RE = re.compile(
    r"-o\s+(\S+-s(\d{4})-(\d{16})-\S+_lc\.fits)\s+(https?://\S+)"
)


def download_exofop_toi(force: bool = False) -> Path:
    """Download the ExoFOP-TESS TOI catalog CSV to data/raw/exofop_toi.csv."""
    dest = RAW_DIR / "exofop_toi.csv"
    if dest.exists() and not force:
        return dest
    resp = requests.get(EXOFOP_TOI_CSV_URL, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def download_sector_manifest(sector: int = DEFAULT_SECTOR, force: bool = False) -> Path:
    """Download the official STScI bulk curl script for a TESS sector's 2-min light curves."""
    dest = MANIFESTS_DIR / f"tesscurl_sector_{sector}_lc.sh"
    if dest.exists() and not force:
        return dest
    url = STSCI_SECTOR_CURL_TEMPLATE.format(sector=sector)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def parse_sector_manifest(manifest_path: Path) -> pd.DataFrame:
    """Parse an STScI tesscurl_sector_N_lc.sh script into (tic_id, sector, filename, url)."""
    rows = []
    with manifest_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = SECTOR_CURL_LINE_RE.search(line)
            if m:
                fname, sec_str, tic_str, url = m.groups()
                rows.append(
                    {
                        "tic_id": int(tic_str),
                        "sector": int(sec_str),
                        "filename": fname,
                        "url": url,
                    }
                )
    return pd.DataFrame(rows)


def build_manifest_index(sectors: Iterable[int], max_workers: int = 20) -> pd.DataFrame:
    """Download and index STScI 2-minute FITS URLs across multiple TESS sectors in parallel."""
    sector_list = list(sectors)

    def _fetch_sec(sec: int) -> pd.DataFrame:
        try:
            mpath = download_sector_manifest(sec)
            return parse_sector_manifest(mpath)
        except Exception:
            return pd.DataFrame()

    frames = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_sec, s) for s in sector_list]
        for fut in as_completed(futures):
            df_sec = fut.result()
            if not df_sec.empty:
                frames.append(df_sec)

    if not frames:
        return pd.DataFrame(columns=["tic_id", "sector", "filename", "url"])
    return pd.concat(frames, ignore_index=True)


def classify_exofop_row(row: pd.Series) -> Optional[str]:
    """Assign a clean 4-class label from ExoFOP-TESS dispositions and vetting comments."""
    tfop = str(row.get("TFOPWG Disposition", "")).strip().upper()
    tess_disp = str(row.get("TESS Disposition", "")).strip().upper()
    comment = str(row.get("Comments", "") or "")

    if tfop in {"CP", "KP"}:
        return "Transit"

    if tfop in {"FP", "APC"}:
        if BLEND_RE.search(comment):
            return "Blend"
        if tess_disp == "EB" or EB_RE.search(comment):
            return "EB"
        if tfop == "FP" and VAR_RE.search(comment):
            return "Other"
        return None

    if tfop == "FA" or tess_disp in {"V", "O", "IS"}:
        return "Other"

    if tess_disp == "EB":
        if BLEND_RE.search(comment):
            return "Blend"
        return "EB"

    return None


def build_curated_catalog(
    sectors_for_urls: Iterable[int] = tuple(range(1, 27)),
    n_background_other: int = 120,
    sector_primary: int = DEFAULT_SECTOR,
    save: bool = True,
) -> pd.DataFrame:
    """Build a curated, Star-ID-deduplicated ground-truth catalog paired with FITS URLs.

    Returns a DataFrame with columns including:
    tic_id, toi, label, source_category, sector, filename, url,
    ref_period_days, ref_duration_hr, ref_depth_ppm, ref_epoch_bjd,
    st_teff, st_rad, st_tmag, comments.
    """
    exofop_path = download_exofop_toi()
    toi_df = pd.read_csv(exofop_path)
    toi_df["label"] = toi_df.apply(classify_exofop_row, axis=1)
    labeled_toi = toi_df[toi_df["label"].notna()].copy()
    labeled_toi["tic_id"] = labeled_toi["TIC ID"].astype(int)

    # Deduplicate by TIC ID, prioritizing confirmed transits, then blends, then EBs, then Other
    priority = {"Transit": 0, "Blend": 1, "EB": 2, "Other": 3}
    labeled_toi["_prio"] = labeled_toi["label"].map(priority)
    labeled_toi = (
        labeled_toi.sort_values(["_prio", "Planet SNR"], ascending=[True, False])
        .drop_duplicates(subset=["tic_id"], keep="first")
        .drop(columns=["_prio"])
    )

    manifest_df = build_manifest_index(sectors_for_urls)
    # Prefer primary sector when multiple sectors exist for a TIC
    manifest_df["_sec_prio"] = (manifest_df["sector"] != sector_primary).astype(int)
    manifest_dedup = (
        manifest_df.sort_values(["_sec_prio", "sector"])
        .drop_duplicates(subset=["tic_id"], keep="first")
        .drop(columns=["_sec_prio"])
    )

    merged = labeled_toi.merge(manifest_dedup, on="tic_id", how="inner")
    curated = pd.DataFrame(
        {
            "tic_id": merged["tic_id"].astype(int),
            "toi": merged["TOI"].astype(str),
            "label": merged["label"],
            "source_category": (
                "ExoFOP_"
                + merged["TFOPWG Disposition"].fillna("NA").astype(str)
                + "_"
                + merged["TESS Disposition"].fillna("NA").astype(str)
            ),
            "sector": merged["sector"].astype(int),
            "filename": merged["filename"],
            "url": merged["url"],
            "ref_period_days": pd.to_numeric(merged["Period (days)"], errors="coerce"),
            "ref_duration_hr": pd.to_numeric(merged["Duration (hours)"], errors="coerce"),
            "ref_depth_ppm": pd.to_numeric(merged["Depth (ppm)"], errors="coerce"),
            "ref_epoch_bjd": pd.to_numeric(merged["Epoch (BJD)"], errors="coerce"),
            "st_teff": pd.to_numeric(merged["Stellar Eff Temp (K)"], errors="coerce"),
            "st_rad": pd.to_numeric(merged["Stellar Radius (R_Sun)"], errors="coerce"),
            "st_tmag": pd.to_numeric(merged["TESS Mag"], errors="coerce"),
            "comments": merged["Comments"].fillna(""),
        }
    )

    # Sample non-TOI background stars from Sector 6 for realistic stellar variability & noise
    all_toi_tics = set(toi_df["TIC ID"].dropna().astype(int))
    sec_df = manifest_df[manifest_df["sector"] == sector_primary]
    bg_pool = sec_df[~sec_df["tic_id"].isin(all_toi_tics)].drop_duplicates("tic_id")
    if len(bg_pool) > 0 and n_background_other > 0:
        bg_sample = bg_pool.sample(
            n=min(n_background_other, len(bg_pool)), random_state=RANDOM_STATE
        )
        bg_rows = pd.DataFrame(
            {
                "tic_id": bg_sample["tic_id"].astype(int),
                "toi": "",
                "label": "Other",
                "source_category": f"Sector{sector_primary}_FieldStar",
                "sector": bg_sample["sector"].astype(int),
                "filename": bg_sample["filename"],
                "url": bg_sample["url"],
                "ref_period_days": float("nan"),
                "ref_duration_hr": float("nan"),
                "ref_depth_ppm": float("nan"),
                "ref_epoch_bjd": float("nan"),
                "st_teff": float("nan"),
                "st_rad": float("nan"),
                "st_tmag": float("nan"),
                "comments": f"Non-TOI TESS Sector {sector_primary} 2-min field star",
            }
        )
        curated = pd.concat([curated, bg_rows], ignore_index=True)

    curated = curated.drop_duplicates(subset=["tic_id"], keep="first").reset_index(drop=True)
    if save:
        out_path = PROCESSED_DIR / "curated_catalog.csv"
        curated.to_csv(out_path, index=False)
    return curated
