"""Parallel resumable TESS FITS light-curve downloader from STScI/MAST."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from src.config import FITS_DIR

_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
    return _thread_local.session


def _download_one(
    row: dict,
    out_dir: Path,
    timeout: int = 45,
) -> tuple[int, Optional[Path], str]:
    """Download a single FITS file if not already cached and valid."""
    tic_id = int(row["tic_id"])
    fname = str(row["filename"])
    url = str(row["url"])
    dest = out_dir / fname

    if dest.exists() and dest.stat().st_size > 10_000:
        with dest.open("rb") as f:
            if f.read(6) == b"SIMPLE":
                return tic_id, dest, "cached"

    try:
        session = _get_session()
        resp = session.get(url, timeout=timeout)
        resp.raise_for_status()
        content = resp.content
        if len(content) < 10_000 or not content.startswith(b"SIMPLE"):
            return tic_id, None, "invalid_fits"
        tmp = dest.with_suffix(".fits.part")
        tmp.write_bytes(content)
        tmp.replace(dest)
        return tic_id, dest, "downloaded"
    except Exception as exc:
        return tic_id, None, f"error:{type(exc).__name__}"


def download_fits_batch(
    catalog_df: pd.DataFrame,
    out_dir: Path = FITS_DIR,
    max_workers: int = 12,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Download FITS light curves for all rows in catalog_df and attach local fits_path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = catalog_df.to_dict("records")
    path_map: dict[int, Optional[str]] = {}
    status_counts: dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one, rec, out_dir) for rec in records]
        iterator = as_completed(futures)
        if show_progress:
            iterator = tqdm(iterator, total=len(futures), desc="Downloading TESS FITS")
        for fut in iterator:
            tic_id, path, status = fut.result()
            path_map[tic_id] = str(path) if path is not None else None
            status_counts[status] = status_counts.get(status, 0) + 1

    out_df = catalog_df.copy()
    out_df["fits_path"] = out_df["tic_id"].map(path_map)
    return out_df
