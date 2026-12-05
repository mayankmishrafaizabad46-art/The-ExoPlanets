"""Select balanced curated + blind Sector 6 TESS targets and download their FITS files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SECTOR, MANIFESTS_DIR, PROCESSED_DIR, RANDOM_STATE
from src.data.catalogs import build_curated_catalog, parse_sector_manifest
from src.data.tess_downloader import download_fits_batch


def main() -> None:
    curated_path = PROCESSED_DIR / "curated_catalog.csv"
    if curated_path.exists():
        curated = pd.read_csv(curated_path)
    else:
        curated = build_curated_catalog(sectors_for_urls=range(1, 27), n_background_other=150)

    # Stratified sample prioritizing Sector 6 targets first, then random fill per class
    targets_per_class = {"Transit": 160, "EB": 140, "Blend": 140, "Other": 160}
    sampled_parts = []
    for cls, n_target in targets_per_class.items():
        sub = curated[curated["label"] == cls].copy()
        s6 = sub[sub["sector"] == DEFAULT_SECTOR]
        rest = sub[sub["sector"] != DEFAULT_SECTOR]
        if len(s6) >= n_target:
            chosen = s6.sample(n=n_target, random_state=RANDOM_STATE)
        else:
            need = min(n_target - len(s6), len(rest))
            chosen = pd.concat(
                [s6, rest.sample(n=need, random_state=RANDOM_STATE)],
                ignore_index=True,
            )
        sampled_parts.append(chosen)

    curated_sample = pd.concat(sampled_parts, ignore_index=True)
    curated_sample = curated_sample.drop_duplicates("tic_id").reset_index(drop=True)
    print("Curated download target counts:\n", curated_sample["label"].value_counts())

    # Blind Sector 6 science sample (stars not in curated_sample)
    s6_manifest = parse_sector_manifest(
        MANIFESTS_DIR / f"tesscurl_sector_{DEFAULT_SECTOR}_lc.sh"
    )
    used_tics = set(curated_sample["tic_id"].astype(int))
    blind_pool = s6_manifest[~s6_manifest["tic_id"].isin(used_tics)].drop_duplicates("tic_id")
    blind_sample = blind_pool.sample(n=100, random_state=RANDOM_STATE + 1).reset_index(drop=True)

    curated_dl = download_fits_batch(curated_sample, max_workers=20, show_progress=False)
    curated_dl = curated_dl[curated_dl["fits_path"].notna()].reset_index(drop=True)
    curated_dl.to_csv(PROCESSED_DIR / "curated_downloaded.csv", index=False)
    print("Curated downloaded successfully:", len(curated_dl))
    print(curated_dl["label"].value_counts())

    blind_dl = download_fits_batch(blind_sample, max_workers=20, show_progress=False)
    blind_dl = blind_dl[blind_dl["fits_path"].notna()].reset_index(drop=True)
    blind_dl.to_csv(PROCESSED_DIR / "sector6_science_downloaded.csv", index=False)
    print("Blind Sector 6 downloaded successfully:", len(blind_dl))


if __name__ == "__main__":
    main()
