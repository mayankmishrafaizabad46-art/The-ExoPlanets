"""Download ALL curated labeled TOI/EB/Blend/Other targets across 105 sectors + Sector 6 survey."""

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
        curated = build_curated_catalog(sectors_for_urls=range(1, 106), n_background_other=500)

    # Use ALL curated labeled targets (no 600-star cap)
    curated_all = curated.drop_duplicates("tic_id").reset_index(drop=True)
    print("Full curated download target counts:\n", curated_all["label"].value_counts())

    # 1,000 blind Sector 6 high-cadence science targets (non-curated)
    s6_manifest = parse_sector_manifest(
        MANIFESTS_DIR / f"tesscurl_sector_{DEFAULT_SECTOR}_lc.sh"
    )
    used_tics = set(curated_all["tic_id"].astype(int))
    blind_pool = s6_manifest[~s6_manifest["tic_id"].isin(used_tics)].drop_duplicates("tic_id")
    blind_sample = blind_pool.sample(
        n=min(1000, len(blind_pool)), random_state=RANDOM_STATE + 1
    ).reset_index(drop=True)

    curated_dl = download_fits_batch(curated_all, max_workers=32, show_progress=True)
    curated_dl = curated_dl[curated_dl["fits_path"].notna()].reset_index(drop=True)
    curated_dl.to_csv(PROCESSED_DIR / "curated_downloaded.csv", index=False)
    print("Curated downloaded successfully:", len(curated_dl))
    print(curated_dl["label"].value_counts())

    blind_dl = download_fits_batch(blind_sample, max_workers=32, show_progress=True)
    blind_dl = blind_dl[blind_dl["fits_path"].notna()].reset_index(drop=True)
    blind_dl.to_csv(PROCESSED_DIR / "sector6_science_downloaded.csv", index=False)
    print("Blind Sector 6 downloaded successfully:", len(blind_dl))


if __name__ == "__main__":
    main()
