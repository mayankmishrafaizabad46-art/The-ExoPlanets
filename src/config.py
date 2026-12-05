"""Central configuration for the Exoplanet Transit Detection & Classification Pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFESTS_DIR = RAW_DIR / "manifests"
FITS_DIR = RAW_DIR / "fits"
CACHE_DIR = DATA_DIR / "cache"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

for _d in (
    RAW_DIR,
    MANIFESTS_DIR,
    FITS_DIR,
    CACHE_DIR,
    PROCESSED_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    DOCS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# 4-class astrophysical classification taxonomy
CLASSES = ["Transit", "EB", "Blend", "Other"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}

# Detrending & period-search guardrails (see .antigravity/rules.md)
DETREND_MIN_WINDOW_RATIO = 3.0  # Window >= 3x expected transit duration
DEFAULT_SECTOR = 6
RANDOM_STATE = 42

# Detection thresholds
BLS_MIN_PERIOD_DAYS = 0.4
BLS_MAX_PERIOD_DAYS = 22.0
DIP_DETECTION_SDE_THRESHOLD = 5.5
DIP_DETECTION_SNR_THRESHOLD = 5.0

# Public archive URLs
EXOFOP_TOI_CSV_URL = (
    "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
)
NASA_EXOPLANET_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
STSCI_SECTOR_CURL_TEMPLATE = (
    "https://archive.stsci.edu/missions/tess/download_scripts/sector/"
    "tesscurl_sector_{sector:d}_lc.sh"
)
