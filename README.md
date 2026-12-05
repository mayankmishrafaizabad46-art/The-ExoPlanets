# 🪐 The ExoPlanets — AI-Enabled Exoplanet Transit Detection Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TESS 2-Min Cadence](https://img.shields.io/badge/NASA%20TESS-2--Minute%20Cadence-0B3D91)](https://archive.stsci.edu/tess/tic_ctl.html)
[![Tests](https://img.shields.io/badge/Pytest-4%2F4%20Passing-10B981)](tests/test_pipeline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate)](LICENSE)

> **Automated astrophysical signal detection, 4-class vetting, physical limb-darkened transit modeling, and uncertainty estimation for noisy, crowded-field TESS light curves.**

Developed for **Problem Statement 7: AI-enabled Detection of Exoplanets from Noisy Astronomical Light Curves**, this end-to-end system transforms raw TESS `_lc.fits` photometry into calibrated astrophysical classifications (**Transit**, **Eclipsing Binary**, **Blend / Contaminant**, **Other Variability & Noise**), fitted physical parameters ($P, T_{14}, \delta$) with correlated red-noise uncertainties, SHAP explanations, and a NASA-inspired Mission Control web portal.

---

## ✨ Key Capabilities

1. **Transit-Safe Two-Pass Detrending (`src/preprocessing/detrender.py`)**
   - TESS `QUALITY == 0` filtering, $>0.4\text{ d}$ downlink-gap splitting, isolated cosmic-ray removal, and asymmetric upward-only flare clipping ($>4.5\sigma$).
   - Rolling-median + Gaussian continuum estimation with window $W \ge \max(0.75\text{ d},\, 3 \times T_{14})$ and Pass-2 in-transit masking so planetary dips are never flattened.
2. **BLS Period Search & Harmonic Aliasing (`src/features/period_search.py`)**
   - `astropy.timeseries.BoxLeastSquares` across $P \in [0.4, 22.0]\text{ d}$, $2P$ / $P/2$ harmonic ratio checks, `LombScargle` stellar variability comparison, BLS SDE, and Pont et al. (2006) red-noise $\beta$-adjusted SNR.
3. **Physical Limb-Darkened Fitting & Uncertainty Estimation (`src/features/physical_fitter.py`)**
   - Trapezoidal U-vs-V shape $\Delta\text{BIC}$ test followed by a quadratic limb-darkened transit model (18-point Gauss-Legendre chord quadrature) solving for $(P, T_0, R_p/R_*, T_{14}, b)$.
   - Uncertainties propagated via $(J^T J)^{-1} \max(1, \chi^2_\nu)$, scaled by the Pont et al. (2006) red-noise $\beta$-factor, and delta-method gradient propagation for $\sigma_\delta$.
4. **48 Astrophysical Vetting Features & Star-Grouped AI Ensemble (`src/features/extractor.py`, `src/models/classifier.py`)**
   - Odd-even depth difference ($\sigma$), secondary eclipse SNR, detrended pixel centroid shifts (`MOM_CENTR1/2`), `SAP` vs. `PDCSAP` depth ratio, `CROWDSAP`, companion radius estimate, and 2-hour CDPP.
   - Calibrated soft-voting ensemble (`0.50 XGBoost + 0.25 HistGradientBoosting + 0.25 ExtraTrees`) trained under strict **`tic_id` `StratifiedGroupKFold`** with `SHAP` explainability.
5. **NASA Mission Control Web Portal & Streamlit Dashboard (`app/`)**
   - Custom dark-mode Starlette + Plotly.js web portal (`app/web_server.py`) with animated transit photometry hero, catalog inspector, live `.fits` upload analysis, synthetic signal injection lab, and PDF report viewer.
   - Interactive Streamlit vetting dashboard (`app/streamlit_app.py`).

---

## 📊 Verified Benchmark Results (600 Curated + 100 Blind Sector 6 TESS Stars)

| Evaluation Scope | Transit PR-AUC | Transit ROC-AUC | Macro-F1 | Transit FPR |
| :--- | :---: | :---: | :---: | :---: |
| **All 600 Curated Stars (5-Fold `tic_id` CV)** | **0.743** | **0.867** | **0.570** | **12.05%** |
| **Detected Periodic-Dip Subset ($n = 382$)** | **0.829** | **0.908** | **0.590** | — |

### Physical Parameter Recovery vs. ExoFOP-TESS Catalog

| Parameter | Median $\lvert\text{Rel. Error}\rvert$ (All 160 Transits) | Median $\lvert\text{Rel. Error}\rvert$ (120 BLS-Detected Transits) |
| :--- | :---: | :---: |
| **Orbital Period ($P$)** | `0.016%` | `0.016%` (`83.3%` within `2%` of ExoFOP) |
| **Transit Duration ($T_{14}$)** | `8.91%` | `5.17%` |
| **Transit Depth ($\delta$)** | `8.23%` | `6.17%` |

![Model Evaluation Summary](results/figures/evaluation_summary.png)
![Physical Parameter Recovery](results/figures/parameter_recovery.png)

---

## 🚀 How to Access & Run the Automated AI Pipeline

### 1. Environment Setup
```powershell
git clone https://github.com/mayankmishrafaizabad46-art/The-ExoPlanets.git
cd The-ExoPlanets
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Launch the NASA Mission Control Web Portal (Recommended)
```powershell
.\.venv\Scripts\python.exe app\web_server.py
```
Open **`http://127.0.0.1:8000`** in your browser to:
- Inspect curated (`600`) and blind TESS Sector 6 (`100`) detections interactively
- Upload any TESS `_lc.fits` file for live automated classification & parameter fitting (`POST /api/analyze`)
- Stress-test the AI with the live **Synthetic Transit Injection Lab** (`POST /api/simulate`)
- View/download the **3-Page Technical Report** (`GET /api/report` → `docs/report.pdf`)

### 3. Launch the Streamlit Vetting Dashboard (Alternative UI)
```powershell
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

### 4. Run Batch Pipeline, Tests, or Programmatic Inference
```powershell
# Download curated + Sector 6 TESS FITS light curves from STScI/MAST
.\.venv\Scripts\python.exe scripts\prepare_datasets.py

# Run full feature extraction, 5-fold Star-grouped training, Sector 6 survey & plots
.\.venv\Scripts\python.exe scripts\run_full_pipeline.py

# Run automated unit & synthetic injection-recovery tests
.\.venv\Scripts\python.exe -m pytest -v
```

Programmatic Python usage on any TESS FITS file:
```python
from src.data.fits_loader import load_tess_fits
from src.models.pipeline import predict_light_curve

lc = load_tess_fits("path/to/tess_s0006_lc.fits")
result = predict_light_curve(lc)
print(result["predicted_class"], result["overall_confidence"], result["period_days"], result["depth_ppm"])
```

---

## 🗂️ Repository Structure

```
├── app/
│   ├── web_server.py           # Starlette + Uvicorn REST API & Mission Control server
│   ├── static/                 # NASA-themed HTML / CSS / JS + Plotly telemetry UI
│   └── streamlit_app.py        # Streamlit interactive vetting dashboard
├── data/
│   └── processed/              # Curated Star-ID catalog & extracted 48-feature tables
├── docs/
│   └── report.pdf              # 3-page scientific & technical report
├── models/
│   └── exoplanet_classifier.joblib
├── results/
│   ├── cv_metrics.json         # 5-fold StratifiedGroupKFold metrics & SHAP importance
│   ├── oof_predictions.csv     # Out-of-fold predictions & fitted parameters
│   ├── sector6_science_results.csv
│   └── figures/                # Evaluation, recovery, and showcase diagnostic plots
├── scripts/
│   ├── prepare_datasets.py     # STScI/ExoFOP catalog curation & parallel FITS fetcher
│   ├── run_full_pipeline.py    # End-to-end training, Sector 6 survey & plotting
│   └── generate_report.py      # Renders the 3-page PDF technical report
├── src/
│   ├── config.py
│   ├── data/                   # Catalog curation, STScI downloader, FITS loader
│   ├── preprocessing/          # Transit-safe detrending (>=3x duration) & CDPP noise metrics
│   ├── features/               # BLS period search, limb-darkened fitter, 48 vetting features
│   ├── models/                 # Star-grouped ensemble classifier & inference pipeline
│   └── visualization/          # Multi-panel diagnostic & evaluation plots
└── tests/
    └── test_pipeline.py        # Detrending, parameter recovery, EB/Blend & GroupKFold tests
```

---

## 📄 Technical Report
Full methodology, astrophysical assumptions, tools/libraries, uncertainty estimation derivation, and blind Sector 6 survey results are documented in [`docs/report.pdf`](docs/report.pdf) (3 pages).
