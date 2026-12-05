# 🪐 The ExoPlanets — AI-Enabled Exoplanet Transit Detection Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TESS 2-Min Cadence](https://img.shields.io/badge/NASA%20TESS-2--Minute%20Cadence-0B3D91)](https://archive.stsci.edu/tess/tic_ctl.html)
[![Transit PR-AUC](https://img.shields.io/badge/Transit%20PR--AUC-0.913%20%280.945%20BLS%29-10B981)](results/cv_metrics.json)
[![Tests](https://img.shields.io/badge/Pytest-4%2F4%20Passing-10B981)](tests/test_pipeline.py)

> **Automated astrophysical signal detection, 4-class vetting, physical limb-darkened transit modeling, and uncertainty estimation for noisy, crowded-field TESS light curves.**

Developed for **Problem Statement 7: AI-enabled Detection of Exoplanets from Noisy Astronomical Light Curves**, this end-to-end system processes **2,736 curated TESS 2-minute cadence stars across 105 sectors** plus **1,000 blind TESS Sector 6 science targets**, classifying signals into **Transit**, **Eclipsing Binary (EB)**, **Blend / Contaminant**, and **Other Variability & Noise** while estimating physical parameters ($P, T_{14}, \delta$) with correlated red-noise uncertainties and SHAP explanations.

---

## ✨ Key Capabilities

1. **Transit-Safe Two-Pass Detrending (`src/preprocessing/detrender.py`)**
   - TESS `QUALITY == 0` filtering, $>0.4\text{ d}$ downlink-gap splitting, $0.12\text{ d}$ orbit-edge scattered-light ramp trimming, isolated cosmic-ray removal, and asymmetric upward-only flare clipping ($>4.5\sigma$).
   - Rolling-median + Gaussian continuum estimation with window $W \ge \max(0.75\text{ d},\, 3 \times T_{14})$ and Pass-2 in-transit masking so planetary dips are never flattened.
2. **BLS Period Search & Harmonic Aliasing (`src/features/period_search.py`)**
   - `astropy.timeseries.BoxLeastSquares` across $P \in [0.4, 22.0]\text{ d}$, $2P$ / $P/2$ harmonic ratio checks, `LombScargle` stellar variability comparison, BLS SDE, and Pont et al. (2006) red-noise $\beta$-adjusted SNR.
3. **Physical Limb-Darkened Fitting & Uncertainty Estimation (`src/features/physical_fitter.py`)**
   - Trapezoidal U-vs-V shape $\Delta\text{BIC}$ test followed by a quadratic limb-darkened transit model (18-point Gauss-Legendre chord quadrature) solving for $(P, T_0, R_p/R_*, T_{14}, b)$.
   - Uncertainties propagated via $(J^T J)^{-1} \max(1, \chi^2_\nu)$, scaled by the Pont et al. (2006) red-noise $\beta$-factor, and delta-method gradient propagation for $\sigma_\delta$.
4. **48 Astrophysical Vetting Features & Star-Grouped AI Ensemble (`src/features/extractor.py`, `src/models/classifier.py`)**
   - Odd-even depth difference ($\sigma$), secondary eclipse SNR, detrended pixel centroid shifts (`MOM_CENTR1/2`), `SAP` vs. `PDCSAP` depth ratio, `CROWDSAP`, companion radius estimate, and 2-hour CDPP.
   - Calibrated soft-voting ensemble (`0.50 XGBoost + 0.25 HistGradientBoosting + 0.25 ExtraTrees`) trained under strict **`tic_id` `StratifiedGroupKFold`** with `SHAP` explainability.
5. **NASA Mission Control Web Portal & Live STScI Archive Fetch (`app/`)**
   - Custom Starlette + Plotly.js web portal (`app/web_server.py`) with animated transit photometry hero, catalog inspector, **live NASA/STScI TIC lookup (`POST /api/fetch-tic`)**, live `.fits` upload analysis (`POST /api/analyze`), synthetic transit injection lab (`POST /api/simulate`), and 3-page PDF report viewer (`GET /api/report`).
   - Interactive Streamlit vetting dashboard (`app/streamlit_app.py`).

---

## 📊 Verified Benchmark Results (2,736 Curated + 1,000 Blind Sector 6 TESS Stars)

| Evaluation Scope | Transit PR-AUC | Transit ROC-AUC | Macro-F1 | Transit F1 |
| :--- | :---: | :---: | :---: | :---: |
| **All 2,736 Curated Stars (5-Fold `tic_id` CV)** | **0.913** | **0.916** | **0.670** | **0.811** |
| **BLS Periodic-Dip Subset ($n = 1{,}849$)** | **0.945** | **0.937** | **0.685** | — |

### Physical Parameter Recovery vs. ExoFOP-TESS Catalog

| Parameter | Median $\lvert\text{Rel. Error}\rvert$ (All 1,271 Transits) | Median $\lvert\text{Rel. Error}\rvert$ (980 BLS-Detected Transits) |
| :--- | :---: | :---: |
| **Orbital Period ($P$)** | `0.015%` | `0.015%` (`82.9%` within `2%` of ExoFOP) |
| **Transit Duration ($T_{14}$)** | `7.40%` | `5.32%` |
| **Transit Depth ($\delta$)** | `8.03%` | `6.20%` |

![Model Evaluation Summary](results/figures/evaluation_summary.png)
![Physical Parameter Recovery](results/figures/parameter_recovery.png)

---

## 🌐 Host Publicly on the Internet (1-Click Ready)

This repository includes `Dockerfile`, `.dockerignore`, `render.yaml`, `railway.toml`, `/healthz`, `PORT` binding, and live STScI/MAST FITS streaming so anyone on the web can query any TESS TIC ID or upload `.fits` files without downloading 30 GB locally:

- **Render (Blueprint Ready):** Go to [dashboard.render.com](https://dashboard.render.com/) → **New → Blueprint** → select `mayankmishrafaizabad46-art/The-ExoPlanets`. `render.yaml` deploys the Docker web service automatically.
- **Hugging Face Spaces (16 GB RAM Free):** Create a **Docker Space** and link or push this repository (`Dockerfile` exposes port `7860` out of the box).
- **Railway:** Click **New Project → Deploy from GitHub repo** (`railway.toml` configures build & `/healthz`).

---

## 🚀 Local Quickstart & Pipeline Access

### 1. Environment Setup
```powershell
git clone https://github.com/mayankmishrafaizabad46-art/The-ExoPlanets.git
cd The-ExoPlanets
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Launch the NASA Mission Control Web Portal
```powershell
.\.venv\Scripts\python.exe app\web_server.py
```
Open **`http://127.0.0.1:8000`** in your browser.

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

---

## 🗂️ Repository Structure

```
├── app/
│   ├── web_server.py           # Starlette + Uvicorn REST API & Mission Control server
│   ├── static/                 # NASA-themed HTML / CSS / JS + Plotly telemetry UI
│   └── streamlit_app.py        # Streamlit interactive vetting dashboard
├── data/processed/             # Curated Star-ID catalog & extracted 48-feature tables
├── docs/report.pdf             # 3-page scientific & technical report
├── models/                     # Trained 3-model ensemble artifact (.joblib)
├── results/                    # 5-fold CV metrics, OOF predictions, Sector 6 survey & figures
├── scripts/                    # Dataset download, full training pipeline, PDF generator
├── src/                        # Modular preprocessing, BLS, limb-darkened fitter, AI & plots
├── tests/                      # Automated pytest suite
├── Dockerfile
├── render.yaml
└── railway.toml
```
