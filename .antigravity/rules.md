# Project Guardrails - Exoplanet Transit Detection

1. **Data Split Rule:** Always split train, validation, and test sets by Star ID (TIC / KIC) using GroupKFold or group splits—never by individual light-curve segments or rows from the same star.
2. **Evaluation Metrics:** Prioritize PR-AUC, F1-score, precision/recall, and false positive rate (FPR) over raw accuracy due to class imbalance.
3. **Detrending Safety:** Keep detrending windows at least 3x wider than transit duration so planetary dips are not flattened.
4. **Modular Architecture:** Keep reusable logic in src/, UI code in app/, checks in tests/, and avoid dumping large FITS/cache files into Git.
