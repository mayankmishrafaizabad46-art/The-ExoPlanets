"""Star-grouped multi-class AI classifier with SHAP interpretability and PR-AUC/FPR evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import CLASSES, CLASS_TO_ID, ID_TO_CLASS, MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from src.features.extractor import FEATURE_COLUMNS


@dataclass
class ClassifierArtifacts:
    """Trained ensemble bundle, feature list, and evaluation summaries."""

    xgb_model: XGBClassifier
    hgb_model: HistGradientBoostingClassifier
    et_pipeline: Pipeline
    feature_columns: List[str]
    classes: List[str]
    weights: Tuple[float, float, float] = (0.50, 0.25, 0.25)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated ensemble class probabilities ordered by self.classes."""
        X_num = X[self.feature_columns].astype(np.float32)
        p_xgb = self.xgb_model.predict_proba(X_num)
        p_hgb = self.hgb_model.predict_proba(X_num)
        p_et = self.et_pipeline.predict_proba(X_num)
        w0, w1, w2 = self.weights
        probs = w0 * p_xgb + w1 * p_hgb + w2 * p_et
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted class labels."""
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return np.array([self.classes[i] for i in idx])

    def explain_row(self, X_row: pd.DataFrame, predicted_class: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Compute SHAP feature contributions for a single observation's predicted class."""
        X_num = X_row[self.feature_columns].astype(np.float32)
        explainer = shap.TreeExplainer(self.xgb_model)
        shap_vals = explainer.shap_values(X_num)
        cls_idx = CLASS_TO_ID[predicted_class]

        if isinstance(shap_vals, list):
            vals = np.asarray(shap_vals[cls_idx])[0]
        elif shap_vals.ndim == 3:
            vals = shap_vals[0, :, cls_idx]
        else:
            vals = shap_vals[0]

        order = np.argsort(np.abs(vals))[::-1][:top_k]
        out = []
        for i in order:
            col = self.feature_columns[int(i)]
            val = float(X_num.iloc[0, int(i)]) if np.isfinite(X_num.iloc[0, int(i)]) else float("nan")
            out.append(
                {
                    "feature": col,
                    "value": val,
                    "shap_impact": float(vals[int(i)]),
                }
            )
        return out


def _build_base_models(random_state: int = RANDOM_STATE) -> tuple[XGBClassifier, HistGradientBoostingClassifier, Pipeline]:
    xgb = XGBClassifier(
        n_estimators=280,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.80,
        min_child_weight=2,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        random_state=random_state,
        n_jobs=4,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=250,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=10,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=random_state,
    )
    et = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "et",
                ExtraTreesClassifier(
                    n_estimators=350,
                    max_depth=14,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=4,
                ),
            ),
        ]
    )
    return xgb, hgb, et


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, model_name: str) -> Dict[str, Any]:
    """Compute PR-AUC, F1, precision/recall, ROC-AUC, and Transit false positive rate."""
    y_pred = np.argmax(probs, axis=1)
    transit_id = CLASS_TO_ID["Transit"]
    y_bin = (y_true == transit_id).astype(int)
    p_transit = probs[:, transit_id]

    transit_pr_auc = float(average_precision_score(y_bin, p_transit))
    transit_roc_auc = float(roc_auc_score(y_bin, p_transit))

    # Transit FPR at argmax prediction
    neg_mask = y_bin == 0
    fp = int(((y_pred == transit_id) & neg_mask).sum())
    tn = int(((y_pred != transit_id) & neg_mask).sum())
    transit_fpr = float(fp / max(1, fp + tn))

    per_class_pr_auc = {}
    for idx, cls in enumerate(CLASSES):
        yb = (y_true == idx).astype(int)
        per_class_pr_auc[cls] = float(average_precision_score(yb, probs[:, idx]))

    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    report = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )

    prec_curve, rec_curve, thresh_curve = precision_recall_curve(y_bin, p_transit)

    return {
        "model": model_name,
        "transit_pr_auc": transit_pr_auc,
        "transit_roc_auc": transit_roc_auc,
        "transit_fpr": transit_fpr,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_pr_auc": per_class_pr_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "pr_curve_precision": prec_curve.tolist(),
        "pr_curve_recall": rec_curve.tolist(),
        "pr_curve_thresholds": thresh_curve.tolist(),
    }


def train_and_evaluate(
    features_df: pd.DataFrame,
    n_splits: int = 5,
    save: bool = True,
) -> tuple[ClassifierArtifacts, Dict[str, Any], pd.DataFrame]:
    """Train and evaluate models using strict Star-ID (tic_id) StratifiedGroupKFold."""
    df = features_df.copy().reset_index(drop=True)
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[feature_cols].astype(np.float32)
    y = df["label"].map(CLASS_TO_ID).to_numpy(dtype=int)
    groups = df["tic_id"].to_numpy(dtype=int)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    oof_xgb = np.zeros((len(df), len(CLASSES)), dtype=np.float64)
    oof_hgb = np.zeros((len(df), len(CLASSES)), dtype=np.float64)
    oof_et = np.zeros((len(df), len(CLASSES)), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        # Enforce zero Star-ID leakage
        tr_stars = set(groups[tr_idx])
        va_stars = set(groups[va_idx])
        assert tr_stars.isdisjoint(va_stars), f"Star-ID leakage detected in fold {fold}!"

        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]
        sw = compute_sample_weight("balanced", y_tr)

        xgb, hgb, et = _build_base_models(RANDOM_STATE + fold)
        xgb.fit(X_tr, y_tr, sample_weight=sw)
        hgb.fit(X_tr, y_tr)
        et.fit(X_tr, y_tr)

        oof_xgb[va_idx] = xgb.predict_proba(X_va)
        oof_hgb[va_idx] = hgb.predict_proba(X_va)
        oof_et[va_idx] = et.predict_proba(X_va)

    oof_ens = 0.50 * oof_xgb + 0.25 * oof_hgb + 0.25 * oof_et
    oof_ens = oof_ens / np.clip(oof_ens.sum(axis=1, keepdims=True), 1e-12, None)

    subset_metrics: Dict[str, Any] = {}
    if "dip_detected" in df.columns:
        dip_mask = df["dip_detected"].fillna(False).to_numpy(dtype=bool)
        if dip_mask.sum() >= 20 and len(np.unique(y[dip_mask])) == len(CLASSES):
            sub_m = _compute_metrics(y[dip_mask], oof_ens[dip_mask], "Ensemble_PeriodicDip")
            subset_metrics = {
                "n_stars": int(dip_mask.sum()),
                "transit_pr_auc": sub_m["transit_pr_auc"],
                "transit_roc_auc": sub_m["transit_roc_auc"],
                "macro_f1": sub_m["macro_f1"],
                "transit_fpr": sub_m["transit_fpr"],
            }

    metrics = {
        "n_samples": int(len(df)),
        "n_unique_stars": int(len(np.unique(groups))),
        "n_splits": n_splits,
        "class_counts": df["label"].value_counts().to_dict(),
        "periodic_dip_subset": subset_metrics,
        "models": {
            "XGBoost": _compute_metrics(y, oof_xgb, "XGBoost"),
            "HistGradientBoosting": _compute_metrics(y, oof_hgb, "HistGradientBoosting"),
            "ExtraTrees": _compute_metrics(y, oof_et, "ExtraTrees"),
            "Ensemble": _compute_metrics(y, oof_ens, "Ensemble"),
        },
    }

    # Refit final production ensemble on full dataset
    sw_full = compute_sample_weight("balanced", y)
    xgb_full, hgb_full, et_full = _build_base_models(RANDOM_STATE)
    xgb_full.fit(X, y, sample_weight=sw_full)
    hgb_full.fit(X, y)
    et_full.fit(X, y)

    # Global SHAP importance from XGBoost
    explainer = shap.TreeExplainer(xgb_full)
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        mean_abs_shap = np.mean([np.mean(np.abs(s), axis=0) for s in shap_vals], axis=0)
    elif shap_vals.ndim == 3:
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 2))
    else:
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

    shap_ranking = [
        {"feature": col, "mean_abs_shap": float(val)}
        for col, val in sorted(zip(feature_cols, mean_abs_shap), key=lambda t: t[1], reverse=True)
    ]
    metrics["global_shap_importance"] = shap_ranking

    artifacts = ClassifierArtifacts(
        xgb_model=xgb_full,
        hgb_model=hgb_full,
        et_pipeline=et_full,
        feature_columns=feature_cols,
        classes=CLASSES,
    )

    oof_df = df.copy()
    for idx, cls in enumerate(CLASSES):
        oof_df[f"prob_{cls}"] = oof_ens[:, idx]
    oof_df["predicted_label"] = [ID_TO_CLASS[i] for i in np.argmax(oof_ens, axis=1)]

    if save:
        joblib.dump(artifacts, MODELS_DIR / "exoplanet_classifier.joblib")
        with (RESULTS_DIR / "cv_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        oof_df.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)

    return artifacts, metrics, oof_df


def load_classifier(model_path: Optional[Path] = None) -> ClassifierArtifacts:
    """Load persisted ClassifierArtifacts bundle."""
    path = model_path or (MODELS_DIR / "exoplanet_classifier.joblib")
    return joblib.load(path)
