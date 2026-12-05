"""Run end-to-end feature extraction, Star-grouped AI training, Sector 6 survey, and plotting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, PROCESSED_DIR, RESULTS_DIR
from src.data.fits_loader import load_tess_fits
from src.models.classifier import train_and_evaluate
from src.models.pipeline import extract_features_batch, predict_light_curve, run_science_survey
from src.visualization.plots import (
    plot_evaluation_summary,
    plot_light_curve_diagnostic,
    plot_parameter_recovery,
)


def main() -> None:
    curated_dl = pd.read_csv(PROCESSED_DIR / "curated_downloaded.csv")
    print(f"Loaded {len(curated_dl)} curated FITS records.")

    feat_cache = PROCESSED_DIR / "curated_features.csv"
    if feat_cache.exists() and len(pd.read_csv(feat_cache)) >= len(curated_dl) * 0.98:
        curated_feats = pd.read_csv(feat_cache)
        print(f"Using cached curated features: {len(curated_feats)} stars.")
    else:
        curated_feats = extract_features_batch(curated_dl, show_progress=True)
        curated_feats.to_csv(feat_cache, index=False)
        print(f"Extracted curated features for {len(curated_feats)} stars.")

    clf, metrics, oof_df = train_and_evaluate(curated_feats, n_splits=5, save=True)
    ens = metrics["models"]["Ensemble"]
    print("\n=== 5-Fold Star-Grouped CV (Ensemble) ===")
    print(f"  Transit PR-AUC : {ens['transit_pr_auc']:.4f}")
    print(f"  Transit ROC-AUC: {ens['transit_roc_auc']:.4f}")
    print(f"  Transit FPR    : {ens['transit_fpr']:.4f}")
    print(f"  Macro F1       : {ens['macro_f1']:.4f}")
    print("  Per-class PR-AUC:", ens["per_class_pr_auc"])

    # Plot evaluation & parameter recovery figures
    fig_eval = plot_evaluation_summary(metrics, out_path=FIGURES_DIR / "evaluation_summary.png")
    plt.close(fig_eval)
    fig_rec = plot_parameter_recovery(oof_df, out_path=FIGURES_DIR / "parameter_recovery.png")
    plt.close(fig_rec)

    # Run blind Sector 6 Science Survey
    sci_path = PROCESSED_DIR / "sector6_science_downloaded.csv"
    if sci_path.exists():
        sci_dl = pd.read_csv(sci_path)
        sci_cache = RESULTS_DIR / "sector6_science_results.csv"
        sci_results = run_science_survey(sci_dl, classifier=clf, show_progress=True)
        sci_results.to_csv(sci_cache, index=False)
        print("\n=== Blind Sector 6 Science Survey ===")
        print(sci_results["predicted_class"].value_counts())

        # Save representative diagnostic figures for one example per class from curated/science
        for cls in ["Transit", "EB", "Blend", "Other"]:
            sub = oof_df[(oof_df["label"] == cls) & (oof_df["predicted_label"] == cls)]
            if sub.empty:
                sub = oof_df[oof_df["label"] == cls]
            if not sub.empty:
                best_row = sub.sort_values(f"prob_{cls}", ascending=False).iloc[0]
                lc = load_tess_fits(best_row["fits_path"])
                if lc is not None:
                    pred = predict_light_curve(lc, classifier=clf)
                    fig = plot_light_curve_diagnostic(
                        pred["bundle"],
                        pred,
                        out_path=FIGURES_DIR / f"example_{cls.lower()}_tic{lc.tic_id}.png",
                        title_prefix=f"[{cls} Showcase] ",
                    )
                    plt.close(fig)

        # Also save top Sector 6 blind Transit / EB candidate diagnostic if any detected
        for cls in ["Transit", "EB", "Blend"]:
            cand = sci_results[sci_results["predicted_class"] == cls].sort_values(
                "overall_confidence", ascending=False
            )
            if not cand.empty:
                top = cand.iloc[0]
                lc = load_tess_fits(top["fits_path"])
                if lc is not None:
                    pred = predict_light_curve(lc, classifier=clf)
                    fig = plot_light_curve_diagnostic(
                        pred["bundle"],
                        pred,
                        out_path=FIGURES_DIR / f"sector6_blind_{cls.lower()}_tic{lc.tic_id}.png",
                        title_prefix="[Sector 6 Blind Survey] ",
                    )
                    plt.close(fig)

    # Save compact summary JSON for report/dashboard
    summary = {
        "curated_n": int(len(curated_feats)),
        "curated_classes": curated_feats["label"].value_counts().to_dict(),
        "ensemble_metrics": {
            k: v
            for k, v in ens.items()
            if k not in {"pr_curve_precision", "pr_curve_recall", "pr_curve_thresholds"}
        },
        "top_shap_features": metrics["global_shap_importance"][:15],
    }
    with (RESULTS_DIR / "pipeline_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nPipeline execution complete! Results saved in results/ and models/.")


if __name__ == "__main__":
    main()
