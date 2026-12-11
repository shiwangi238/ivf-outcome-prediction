"""Train, evaluate and write a report: ``python -m ivf_predict [--hfea PATH]``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from .data import load_hfea, make_synthetic_cohort
from .model import age_band_performance, evaluate, holdout_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hfea", help="path to an HFEA anonymised register file (csv/xlsx)")
    ap.add_argument("--n", type=int, default=20_000, help="synthetic cohort size")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = load_hfea(args.hfea) if args.hfea else make_synthetic_cohort(args.n)
    source = "HFEA register" if args.hfea else "synthetic cohort"
    print(f"{source}: {len(df):,} transfer cycles, live-birth rate {df['live_birth'].mean():.1%}")

    cv_table, oof = evaluate(df)
    print("\n5-fold cross-validation\n", cv_table.to_string())

    _, test_metrics, importance, (y_te, p_te) = holdout_report(df)
    bands = age_band_performance(df, oof["gradient_boosting"])
    print("\nHeld-out test (gradient boosting):", {k: round(v, 4) for k, v in test_metrics.items()})
    print("\nCalibration by age band (out-of-fold)\n", bands.to_string())
    print("\nPermutation importance (drop in ROC-AUC)\n", importance.round(4).to_string())

    # Figures
    y = df["live_birth"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {cv_table.loc[name, 'roc_auc']:.3f})")
        frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
        axes[1].plot(mean_p, frac, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC (out-of-fold)", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(fontsize=8)
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set(title="Calibration (out-of-fold)", xlabel="Predicted probability", ylabel="Observed rate")
    axes[1].legend(fontsize=8)
    x = range(len(bands))
    axes[2].bar([i - 0.2 for i in x], bands["observed"], 0.4, label="observed")
    axes[2].bar([i + 0.2 for i in x], bands["predicted"], 0.4, label="predicted")
    axes[2].set_xticks(list(x), bands.index.astype(str))
    axes[2].set(title="Live-birth rate by age band", xlabel="Age band", ylabel="Rate")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"IVF live-birth prediction ({source})")
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=130)

    (out / "metrics.json").write_text(json.dumps({
        "source": source, "n_cycles": len(df),
        "cross_validation": cv_table.to_dict(orient="index"),
        "holdout_gradient_boosting": test_metrics,
        "age_band_calibration": bands.reset_index().astype({"band": str}).to_dict(orient="records"),
        "permutation_importance": importance.round(5).to_dict(),
    }, indent=2))
    print(f"\nwrote {out/'evaluation.png'} and {out/'metrics.json'}")


if __name__ == "__main__":
    main()
