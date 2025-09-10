from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on sys.path to import the src package when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.generate_synthetic import SyntheticConfig, generate_synthetic_dataframe, save_dataframe
from src.features.transformers import apply_channel_transforms
from src.features.preprocess import build_feature_matrix, scale_features
from src.modeling.model import fit_ridge_mmm
from src.modeling.evaluation import decompose_contributions, summarize_channel_contributions
from src.visualization.plots import plot_actual_vs_pred, plot_contributions, plot_feature_importance


def main() -> None:
    cfg = load_config()

    # Paths
    paths = cfg["paths"]
    raw_dir = Path(paths["raw_data_dir"]) ; raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = Path(paths["processed_data_dir"]) ; proc_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = Path(paths["plots_dir"]) ; plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(paths["reports_dir"]) ; reports_dir.mkdir(parents=True, exist_ok=True)

    # Generate synthetic data
    proj = cfg["project"]
    time = cfg["time"]
    controls = cfg["controls"]
    channels = cfg["channels"]

    synth_cfg = SyntheticConfig(
        start_date=time["start_date"],
        periods=int(time["periods"]),
        freq=time["freq"],
        channels=channels,
        include_price_discount=bool(controls.get("include_price_discount", True)),
        include_distribution=bool(controls.get("include_distribution", True)),
        include_competitor_activity=bool(controls.get("include_competitor_activity", True)),
        random_seed=int(proj.get("random_seed", 42)),
    )

    df = generate_synthetic_dataframe(synth_cfg)
    save_dataframe(df, str(raw_dir / "weekly_synth.csv"))

    # Feature engineering
    df_fe = apply_channel_transforms(df, channels)

    # Train/Test split
    train_weeks = int(cfg["splits"]["train_weeks"])
    test_weeks = int(cfg["splits"]["test_weeks"])
    assert train_weeks + test_weeks <= len(df_fe)

    df_fe = df_fe.set_index("week")
    train_df = df_fe.iloc[:train_weeks]
    test_df = df_fe.iloc[train_weeks: train_weeks + test_weeks]

    X_train, y_train, feature_cols = build_feature_matrix(train_df, channels)
    X_test = test_df[feature_cols]
    y_test = test_df["sales"]

    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    # Modeling
    mcfg = cfg["model"]
    res = fit_ridge_mmm(
        X_train=X_train_s,
        y_train=y_train,
        X_test=X_test_s,
        y_test=y_test,
        alpha_grid=[float(a) for a in mcfg["alpha_grid"]],
        n_splits=int(mcfg["time_series_cv_folds"]),
    )

    # Evaluation and decomposition
    pred_train = res.pred_train
    pred_test = res.pred_test
    coefs = res.coefs
    contrib_train = decompose_contributions(X_train_s, coefs, res.intercept)
    contrib_test = decompose_contributions(X_test_s, coefs, res.intercept)

    # Save processed feature sets
    train_out = train_df.copy()
    train_out["pred_sales"] = pred_train
    test_out = test_df.copy()
    test_out["pred_sales"] = pred_test
    train_out.to_csv(proc_dir / "train_features.csv")
    test_out.to_csv(proc_dir / "test_features.csv")

    # Plots
    plot_actual_vs_pred(train_df, y_train, pred_train, title="Train: Actual vs Predicted", path=str(plots_dir / "train_actual_vs_pred.png"))
    plot_actual_vs_pred(test_df, y_test, pred_test, title="Test: Actual vs Predicted", path=str(plots_dir / "test_actual_vs_pred.png"))
    plot_feature_importance(coefs, title="Ridge coefficients (standardized)", path=str(plots_dir / "feature_importance.png"))
    plot_contributions(contrib_test, title="Total contributions (test)", path=str(plots_dir / "contributions_test.png"))

    # Summaries
    channel_summary = summarize_channel_contributions(pd.concat([contrib_train, contrib_test]))
    metrics = res.metrics

    # Write interpretation notes
    with open(reports_dir / "interpretation.md", "w", encoding="utf-8") as f:
        f.write("# MMM Interpretation — Confidential\n\n")
        f.write(f"Selected alpha (ridge): {res.alpha}\n\n")
        f.write("## Metrics\n")
        for k, v in metrics.items():
            f.write(f"- {k}: {v:.4f}\n")
        f.write("\n## Channel contribution summary (train+test)\n")
        for k, v in channel_summary.items():
            f.write(f"- {k}: {v:.2f}\n")

    print("Pipeline complete. Outputs written to:")
    print(f" - {proc_dir}")
    print(f" - {plots_dir}")
    print(f" - {reports_dir}")


if __name__ == "__main__":
    main()

