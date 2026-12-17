"""Compare sample start dates and initial training ends (expanding window).

Usage: python scripts/training_window_grid.py [--config config.yaml]

Grid:
  sample start          : 1871Q1, 1927Q1, 1947Q1
  initial training end  : 1969Q4, 1979Q4, 1989Q4  (forecasts start the next quarter)
Two evaluation designs:
  own_period : forecasts from (training end + 1) to the end of the data
  common     : forecasts 1990Q1-2025Q4 for every setup

For starts before 1947Q1, predictors that are not available from the start are dropped
(the longest complete subset is used). For starts before 1926, when CRSP_SPvw is not
available, the market return is proxied by the S&P Index total return
(Index_t + D12_t/4) / Index_{t-1} - 1.

Writes outputs/tables/training_window_grid.csv and
outputs/figures/training_window_grid_oos_r2.png.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eqprem.data import load_quarterly  # noqa: E402
from eqprem.features import build_dataset_available, market_total_return  # noqa: E402
from eqprem.models import oos_forecasts  # noqa: E402
from eqprem.evaluation import (  # noqa: E402
    classification_metrics, economic_value, regression_metrics, variance_forecast,
)

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

STARTS = ["1871Q1", "1927Q1", "1947Q1"]
TRAIN_ENDS = ["1969Q4", "1979Q4", "1989Q4"]
COMMON_START, COMMON_END = "1990Q1", "2025Q4"


def evaluate(ds, preds, raw, cfg, oos_start, oos_end=None) -> dict:
    p, e = cfg["pca"], cfg["economic"]
    fc, klog = oos_forecasts(
        ds, preds, oos_start, "expanding", cfg["sample"]["rolling_quarters"],
        p["k_method"], p["variance_threshold"], p["bai_ng_criterion"], oos_end=oos_end,
    )
    reg = regression_metrics(fc, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    })
    clf = classification_metrics(fc, {
        "pca_logit": "p_pca_logit",
        "kitchen_sink_logit": "p_kitchen_logit",
        "historical_frequency": "p_hist_freq",
    })
    mret = market_total_return(raw, proxy_before_crsp=True)
    ler = np.log1p(mret) - np.log1p(raw["Rfree"])
    var_fc = variance_forecast(ler, fc.index, e["variance_window"])
    econ, _ = economic_value(fc, var_fc, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    }, e["gamma"], e["weight_min"], e["weight_max"])
    return {
        "eval_start": str(fc.index.min()),
        "eval_end": str(fc.index.max()),
        "n_forecasts": len(fc),
        "n_train_first_forecast": int(fc["n_train"].iloc[0]),
        "k_median": float(klog["k"].median()),
        "k_min": int(klog["k"].min()),
        "k_max": int(klog["k"].max()),
        "oos_r2_pca_ols": reg.loc["pca_ols", "oos_r2_vs_mean"],
        "oos_r2_kitchen_ols": reg.loc["kitchen_sink_ols", "oos_r2_vs_mean"],
        "cw_p_pca_ols": reg.loc["pca_ols", "cw_pvalue_one_sided"],
        "cw_p_kitchen_ols": reg.loc["kitchen_sink_ols", "cw_pvalue_one_sided"],
        "rmse_hist_mean": reg.loc["historical_mean", "rmse"],
        "logit_hit_rate_pca": clf.loc["pca_logit", "hit_rate"],
        "logit_auc_pca": clf.loc["pca_logit", "auc"],
        "logit_brier_pca": clf.loc["pca_logit", "brier"],
        "logit_hit_rate_kitchen": clf.loc["kitchen_sink_logit", "hit_rate"],
        "logit_auc_kitchen": clf.loc["kitchen_sink_logit", "auc"],
        "logit_brier_kitchen": clf.loc["kitchen_sink_logit", "brier"],
        "logit_hit_rate_hist_freq": clf.loc["historical_frequency", "hit_rate"],
        "logit_brier_hist_freq": clf.loc["historical_frequency", "brier"],
        "sharpe_hist_mean": econ.loc["historical_mean", "sharpe_ann"],
        "sharpe_pca_ols": econ.loc["pca_ols", "sharpe_ann"],
        "sharpe_gain_pca_ols": econ.loc["pca_ols", "sharpe_ann"] - econ.loc["historical_mean", "sharpe_ann"],
        "sharpe_gain_kitchen_ols": econ.loc["kitchen_sink_ols", "sharpe_ann"] - econ.loc["historical_mean", "sharpe_ann"],
        "cer_gain_pca_ols_ann": econ.loc["pca_ols", "cer_gain_vs_mean_ann"],
        "cer_gain_kitchen_ols_ann": econ.loc["kitchen_sink_ols", "cer_gain_vs_mean_ann"],
    }


def plot_grid(grid: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, design, title in zip(
        axes, ["own_period", "common"],
        ["Own evaluation period (from training end + 1)", f"Common evaluation period {COMMON_START}-{COMMON_END}"],
    ):
        g = grid[grid["design"] == design].copy()
        g["label"] = g["sample_start"] + " / " + g["train_end"]
        xpos = np.arange(len(g))
        ax.bar(xpos - 0.2, 100 * g["oos_r2_pca_ols"], width=0.4, label="PCA-OLS", color="steelblue")
        ax.bar(xpos + 0.2, 100 * g["oos_r2_kitchen_ols"], width=0.4, label="Kitchen-sink OLS", color="darkorange")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(xpos)
        ax.set_xticklabels(g["label"], fontsize=8, rotation=45, ha="right")
        ax.set_xlabel("Sample start / initial training end")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("OOS R² vs historical mean (%)")
    axes[0].legend()
    fig.suptitle("Out-of-sample R² by sample start and initial training end (expanding window)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    data_path = ROOT / cfg["data"]["path"]
    out = ROOT / cfg["output"]["dir"]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    raw = load_quarterly(data_path, cfg["data"]["sheet"])
    lag = cfg["data"]["publication_lag"]
    rows = []
    for start in STARTS:
        ds, preds, dropped = build_dataset_available(raw, start, lag, proxy_before_crsp=True)
        base = {
            "sample_start": start,
            "first_predictor_quarter": str(ds.index.min()),
            "n_predictors": len(preds),
            "predictors_used": " ".join(preds),
            "predictors_dropped": " ".join(dropped),
            "return_proxy_before_1926": bool(ds.index.min() < pd.Period("1925Q4", freq="Q")),
        }
        for te in TRAIN_ENDS:
            oos_start = str(pd.Period(te, freq="Q") + 1)
            rows.append({**base, "train_end": te, "design": "own_period",
                         **evaluate(ds, preds, raw, cfg, oos_start)})
        for te in TRAIN_ENDS:
            rows.append({**base, "train_end": te, "design": "common",
                         **evaluate(ds, preds, raw, cfg, COMMON_START, COMMON_END)})

    grid = pd.DataFrame(rows)
    grid = grid.sort_values(["design", "sample_start", "train_end"],
                            key=lambda s: s.map({"own_period": 0, "common": 1}) if s.name == "design" else s)
    grid.to_csv(out / "tables" / "training_window_grid.csv", index=False)
    plot_grid(grid, out / "figures" / "training_window_grid_oos_r2.png")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    cols = ["design", "sample_start", "train_end", "eval_start", "n_forecasts", "n_train_first_forecast",
            "n_predictors", "k_median", "k_min", "k_max", "oos_r2_pca_ols", "oos_r2_kitchen_ols",
            "cw_p_pca_ols", "cw_p_kitchen_ols", "logit_hit_rate_pca", "logit_auc_pca", "logit_brier_pca",
            "sharpe_gain_pca_ols", "cer_gain_pca_ols_ann", "sharpe_gain_kitchen_ols", "cer_gain_kitchen_ols_ann"]
    print(grid[cols].to_string(index=False))
    print(grid[["sample_start", "predictors_used", "predictors_dropped"]].drop_duplicates().to_string(index=False))


if __name__ == "__main__":
    main()
