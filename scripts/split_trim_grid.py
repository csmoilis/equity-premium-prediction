"""Later train/test splits (A-D) and trimming of old training data (B, C, D).

Usage: python scripts/split_trim_grid.py [--config config.yaml]

The sample never starts before 1947Q1. All models are re-estimated every quarter and
forecasts run until 2025Q4.

Splits (expanding window, sample start 1947Q1):
  A: train end 1999Q4, test 2000Q1-2025Q4
  B: train end 2004Q4, test 2005Q1-2025Q4   (default in config.yaml)
  C: train end 2009Q4, test 2010Q1-2025Q4
  D: train end 2014Q4, test 2015Q1-2025Q4

Trimming from the beginning (B, C, D only):
  expanding with sample start 1947Q1, 1960Q1, 1970Q1, 1980Q1
  rolling windows of 20 years (80 quarters) and 30 years (120 quarters), ending at the
  forecast origin (never before 1947)

The historical-mean benchmark always uses the same training window as the model.

Writes outputs/tables/split_trim_grid.csv and outputs/figures/split_trim_grid_oos_r2.png.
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
from eqprem.features import PREDICTORS, build_dataset, log_excess_return  # noqa: E402
from eqprem.models import oos_forecasts  # noqa: E402
from eqprem.evaluation import (  # noqa: E402
    classification_metrics, economic_value, regression_metrics, variance_forecast,
)

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

SPLITS = {  # split: (train_end, first test quarter)
    "A": ("1999Q4", "2000Q1"),
    "B": ("2004Q4", "2005Q1"),
    "C": ("2009Q4", "2010Q1"),
    "D": ("2014Q4", "2015Q1"),
}
TRIM_SPLITS = ["B", "C", "D"]
EXPANDING_STARTS = ["1947Q1", "1960Q1", "1970Q1", "1980Q1"]
ROLLING_YEARS = [20, 30]
TEST_END = "2025Q4"
EARLIEST = pd.Period("1947Q1", freq="Q")


def variants(split: str) -> list[dict]:
    out = []
    starts = EXPANDING_STARTS if split in TRIM_SPLITS else ["1947Q1"]
    for s in starts:
        out.append({"variant": f"expanding_start_{s}", "window": "expanding",
                    "sample_start": s, "rolling_years": np.nan})
    if split in TRIM_SPLITS:
        for yrs in ROLLING_YEARS:
            out.append({"variant": f"rolling_{yrs}y", "window": "rolling",
                        "sample_start": "1947Q1", "rolling_years": yrs})
    return out


def run_variant(raw, cfg, split, v) -> dict:
    train_end, test_start = SPLITS[split]
    lag = cfg["data"]["publication_lag"]
    start = max(pd.Period(v["sample_start"], freq="Q"), EARLIEST)
    ds = build_dataset(raw, str(start), lag)
    rolling_q = int(v["rolling_years"] * 4) if v["window"] == "rolling" else cfg["sample"]["rolling_quarters"]
    p = cfg["pca"]
    fc, klog = oos_forecasts(
        ds, PREDICTORS, test_start, v["window"], rolling_q,
        p["k_method"], p["variance_threshold"], p["bai_ng_criterion"], oos_end=TEST_END,
    )
    reg = regression_metrics(fc, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    })
    clf = classification_metrics(fc, {
        "pca_logit": "p_pca_logit",
        "kitchen_sink_logit": "p_kitchen_logit",
        "always_up": "p_always_up",
        "historical_frequency": "p_hist_freq",
    })
    e = cfg["economic"]
    var_fc = variance_forecast(log_excess_return(raw), fc.index, e["variance_window"])
    econ, _ = economic_value(fc, var_fc, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    }, e["gamma"], e["weight_min"], e["weight_max"])
    first_pred = fc["predictor_quarter"].iloc[0]
    if v["window"] == "rolling":
        train_first_pred = max(start, fc.index[0] - rolling_q)
    else:
        train_first_pred = ds.index.min()
    return {
        "split": split,
        "train_end": train_end,
        "variant": v["variant"],
        "window": v["window"],
        "sample_start": str(start),
        "rolling_years": v["rolling_years"],
        "trimmed": not (v["window"] == "expanding" and str(start) == "1947Q1"),
        "train_first_predictor_quarter": str(train_first_pred),
        "first_forecast_predictor_quarter": str(first_pred),
        "test_start": str(fc.index.min()),
        "test_end": str(fc.index.max()),
        "n_train_first_forecast": int(fc["n_train"].iloc[0]),
        "n_test": len(fc),
        "k_median": float(klog["k"].median()),
        "k_min": int(klog["k"].min()),
        "k_max": int(klog["k"].max()),
        "oos_r2_pca_ols": reg.loc["pca_ols", "oos_r2_vs_mean"],
        "oos_r2_kitchen_ols": reg.loc["kitchen_sink_ols", "oos_r2_vs_mean"],
        "cw_p_pca_ols": reg.loc["pca_ols", "cw_pvalue_one_sided"],
        "cw_p_kitchen_ols": reg.loc["kitchen_sink_ols", "cw_pvalue_one_sided"],
        "rmse_hist_mean": reg.loc["historical_mean", "rmse"],
        "rmse_pca_ols": reg.loc["pca_ols", "rmse"],
        "logit_hit_rate_pca": clf.loc["pca_logit", "hit_rate"],
        "logit_auc_pca": clf.loc["pca_logit", "auc"],
        "logit_brier_pca": clf.loc["pca_logit", "brier"],
        "logit_hit_rate_always_up": clf.loc["always_up", "hit_rate"],
        "logit_brier_hist_freq": clf.loc["historical_frequency", "brier"],
        "sharpe_hist_mean": econ.loc["historical_mean", "sharpe_ann"],
        "sharpe_pca_ols": econ.loc["pca_ols", "sharpe_ann"],
        "sharpe_gain_pca_ols": econ.loc["pca_ols", "sharpe_ann"] - econ.loc["historical_mean", "sharpe_ann"],
        "sharpe_gain_kitchen_ols": econ.loc["kitchen_sink_ols", "sharpe_ann"] - econ.loc["historical_mean", "sharpe_ann"],
        "cer_gain_pca_ols_ann": econ.loc["pca_ols", "cer_gain_vs_mean_ann"],
        "cer_gain_kitchen_ols_ann": econ.loc["kitchen_sink_ols", "cer_gain_vs_mean_ann"],
    }


def plot_grid(grid: pd.DataFrame, path: Path) -> None:
    order = [f"expanding_start_{s}" for s in EXPANDING_STARTS] + [f"rolling_{y}y" for y in ROLLING_YEARS]
    labels = {"expanding_start_1947Q1": "Expanding, start 1947 (baseline)",
              "expanding_start_1960Q1": "Expanding, start 1960",
              "expanding_start_1970Q1": "Expanding, start 1970",
              "expanding_start_1980Q1": "Expanding, start 1980",
              "rolling_20y": "Rolling 20 years", "rolling_30y": "Rolling 30 years"}
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(order)))
    splits = list(SPLITS)
    width = 0.8 / len(order)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    for ax, col, title in zip(axes, ["oos_r2_pca_ols", "oos_r2_kitchen_ols"],
                              ["PCA-OLS", "Kitchen-sink OLS"]):
        for j, var in enumerate(order):
            xs, ys = [], []
            for i, sp in enumerate(splits):
                row = grid[(grid["split"] == sp) & (grid["variant"] == var)]
                if len(row):
                    xs.append(i - 0.4 + width * (j + 0.5))
                    ys.append(100 * row[col].iloc[0])
            ax.bar(xs, ys, width=width, color=colors[j], label=labels[var])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(splits)))
        ax.set_xticklabels([f"{sp}\ntest {SPLITS[sp][1]}-{TEST_END}" for sp in splits])
        ax.set_title(f"{title}: OOS R² vs historical mean (%)")
    axes[0].set_ylabel("OOS R² (%)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle("OOS R² by train/test split and training variant (re-estimated each quarter)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = ROOT / cfg["output"]["dir"]
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    raw = load_quarterly(ROOT / cfg["data"]["path"], cfg["data"]["sheet"])

    rows = [run_variant(raw, cfg, sp, v) for sp in SPLITS for v in variants(sp)]
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "tables" / "split_trim_grid.csv", index=False)
    plot_grid(grid, out / "figures" / "split_trim_grid_oos_r2.png")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    cols = ["split", "variant", "n_train_first_forecast", "n_test", "k_median",
            "oos_r2_pca_ols", "oos_r2_kitchen_ols", "cw_p_pca_ols", "cw_p_kitchen_ols",
            "logit_hit_rate_pca", "logit_auc_pca", "logit_brier_pca", "logit_hit_rate_always_up",
            "sharpe_gain_pca_ols", "cer_gain_pca_ols_ann", "sharpe_gain_kitchen_ols", "cer_gain_kitchen_ols_ann"]
    print(grid[cols].to_string(index=False))


if __name__ == "__main__":
    main()
