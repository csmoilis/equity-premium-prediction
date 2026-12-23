"""p06: Preliminary screening (Methodology Section 3.3): descriptive stats, stationarity, AR(1), ADF, ACF, plots.

Usage:
    python pipeline/p06_preliminary_screening.py
    python pipeline/p06_preliminary_screening.py --start 1947Q1 --acf-lags 12 --corr-threshold 0.6

Produces in files/preliminary/:
  - descriptive_statistics.csv
  - stationarity_and_persistence.csv
  - acf_values.csv
  - correlation_matrix.csv
  - high_correlation_pairs.csv
  - time_series_plots.png
  - acf_plots.png
  - correlation_matrix.png
"""
from __future__ import annotations

import argparse
import math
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.p02_data_loader import load_quarterly  # noqa: E402
from pipeline.p03_features import (  # noqa: E402
    EXTENDED_PREDICTORS,
    PREDICTORS,
    build_dataset,
    build_predictors,
    log_excess_return,
)
from pipeline.p04_diagnostics import (  # noqa: E402
    acf_table,
    adf_table,
    ar1_table,
    descriptive_stats_table,
)

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

DEFAULT_OUT_DIR = ROOT / "files" / "preliminary"
DEFAULT_ACF_LAGS = 12
DEFAULT_CORR_THRESHOLD = 0.6


def _plot_correlation_heatmap(corr: pd.DataFrame, title: str, path: Path) -> None:
    """Render and save an annotated correlation matrix heatmap."""
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(8.0, 0.85 * n), max(6.8, 0.75 * n)))
    im = ax.imshow(corr.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")

    labels = list(corr.columns)
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    vals = corr.to_numpy(dtype=float)
    for i in range(n):
        for j in range(n):
            val = vals[i, j]
            text_color = "white" if abs(val) >= 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation", fontsize=10)
    ax.set_title(title, fontsize=12, pad=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_time_series_grid(panel: pd.DataFrame, title: str, path: Path) -> None:
    """Multi-panel quarterly time-series grid for raw Index, target y, and predictors."""
    cols = list(panel.columns)
    n = len(cols)
    ncols = 3
    nrows = math.ceil(n / ncols)
    dates = panel.index.to_timestamp(how="end")

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.7 * nrows), sharex=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, cols):
        s = panel[col].astype(float)
        color = "#b22222" if col == "Index_level" else ("#1f77b4" if col == "y" else "#2c3e50")
        ax.plot(dates, s, color=color, lw=1.0)
        if col != "Index_level":
            ax.axhline(float(s.mean()), color="gray", ls="--", lw=0.75, alpha=0.8)
        if col == "y":
            ax.axhline(0.0, color="black", ls=":", lw=0.75, alpha=0.7)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=13, y=1.005)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_acf_grid(acf_df: pd.DataFrame, nlags: int, title: str, path: Path) -> None:
    """Multi-panel autocorrelation function bar plots with 95% white-noise bands."""
    variables = list(acf_df.index)
    n = len(variables)
    ncols = 3
    nrows = math.ceil(n / ncols)
    lags = np.arange(1, nlags + 1)
    lag_cols = [f"lag_{k}" for k in lags]

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows), sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, var in zip(axes_flat, variables):
        vals = acf_df.loc[var, lag_cols].to_numpy(dtype=float)
        bound = float(acf_df.loc[var, "ci_95_bound"])
        color = "#b22222" if var == "Index_level" else ("#1f77b4" if var == "y" else "#2c3e50")
        ax.bar(lags, vals, width=0.55, color=color, alpha=0.85)
        ax.axhline(0.0, color="black", lw=0.7)
        ax.axhline(bound, color="darkorange", ls="--", lw=0.9)
        ax.axhline(-bound, color="darkorange", ls="--", lw=0.9)
        ax.set_ylim(-0.45, 1.08)
        ax.set_xticks(lags)
        ax.set_title(f"{var} (lag1={vals[0]:.2f})", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=13, y=1.005)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def extract_high_corr_pairs(corr: pd.DataFrame, threshold: float = DEFAULT_CORR_THRESHOLD) -> pd.DataFrame:
    """Return unique off-diagonal predictor pairs with |corr| > threshold, sorted descending."""
    cols = list(corr.columns)
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) > threshold:
                rows.append({
                    "var_1": cols[i],
                    "var_2": cols[j],
                    "correlation": val,
                    "abs_correlation": abs(val),
                })
    out = pd.DataFrame(rows, columns=["var_1", "var_2", "correlation", "abs_correlation"])
    return out.sort_values("abs_correlation", ascending=False).reset_index(drop=True)


def run_preliminary_screening(
    raw: pd.DataFrame,
    start: str = "1947Q1",
    publication_lag: int = 1,
    out_dir: Path = DEFAULT_OUT_DIR,
    acf_lags: int = DEFAULT_ACF_LAGS,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    extended: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run all Section 3.3 descriptive, stationarity, persistence, and ACF checks."""
    pred_cols = EXTENDED_PREDICTORS if extended else PREDICTORS
    ds = build_dataset(raw, start=start, publication_lag=publication_lag, extended=extended)

    panel = pd.DataFrame(index=ds.index)
    panel["Index_level"] = raw.loc[ds.index, "Index"].astype(float)
    panel["y"] = ds["y"].astype(float)
    for col in pred_cols:
        panel[col] = ds[col].astype(float)

    if extended and "csp" in raw.columns:
        all_x = build_predictors(raw, publication_lag=publication_lag, extended=True, include_csp=True)
        csp_s = all_x.loc[all_x.index >= pd.Period(start, freq="Q"), "csp"].dropna()
        if not csp_s.empty:
            panel["csp"] = all_x["csp"].reindex(panel.index)

    desc = descriptive_stats_table(panel)
    acf_df = acf_table(panel, nlags=acf_lags)
    adf_df = adf_table(panel).rename(columns={"p_value": "adf_pvalue", "lags": "adf_lags"})
    r_contemp = log_excess_return(raw).reindex(ds.index)
    ar1_df = ar1_table(panel, r_contemp)

    stationarity = ar1_df.join(adf_df, how="left")
    for non_pred in ("Index_level", "y"):
        if non_pred in stationarity.index:
            stationarity.loc[non_pred, "corr_innov_return_innov"] = np.nan
    for lag in (1, 4, 8):
        col = f"lag_{lag}"
        if col in acf_df.columns:
            stationarity[f"acf_lag{lag}"] = acf_df[col]
    stationarity.index.name = "variable"

    corr = ds[pred_cols].corr()
    high_corr = extract_high_corr_pairs(corr, threshold=corr_threshold)

    out_dir.mkdir(parents=True, exist_ok=True)
    desc.to_csv(out_dir / "descriptive_statistics.csv")
    stationarity.to_csv(out_dir / "stationarity_and_persistence.csv")
    acf_df.to_csv(out_dir / "acf_values.csv")
    corr.to_csv(out_dir / "correlation_matrix.csv")
    high_corr.to_csv(out_dir / "high_correlation_pairs.csv", index=False)

    first_q, last_q = ds.index.min(), ds.index.max()
    sample_label = f"{first_q}–{last_q}, n = {len(ds)}"
    plot_time_series_grid(
        panel,
        title=f"Quarterly Time Series: Index Level, Excess Return (y), and Predictors ({sample_label})",
        path=out_dir / "time_series_plots.png",
    )
    plot_acf_grid(
        acf_df,
        nlags=acf_lags,
        title=f"Sample Autocorrelation Functions with 95% Bands ({sample_label})",
        path=out_dir / "acf_plots.png",
    )
    _plot_correlation_heatmap(
        corr,
        title=f"Predictor Correlation Matrix ({sample_label})",
        path=out_dir / "correlation_matrix.png",
    )

    return {
        "descriptive": desc,
        "stationarity": stationarity,
        "acf": acf_df,
        "correlation": corr,
        "high_corr_pairs": high_corr,
    }


def main() -> dict[str, pd.DataFrame]:
    ap = argparse.ArgumentParser(
        description="Run p06 preliminary screening (descriptive stats, AR(1), ADF, ACF, plots)."
    )
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    ap.add_argument("--data", default=None, help="Override path to PredictorData2025.xlsx")
    ap.add_argument("--start", default=None, help="Start quarter (defaults to data.start in config.yaml)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory (default: files/preliminary)")
    ap.add_argument("--acf-lags", type=int, default=DEFAULT_ACF_LAGS, help="Number of ACF lags (default: 12)")
    ap.add_argument(
        "--corr-threshold",
        type=float,
        default=DEFAULT_CORR_THRESHOLD,
        help="Flag predictor pairs with |corr| > threshold (default: 0.6)",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    start_q = args.start or cfg["data"]["start"]
    data_path = Path(args.data or cfg["data"]["path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    raw = load_quarterly(data_path, cfg["data"]["sheet"])
    results = run_preliminary_screening(
        raw=raw,
        start=start_q,
        publication_lag=cfg["data"]["publication_lag"],
        out_dir=out_dir,
        acf_lags=args.acf_lags,
        corr_threshold=args.corr_threshold,
    )

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    print(f"Preliminary screening outputs saved to {out_dir}\n")
    print("=== Descriptive Statistics (including Skewness & Excess Kurtosis) ===")
    print(results["descriptive"].to_string())
    print("\n=== Persistence, Stambaugh Innovation Corr, and ADF Stationarity ===")
    print(results["stationarity"].to_string())
    print(f"\n=== High-Correlation Predictor Pairs (|corr| > {args.corr_threshold}) ===")
    print(results["high_corr_pairs"].to_string(index=False))
    return results


if __name__ == "__main__":
    main()
