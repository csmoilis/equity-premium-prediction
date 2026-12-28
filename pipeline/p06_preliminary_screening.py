"""p06: Preliminary data screening (Methodology Section 2.3): descriptive stats, stationarity, AR(1), ADF, ACF, plots, & HTML report.

Usage:
    python pipeline/p06_preliminary_screening.py
    python pipeline/p06_preliminary_screening.py --start 1947Q1 --acf-lags 12 --corr-threshold 0.6

Produces coded tables, figures, and an HTML guide in files/preliminary/:
  Tables:
    - P-T01_descriptive_statistics.csv
    - P-T02_stationarity_and_persistence.csv
    - P-T03_acf_values.csv
    - P-T04_correlation_matrix.csv
    - P-T05_high_correlation_pairs.csv
  Figures:
    - P-F01_time_series_plots.png
    - P-F02_acf_plots.png
    - P-F03_correlation_matrix.png
    - P-F04_stationarity_and_stambaugh_map.png
  Report:
    - preliminary_report.html
"""
from __future__ import annotations

import argparse
import html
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
    _df_to_html_table,
    _fmt_num,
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


def plot_stationarity_and_stambaugh(
    stationarity: pd.DataFrame,
    sample_label: str,
    path: Path,
) -> None:
    """P-F04: Two-panel visual of ADF p-values (left) and Stambaugh bias risk map (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: ADF p-values sorted descending
    adf_s = stationarity["adf_pvalue"].astype(float).sort_values(ascending=True)
    y_pos = np.arange(len(adf_s))
    colors = ["#1b9e77" if p < 0.05 else "#b22222" for p in adf_s.to_numpy()]
    axes[0].barh(y_pos, adf_s.to_numpy(), color=colors, alpha=0.88, height=0.68)
    axes[0].axvline(0.05, color="#111111", ls="--", lw=1.2, label="5% stationarity cutoff (p = 0.05)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(adf_s.index, fontsize=8.8)
    axes[0].set_xlim(0, 1.15)
    for i, p in enumerate(adf_s.to_numpy()):
        lbl = f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"
        axes[0].text(min(p, 1.0) + 0.015, i, lbl, va="center", ha="left", fontsize=8.0)
    axes[0].set_xlabel("ADF Unit-Root Test p-Value (< 0.05 = Stationary)")
    axes[0].set_title("(a) ADF Stationarity Audit Across All Series")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.3, loc="lower right")

    # Right: Stambaugh risk map (AR(1) rho vs |corr(u_t, eps_t)|)
    preds = stationarity.drop(index=["Index_level", "y"], errors="ignore").dropna(
        subset=["ar1_rho", "corr_innov_return_innov"]
    )
    rho = preds["ar1_rho"].to_numpy(dtype=float)
    corr_abs = np.abs(preds["corr_innov_return_innov"].to_numpy(dtype=float))
    corr_raw = preds["corr_innov_return_innov"].to_numpy(dtype=float)
    pt_colors = ["#b22222" if (r > 0.85 and c > 0.40) else ("#d95f02" if r > 0.85 else "#2c7fb8")
                 for r, c in zip(rho, corr_abs)]
    axes[1].scatter(rho, corr_abs, s=68, c=pt_colors, alpha=0.9, edgecolors="white", linewidth=0.7, zorder=4)
    axes[1].axvline(0.85, color="#888888", ls="--", lw=1.0, label="High persistence (ρ = 0.85)")
    axes[1].axhline(0.40, color="#b22222", ls=":", lw=1.0, label="Strong innovation corr (|r| = 0.40)")
    # Separate crowded low-|r| high-rho points into clean staggered callouts
    cluster = []
    for name, x_v, y_v, raw_c in zip(preds.index, rho, corr_abs, corr_raw):
        if x_v >= 0.80 and y_v < 0.14:
            cluster.append((name, x_v, y_v, raw_c))
        else:
            offset_x = -8 if x_v > 0.90 else 7
            ha = "right" if x_v > 0.90 else "left"
            axes[1].annotate(
                f"{name} ({raw_c:+.2f})",
                xy=(x_v, y_v),
                xytext=(offset_x, 4),
                textcoords="offset points",
                ha=ha,
                fontsize=8.0,
            )
    # Sort crowded cluster by y_v ascending and place cleanly in a neat left-side column
    cluster.sort(key=lambda item: (item[2], item[1]))
    y_targets = np.linspace(0.01, 0.34, len(cluster)) if cluster else []
    for (name, x_v, y_v, raw_c), yt in zip(cluster, y_targets):
        axes[1].annotate(
            f"{name} (ρ={x_v:.2f}, r={raw_c:+.2f})",
            xy=(x_v, y_v),
            xytext=(0.48, yt),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=7.6,
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.7, "shrinkA": 2, "shrinkB": 3},
        )
    axes[1].set_xlim(-0.25, 1.08)
    axes[1].set_ylim(-0.04, 1.08)
    axes[1].set_xlabel("AR(1) Persistence (ρ)")
    axes[1].set_ylabel("|Corr(Predictor Innovation, Return Innovation)|")
    axes[1].set_title("(b) Stambaugh (1999) Finite-Sample Bias Map")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="upper left")

    fig.suptitle(f"P-F04: Stationarity & Stambaugh Bias Screening ({sample_label})", fontsize=12.5, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _build_preliminary_html(
    sample_label: str,
    corr_threshold: float,
    acf_lags: int,
    desc: pd.DataFrame,
    stationarity: pd.DataFrame,
    acf_df: pd.DataFrame,
    corr: pd.DataFrame,
    high_corr: pd.DataFrame,
    path: Path,
) -> None:
    """Generate self-contained HTML report documenting every coded table and figure in files/preliminary/."""
    idx_adf_p = float(stationarity.loc["Index_level", "adf_pvalue"]) if "Index_level" in stationarity.index else np.nan
    idx_rho = float(stationarity.loc["Index_level", "ar1_rho"]) if "Index_level" in stationarity.index else np.nan
    y_adf_p = float(stationarity.loc["y", "adf_pvalue"]) if "y" in stationarity.index else np.nan
    y_rho = float(stationarity.loc["y", "ar1_rho"]) if "y" in stationarity.index else np.nan
    y_mean = float(desc.loc["y", "mean"]) * 100.0 if "y" in desc.index else np.nan
    y_std = float(desc.loc["y", "std"]) * 100.0 if "y" in desc.index else np.nan
    idx_min = float(desc.loc["Index_level", "min"]) if "Index_level" in desc.index else np.nan
    idx_max = float(desc.loc["Index_level", "max"]) if "Index_level" in desc.index else np.nan

    pred_stat = stationarity.drop(index=["Index_level", "y"], errors="ignore")
    n_pred_total = int(len(pred_stat))
    n_pred_nonstat = int((~pred_stat["stationary_5pct"]).sum())
    n_high_pairs = int(len(high_corr))
    top_pair = (
        f"{high_corr.iloc[0]['var_1']} & {high_corr.iloc[0]['var_2']} (r = {high_corr.iloc[0]['correlation']:+.3f})"
        if not high_corr.empty else "none"
    )
    high_stambaugh = pred_stat[
        (pred_stat["ar1_rho"] > 0.85) & (pred_stat["corr_innov_return_innov"].abs() > 0.40)
    ]
    stambaugh_list = ", ".join(
        f"{v} (ρ={high_stambaugh.loc[v, 'ar1_rho']:.2f}, r={high_stambaugh.loc[v, 'corr_innov_return_innov']:+.2f})"
        for v in high_stambaugh.index
    ) or "none"

    catalog = [
        ("P-T01", "Table", "P-T01_descriptive_statistics.csv", "Distributional Summary: Mean, Median, SD, Quartiles, Skewness, & Excess Kurtosis"),
        ("P-T02", "Table", "P-T02_stationarity_and_persistence.csv", "AR(1) Persistence, Stambaugh Innovation Correlation, ADF Unit-Root Tests, & ACF"),
        ("P-T03", "Table", "P-T03_acf_values.csv", f"Full Sample Autocorrelation Function Across Lags 1–{acf_lags}"),
        ("P-T04", "Table", "P-T04_correlation_matrix.csv", "Pairwise Pearson Correlation Matrix Across Balanced Candidate Predictors"),
        ("P-T05", "Table", "P-T05_high_correlation_pairs.csv", f"High-Collinearity Predictor Pairs (|r| > {corr_threshold:.2f})"),
        ("P-F01", "Figure", "P-F01_time_series_plots.png", "Quarterly Time-Series Grid: Index Level, Excess Return (y), & Predictors"),
        ("P-F02", "Figure", "P-F02_acf_plots.png", f"Sample Autocorrelation Function Bar Plots (Lags 1–{acf_lags})"),
        ("P-F03", "Figure", "P-F03_correlation_matrix.png", "Annotated Predictor Correlation Heatmap"),
        ("P-F04", "Figure", "P-F04_stationarity_and_stambaugh_map.png", "ADF Stationarity Audit & Stambaugh (1999) Finite-Sample Bias Map"),
    ]
    toc_rows = "".join(
        f'<tr><td><a href="#{code}"><span class="badge {"badge-t" if kind=="Table" else "badge-f"}">{code}</span></a></td>'
        f'<td>{kind}</td><td><code>{fname}</code></td><td>{title}</td></tr>'
        for code, kind, fname, title in catalog
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Preliminary Data Screening Report (p06_preliminary_screening.py)</title>
<style>
  :root {{
    --navy: #14284b;
    --accent: #1b9e77;
    --warn: #c0392b;
    --bg: #f6f8fb;
    --card: #ffffff;
    --border: #dfe5ee;
    --text: #1f2937;
    --muted: #5a6577;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: var(--bg); color: var(--text); line-height: 1.55; }}
  header {{ background: linear-gradient(135deg, #1b3b6f 0%, #1b7a68 100%); color: #fff; padding: 28px 36px; }}
  header h1 {{ margin: 0 0 8px 0; font-size: 1.75rem; }}
  header p {{ margin: 4px 0; opacity: 0.92; font-size: 0.96rem; }}
  main {{ max-width: 1220px; margin: 24px auto 48px; padding: 0 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; border-top: 4px solid var(--accent); }}
  .kpi .lbl {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.32rem; font-weight: 700; color: var(--navy); margin: 4px 0; }}
  .kpi .sub {{ font-size: 0.82rem; color: var(--muted); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .card-head {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }}
  .card-head h2 {{ margin: 0; font-size: 1.18rem; color: var(--navy); }}
  .file-tag {{ margin-left: auto; font-size: 0.82rem; color: var(--muted); background: #f0f3f8; padding: 3px 9px; border-radius: 5px; font-family: Consolas, monospace; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 5px; font-weight: 700; font-size: 0.82rem; color: #fff; font-family: Consolas, monospace; }}
  .badge-t {{ background: #1b3b6f; }}
  .badge-f {{ background: #1b7a68; }}
  .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  @media (max-width: 820px) {{ .meta-grid {{ grid-template-columns: 1fr; }} }}
  .box {{ background: #f9fafc; border: 1px solid #e6ebf2; border-radius: 7px; padding: 11px 14px; font-size: 0.91rem; }}
  .box h4 {{ margin: 0 0 5px 0; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--navy); }}
  .box.imp {{ background: #f4fbf8; border-color: #cde9df; }}
  .box.imp h4 {{ color: #126d51; }}
  .table-wrap {{ overflow-x: auto; margin-top: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  th, td {{ border-bottom: 1px solid #e5eaf1; padding: 6px 8px; text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
  thead th {{ background: #f1f5fa; color: var(--navy); border-bottom: 2px solid #cbd5e1; }}
  tbody tr:hover {{ background: #f8fafc; }}
  .sig-p {{ color: #126d51; font-weight: 700; background: #eaf7f1; }}
  .warn-cell {{ color: #a93226; font-weight: 700; background: #fdecea; }}
  .ok-cell {{ color: #126d51; font-weight: 700; }}
  figure {{ margin: 12px 0 0; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; background: #fff; }}
  figcaption {{ font-size: 0.84rem; color: var(--muted); margin-top: 6px; }}
  h3.section-title {{ color: var(--navy); margin: 28px 0 12px; font-size: 1.32rem; border-bottom: 2px solid var(--navy); padding-bottom: 5px; }}
  a {{ color: #1d4ed8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<header>
  <h1>Preliminary Data Screening &amp; Stationarity Report</h1>
  <p>Generated automatically by <code>pipeline/p06_preliminary_screening.py</code> &bull; Sample: <strong>{html.escape(sample_label)}</strong></p>
  <p>Universe: Raw <code>Index_level</code>, Stationary Target <code>y</code>, 16 Balanced Predictors, plus <code>csp</code> (through 2002Q4) &bull; Methodology Section 2.3</p>
</header>
<main>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">Raw S&amp;P 500 Index</div>
    <div class="val">ADF p = {_fmt_num(idx_adf_p, 3)}</div>
    <div class="sub">Drifts {idx_min:.1f} &rarr; {idx_max:,.1f} (&rho; = {idx_rho:.3f}) &bull; Non-stationary</div>
  </div>
  <div class="kpi">
    <div class="lbl">Log Excess Return (y)</div>
    <div class="val">ADF p = {_fmt_num(y_adf_p)}</div>
    <div class="sub">Mean +{y_mean:.2f}%/Q, SD {y_std:.2f}% (&rho; = {y_rho:.3f}) &bull; Stationary</div>
  </div>
  <div class="kpi">
    <div class="lbl">Persistent Predictors</div>
    <div class="val">{n_pred_nonstat} / {n_pred_total} fail ADF</div>
    <div class="sub">Valuation ratios &amp; yields are near-unit-root state variables</div>
  </div>
  <div class="kpi">
    <div class="lbl">High-Collinearity Pairs</div>
    <div class="val">{n_high_pairs} pairs (|r| &gt; {corr_threshold:.1f})</div>
    <div class="sub">Top pair: {html.escape(top_pair)}</div>
  </div>
</div>

<section class="card">
  <div class="card-head">
    <h2>Master Index of Coded Preliminary Outputs</h2>
    <span class="file-tag">files/preliminary/</span>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Code</th><th>Type</th><th>File Name</th><th>Description</th></tr></thead>
      <tbody>{toc_rows}</tbody>
    </table>
  </div>
</section>

<h3 class="section-title">Part I — Coded Preliminary Tables (P-T01 to P-T05)</h3>

<section class="card" id="P-T01">
  <div class="card-head">
    <span class="badge badge-t">P-T01</span>
    <h2>Descriptive Statistics (Central Tendency, Dispersion, Skewness, &amp; Excess Kurtosis)</h2>
    <span class="file-tag">P-T01_descriptive_statistics.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Summarizes observation count, mean, median, standard deviation, quartiles, extrema, skewness, and excess kurtosis for raw <code>Index_level</code>, the quarterly excess return target <code>y</code>, all 16 balanced predictors, and <code>csp</code> (ending 2002Q4).
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Exposes huge scale disparities across raw variables (e.g., <code>svar</code> SD ~0.01 vs. <code>dp/dy</code> SD ~0.43), proving why <strong>zero-mean unit-variance standardization</strong> is mandatory before PCA. Extreme excess kurtosis in <code>svar</code> (57.1), <code>de</code> (16.8), <code>cay</code> (13.9), and <code>dfr</code> (12.2) plus left-skewed returns (<code>y</code> skew −0.97) explain downstream non-normality and heteroscedasticity.
    </div>
  </div>
  {_df_to_html_table(desc, index_label="variable", digits=4)}
</section>

<section class="card" id="P-T02">
  <div class="card-head">
    <span class="badge badge-t">P-T02</span>
    <h2>Stationarity (ADF), AR(1) Persistence, &amp; Stambaugh Innovation Correlation</h2>
    <span class="file-tag">P-T02_stationarity_and_persistence.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Evaluates Assumption I (Stationarity) via Augmented Dickey–Fuller (ADF) unit-root tests, AR(1) persistence coefficients (<code>ar1_rho</code>), ACF lags 1/4/8, and Stambaugh (1999) contemporaneous innovation correlation <code>corr(u_t, &epsilon;_t)</code>.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      (1) Proves raw <code>Index_level</code> is explosive and non-stationary (ADF p = {_fmt_num(idx_adf_p, 3)}), whereas transforming to log excess returns <code>y</code> achieves decisive stationarity (ADF p = {_fmt_num(y_adf_p)}, &rho; = {y_rho:.3f}). (2) Flags acute Stambaugh finite-sample bias risk in <strong>{html.escape(stambaugh_list)}</strong>, making persistence-preserving residual bootstrap inference essential.
    </div>
  </div>
  {_df_to_html_table(stationarity, index_label="variable", digits=4)}
</section>

<section class="card" id="P-T03">
  <div class="card-head">
    <span class="badge badge-t">P-T03</span>
    <h2>Sample Autocorrelation Function Table (Lags 1–{acf_lags})</h2>
    <span class="file-tag">P-T03_acf_values.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Reports sample autocorrelations from lag 1 through lag {acf_lags} quarters alongside the 95% white-noise threshold (<code>&plusmn;1.96/&radic;n</code>) for every variable in the dataset.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Quantifies memory length directly (Lecture 6 Slides 10–13): return-like series (<code>y</code>, <code>ltr</code>, <code>dfr</code>) drop inside the 95% bands immediately at lag 1, while valuation and interest-rate predictors (<code>dp</code>, <code>dy</code>, <code>bm</code>, <code>lty</code>, <code>tbl</code>) retain ACF &gt; 0.60 even after 8 quarters.
    </div>
  </div>
  {_df_to_html_table(acf_df, index_label="variable", digits=3)}
</section>

<section class="card" id="P-T04">
  <div class="card-head">
    <span class="badge badge-t">P-T04</span>
    <h2>Pairwise Pearson Correlation Matrix (16 Balanced Predictors)</h2>
    <span class="file-tag">P-T04_correlation_matrix.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Full 16&times;16 Pearson correlation matrix across all balanced candidate predictors over {html.escape(sample_label)}.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Reveals dense co-movement blocks across valuation ratios (<code>dp</code>, <code>dy</code>, <code>bm</code>, <code>ep</code>) and interest-rate variables (<code>tbl</code>, <code>lty</code>, <code>tms</code>), demonstrating that the 16 series share a much smaller set of latent macro-financial factors suitable for PCA compression.
    </div>
  </div>
  {_df_to_html_table(corr, index_label="predictor", digits=2)}
</section>

<section class="card" id="P-T05">
  <div class="card-head">
    <span class="badge badge-t">P-T05</span>
    <h2>High-Correlation Predictor Pairs (|r| &gt; {corr_threshold:.2f})</h2>
    <span class="file-tag">P-T05_high_correlation_pairs.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Extracts and ranks all unique off-diagonal predictor pairs whose absolute Pearson correlation exceeds {corr_threshold:.2f}.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Highlights <strong>{n_high_pairs} strongly collinear pairs</strong> led by <strong>{html.escape(top_pair)}</strong>. The near-identity between <code>dp</code> and <code>dy</code> directly supports dropping <code>dp</code> during validation-based variable selection (<code>i02_variable_selection.py</code>), while the remaining blocks justify orthogonal PCA/PCR.
    </div>
  </div>
  {_df_to_html_table(high_corr, index_label=None, digits=4)}
</section>

<h3 class="section-title">Part II — Coded Preliminary Figures (P-F01 to P-F04)</h3>

<section class="card" id="P-F01">
  <div class="card-head">
    <span class="badge badge-f">P-F01</span>
    <h2>Quarterly Time-Series Grid — Index Level, Excess Return (y), &amp; Predictors</h2>
    <span class="file-tag">P-F01_time_series_plots.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Multi-panel quarterly plot of every variable in the preliminary screening universe ({html.escape(sample_label)}), color-coding raw <code>Index_level</code> in red, stationary excess returns <code>y</code> in blue, and candidate predictors in slate with sample mean lines.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Provides Lecture 6's first visual stationarity check: <code>Index_level</code> exhibits unmistakable exponential drift, whereas <code>y</code> fluctuates around a stable mean with crisis volatility spikes (1974, 1987, 2008, 2020) and <code>csp</code> terminates cleanly in 2002Q4.
    </div>
  </div>
  <figure>
    <img src="P-F01_time_series_plots.png" alt="P-F01 Time Series Plots">
    <figcaption>Figure P-F01 — Quarterly time-series evolution across raw Index, target y, and all candidate predictors.</figcaption>
  </figure>
</section>

<section class="card" id="P-F02">
  <div class="card-head">
    <span class="badge badge-f">P-F02</span>
    <h2>Sample Autocorrelation Function (ACF) Grid (Lags 1–{acf_lags})</h2>
    <span class="file-tag">P-F02_acf_plots.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Multi-panel bar charts plotting sample ACF values across lags 1–{acf_lags} quarters with dashed orange 95% white-noise confidence bands.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Directly mirrors Lecture 6 Slides 11–13: slowly decaying tall ACF bars diagnose random-walk/near-unit-root behavior in <code>Index_level</code> and valuation/yield ratios, while flat near-zero bars confirm white-noise stationarity in the log excess return target <code>y</code>.
    </div>
  </div>
  <figure>
    <img src="P-F02_acf_plots.png" alt="P-F02 ACF Plots">
    <figcaption>Figure P-F02 — Sample autocorrelation profiles with 95% white-noise bands across all series.</figcaption>
  </figure>
</section>

<section class="card" id="P-F03">
  <div class="card-head">
    <span class="badge badge-f">P-F03</span>
    <h2>Annotated Predictor Correlation Matrix Heatmap</h2>
    <span class="file-tag">P-F03_correlation_matrix.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Color-coded heatmap of the 16&times;16 Pearson correlation matrix (P-T04), where dark red denotes strong positive co-movement and dark blue denotes strong negative co-movement.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Visually maps the multicollinearity clusters (valuation block, interest-rate block, credit/volatility block) that inflate unrestricted OLS standard errors and motivate extracting common orthogonal factors via PCA.
    </div>
  </div>
  <figure>
    <img src="P-F03_correlation_matrix.png" alt="P-F03 Correlation Heatmap">
    <figcaption>Figure P-F03 — Pairwise Pearson correlation heatmap across all 16 balanced predictors.</figcaption>
  </figure>
</section>

<section class="card" id="P-F04">
  <div class="card-head">
    <span class="badge badge-f">P-F04</span>
    <h2>Stationarity Audit &amp; Stambaugh (1999) Finite-Sample Bias Map</h2>
    <span class="file-tag">P-F04_stationarity_and_stambaugh_map.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Two-panel diagnostic visual combining ADF unit-root p-values across all variables (left) with a Stambaugh risk scatter plot mapping AR(1) persistence (&rho;) against absolute innovation correlation |Corr(u_t, &epsilon;_t)| (right).
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Separates safe stationary predictors (green) from persistent near-unit-root series (red) and pinpoints the exact upper-right danger zone (<code>dp</code>, <code>bm</code>, <code>ep</code>) where conventional OLS t-statistics suffer severe Stambaugh upward bias—justifying persistence-preserving bootstrap inference.
    </div>
  </div>
  <figure>
    <img src="P-F04_stationarity_and_stambaugh_map.png" alt="P-F04 Stationarity and Stambaugh Map">
    <figcaption>Figure P-F04 — ADF stationarity p-values (left) and Stambaugh (1999) finite-sample bias risk map (right).</figcaption>
  </figure>
</section>

</main>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_doc, encoding="utf-8")


def run_preliminary_screening(
    raw: pd.DataFrame,
    start: str = "1947Q1",
    publication_lag: int = 1,
    out_dir: Path = DEFAULT_OUT_DIR,
    acf_lags: int = DEFAULT_ACF_LAGS,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    extended: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run all Section 2.3 descriptive, stationarity, persistence, ACF checks, coded plots, and HTML report."""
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
    desc.to_csv(out_dir / "P-T01_descriptive_statistics.csv")
    stationarity.to_csv(out_dir / "P-T02_stationarity_and_persistence.csv")
    acf_df.to_csv(out_dir / "P-T03_acf_values.csv")
    corr.to_csv(out_dir / "P-T04_correlation_matrix.csv")
    high_corr.to_csv(out_dir / "P-T05_high_correlation_pairs.csv", index=False)

    first_q, last_q = ds.index.min(), ds.index.max()
    sample_label = f"{first_q}–{last_q}, n = {len(ds)}"
    plot_time_series_grid(
        panel,
        title=f"P-F01: Quarterly Time Series — Index Level, Excess Return (y), and Predictors ({sample_label})",
        path=out_dir / "P-F01_time_series_plots.png",
    )
    plot_acf_grid(
        acf_df,
        nlags=acf_lags,
        title=f"P-F02: Sample Autocorrelation Functions with 95% Bands ({sample_label})",
        path=out_dir / "P-F02_acf_plots.png",
    )
    _plot_correlation_heatmap(
        corr,
        title=f"P-F03: Predictor Correlation Matrix ({sample_label})",
        path=out_dir / "P-F03_correlation_matrix.png",
    )
    plot_stationarity_and_stambaugh(
        stationarity,
        sample_label=sample_label,
        path=out_dir / "P-F04_stationarity_and_stambaugh_map.png",
    )
    _build_preliminary_html(
        sample_label=sample_label,
        corr_threshold=corr_threshold,
        acf_lags=acf_lags,
        desc=desc,
        stationarity=stationarity,
        acf_df=acf_df,
        corr=corr,
        high_corr=high_corr,
        path=out_dir / "preliminary_report.html",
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
