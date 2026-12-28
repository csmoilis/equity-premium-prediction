"""p05: Compute and save a correlation matrix heatmap of the predictors from the configured sample start.

Usage:
    python pipeline/p05_correlation_matrix.py
    python pipeline/p05_correlation_matrix.py --start 1947Q1 --include-target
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.p02_data_loader import load_quarterly  # noqa: E402
from pipeline.p03_features import (  # noqa: E402
    EXTENDED_PREDICTORS,
    PREDICTORS,
    build_dataset,
    build_predictors,
)

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

DEFAULT_START = "1947Q1"
DEFAULT_OUT = ROOT / "files" / "C-F01_correlation_matrix.png"


def plot_correlation_matrix(corr: pd.DataFrame, title: str, path: Path) -> None:
    """Render and save a clean annotated correlation matrix heatmap."""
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


def compute_and_save_correlation(
    data_path: Path,
    sheet: str = "Quarterly",
    start: str = DEFAULT_START,
    publication_lag: int = 1,
    include_target: bool = False,
    extended: bool = True,
    out_path: Path = DEFAULT_OUT,
) -> pd.DataFrame:
    """Load data, compute the correlation matrix from `start` to the last date, and save the image."""
    raw = load_quarterly(data_path, sheet)
    pred_cols = EXTENDED_PREDICTORS if extended else PREDICTORS
    if include_target:
        ds = build_dataset(raw, start=start, publication_lag=publication_lag, extended=extended)
        cols = pred_cols + ["y"]
        sample = ds[cols]
    else:
        x = build_predictors(raw, publication_lag=publication_lag, extended=extended)
        sample = x[x.index >= pd.Period(start, freq="Q")].dropna()

    corr = sample.corr()
    first_q, last_q = sample.index.min(), sample.index.max()
    title = f"C-F01: Predictor Correlation Matrix ({first_q}–{last_q}, n = {len(sample)})"
    plot_correlation_matrix(corr, title, out_path)
    return corr


def main() -> pd.DataFrame:
    ap = argparse.ArgumentParser(
        description="Compute and save a correlation matrix image of the predictors from the sample start."
    )
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    ap.add_argument("--data", default=None, help="Override path to PredictorData2025.xlsx")
    ap.add_argument("--start", default=None, help="Start quarter (defaults to data.start in config.yaml)")
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="Output image path (default: files/correlation_matrix.png)",
    )
    ap.add_argument(
        "--include-target",
        action="store_true",
        help="Also include next-quarter log excess return (y) in the correlation matrix",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    start_q = args.start or cfg["data"]["start"]
    data_path = Path(args.data or cfg["data"]["path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    corr = compute_and_save_correlation(
        data_path=data_path,
        sheet=cfg["data"]["sheet"],
        start=start_q,
        publication_lag=cfg["data"]["publication_lag"],
        include_target=args.include_target,
        out_path=out_path,
    )

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"Correlation matrix saved to {out_path}\n")
    print(corr)
    return corr


if __name__ == "__main__":
    main()
