"""Figures for the MVP."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluation import cssed  # noqa: E402


def _periods_to_dates(idx: pd.Index) -> pd.DatetimeIndex:
    return pd.PeriodIndex(idx, freq="Q").to_timestamp(how="end")


def plot_cssed(fc: pd.DataFrame, path: Path) -> None:
    dates = _periods_to_dates(fc.index)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dates, cssed(fc["y"], fc["yhat_pca_ols"], fc["yhat_hist_mean"]), label="PCA-OLS vs historical mean")
    ax.plot(dates, cssed(fc["y"], fc["yhat_kitchen_ols"], fc["yhat_hist_mean"]), label="Kitchen-sink OLS vs historical mean")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Cumulative squared-error difference (positive = model beats historical mean)")
    ax.set_ylabel("CSSED")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scree(explained_ratio: np.ndarray, k: int, path: Path) -> None:
    comp = np.arange(1, len(explained_ratio) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(comp, explained_ratio, color="steelblue", label="Individual")
    ax.plot(comp, np.cumsum(explained_ratio), marker="o", color="darkred", label="Cumulative")
    ax.axhline(0.8, ls="--", color="gray", lw=0.8, label="80% threshold")
    ax.axvline(k + 0.5, ls=":", color="green", label=f"k = {k}")
    ax.set_xticks(comp)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of variance")
    ax.set_title("Scree plot of standardised predictors (full sample)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weights(weights: pd.DataFrame, path: Path) -> None:
    dates = _periods_to_dates(weights.index)
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in weights.columns:
        ax.plot(dates, weights[c], label=c, lw=1.2)
    ax.set_title("Mean-variance equity weight over time")
    ax.set_ylabel("Weight in equities")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forecasts(fc: pd.DataFrame, path: Path) -> None:
    dates = _periods_to_dates(fc.index)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dates, fc["y"], color="lightgray", lw=0.8, label="Realised log excess return")
    ax.plot(dates, fc["yhat_hist_mean"], label="Historical mean")
    ax.plot(dates, fc["yhat_pca_ols"], label="PCA-OLS")
    ax.plot(dates, fc["yhat_kitchen_ols"], label="Kitchen-sink OLS", lw=0.9)
    ax.set_title("Out-of-sample forecasts of the next-quarter log excess return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
