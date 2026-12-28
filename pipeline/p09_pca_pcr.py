"""p09: Multivariate OLS benchmark, Full-Set PCA & PCR, diagnostics, bootstrap, recursive OOS, & portfolio CER.

Usage:
    python pipeline/p09_pca_pcr.py
    python pipeline/p09_pca_pcr.py --start 1947Q1 --oos-start 2005Q1 --variance-threshold 0.80 --bootstrap-reps 1000

Implements Sections 3.4–3.8 of Methodology_Quantitative_Paper.docx:
  1. Full-set predictor standardisation and eigendecomposition of the sample correlation matrix
     Sigma_hat = (1 / (T - 1)) Z'Z = V Lambda V', producing orthogonal components P = ZV.
  2. Component retention diagnostics: variance shares, scree plot, and Bai & Ng (2002) IC1/IC2/IC3.
  3. Economic interpretability: eigenvector loadings V, predictor-to-PC correlations Corr(X_i, PC_j),
     auxiliary R^2 (individual and joint communality), and implied original-predictor PCR weights.
  4. In-sample Principal Component Regression (PCR) vs. unrestricted multivariate OLS:
     VIF comparison, classical / White / Newey-West HAC SEs, Breusch-Pagan, White,
     Breusch-Godfrey LM, Jarque-Bera, Ramsey RESET, quadratic PC curvature test, residual plots,
     and Stambaugh-preserving residual-resampling bootstrap p-values under H0.
  5. Recursive expanding-window out-of-sample evaluation (strictly train-only scaling and PCA
     at every forecast origin t), reporting unrestricted and Campbell & Thompson (2008)
     non-negativity truncated R^2_OS, RMSE, MAE, Clark & McCracken (2001) MSE-F, Clark & West (2007),
     CSSED curves, and mean-variance portfolio CER vs. historical-average and all-equity benchmarks.

Outputs are saved to files/pca_pcr/.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import yaml  # noqa: E402
from statsmodels.tools.sm_exceptions import SingularMatrixWarning, ValueWarning  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.p02_data_loader import load_quarterly  # noqa: E402
from pipeline.p03_features import (  # noqa: E402
    DEFAULT_EXCLUDED_PREDICTORS,
    EXTENDED_PREDICTORS,
    PREDICTORS,
    build_dataset,
    log_excess_return,
)
from pipeline.p04_diagnostics import (  # noqa: E402
    quadratic_linearity_test,
    regression_diagnostics,
    residual_bootstrap_ols,
    vif_table,
)
from pipeline.p07_models import (  # noqa: E402
    TrainOnlyPCA,
    bai_ng_k,
    bai_ng_table,
    choose_k_variance,
    fit_ols,
    predict_ols,
    select_k,
)
from pipeline.p08_evaluation import (  # noqa: E402
    clark_west,
    cssed,
    ct_truncate,
    economic_value,
    mae,
    mse_f_stat,
    oos_r2,
    rmse,
    variance_forecast,
)

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
warnings.filterwarnings("ignore", category=SingularMatrixWarning)
warnings.filterwarnings("ignore", category=ValueWarning)

DEFAULT_OUT_DIR = ROOT / "files" / "pca_pcr"
DEFAULT_BOOTSTRAP_REPS = 1000
DEFAULT_SEED = 42


def fit_full_sample_pca(
    x: pd.DataFrame,
    variance_threshold: float = 0.80,
) -> dict:
    """Standardise all predictors, extract PCs, and compute interpretability tables."""
    predictors = list(x.columns)
    tp = TrainOnlyPCA().fit(x.to_numpy(dtype=float))
    z = pd.DataFrame(
        tp.scaler.transform(x.to_numpy(dtype=float)),
        index=x.index,
        columns=predictors,
    )
    pc_names = [f"PC{i + 1}" for i in range(len(predictors))]
    pcs = pd.DataFrame(tp.transform(x.to_numpy(dtype=float)), index=x.index, columns=pc_names)

    eigenvalues = np.asarray(tp.pca.explained_variance_, dtype=float)
    ratio = np.asarray(tp.pca.explained_variance_ratio_, dtype=float)
    k_var = choose_k_variance(ratio, variance_threshold)

    bn_tab = bai_ng_table(z.to_numpy(dtype=float))
    bn_opt = {c: int(bai_ng_k(z.to_numpy(dtype=float), c)) for c in ("IC1", "IC2", "IC3")}

    variance_table = pd.DataFrame(
        {
            "eigenvalue": eigenvalues,
            "explained_variance_ratio": ratio,
            "cumulative_variance_ratio": np.cumsum(ratio),
        },
        index=pd.Index(pc_names, name="component"),
    )

    loadings = pd.DataFrame(tp.pca.components_.T, index=pd.Index(predictors, name="predictor"), columns=pc_names)

    corr_x_pc = pd.DataFrame(index=pd.Index(predictors, name="predictor"), columns=pc_names, dtype=float)
    for col in predictors:
        for pc in pc_names:
            corr_x_pc.loc[col, pc] = float(np.corrcoef(z[col], pcs[pc])[0, 1])

    retained_pcs = pc_names[:k_var]
    aux_r2 = pd.DataFrame(index=pd.Index(predictors, name="predictor"))
    for pc in retained_pcs:
        aux_r2[f"r2_{pc}"] = corr_x_pc[pc] ** 2
    aux_r2[f"communality_PC1_to_PC{k_var}"] = aux_r2[[f"r2_{pc}" for pc in retained_pcs]].sum(axis=1)

    return {
        "pca_model": tp,
        "z": z,
        "pcs": pcs,
        "k_var": int(k_var),
        "retained_pcs": retained_pcs,
        "bai_ng_table": bn_tab,
        "bai_ng_optimal": bn_opt,
        "variance_table": variance_table,
        "loadings": loadings,
        "corr_x_pc": corr_x_pc,
        "auxiliary_r2": aux_r2,
    }


def fit_insample_pcr_and_diagnostics(
    y: pd.Series,
    x: pd.DataFrame,
    pca_info: dict,
    bg_lags: int = 4,
    hac_lags: int | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Fit full-sample PCR and unrestricted multivariate OLS with complete diagnostics & bootstrap."""
    retained = pca_info["retained_pcs"]
    pcs_m = pca_info["pcs"][retained]
    z = pca_info["z"]

    pcr_coefs, pcr_tests = regression_diagnostics(y, pcs_m, bg_lags=bg_lags, hac_lags=hac_lags)
    ols_coefs, ols_tests = regression_diagnostics(y, z, bg_lags=bg_lags, hac_lags=hac_lags)

    pcr_quad = quadratic_linearity_test(y, pcs_m)
    ols_quad = quadratic_linearity_test(y, z)
    pcr_tests.loc["Quadratic terms joint F-test"] = [pcr_quad["f_stat"], pcr_quad["p_value"]]
    ols_tests.loc["Quadratic terms joint F-test"] = [ols_quad["f_stat"], ols_quad["p_value"]]

    pcr_boot = residual_bootstrap_ols(y, pcs_m, n_boot=n_boot, seed=seed)
    ols_boot = residual_bootstrap_ols(y, z, n_boot=n_boot, seed=seed)

    pcr_coefs["boot_se"] = np.nan
    pcr_coefs["boot_p_two_sided"] = np.nan
    pcr_coefs.loc[retained, "boot_se"] = pcr_boot["boot_se"]
    pcr_coefs.loc[retained, "boot_p_two_sided"] = pcr_boot["boot_p_two_sided"]

    ols_coefs["boot_se"] = np.nan
    ols_coefs["boot_p_two_sided"] = np.nan
    ols_coefs.loc[list(z.columns), "boot_se"] = ols_boot["boot_se"]
    ols_coefs.loc[list(z.columns), "boot_p_two_sided"] = ols_boot["boot_p_two_sided"]

    vif_raw = vif_table(z).rename(columns={"VIF": "VIF_raw_predictors"})
    vif_pc = vif_table(pcs_m).rename(columns={"VIF": "VIF_pca_components"})

    loadings_m = pca_info["loadings"][retained]
    gamma_m = pcr_coefs.loc[retained, "coef"]
    implied = loadings_m.to_numpy(dtype=float) @ gamma_m.to_numpy(dtype=float)
    implied_df = pd.DataFrame(
        {
            "implied_pcr_coef": implied,
            "abs_implied_pcr_coef": np.abs(implied),
            "multivariate_ols_coef": ols_coefs.loc[list(z.columns), "coef"].to_numpy(dtype=float),
        },
        index=pd.Index(list(z.columns), name="predictor"),
    )
    total_abs = float(implied_df["abs_implied_pcr_coef"].sum())
    implied_df["implied_share_pct"] = (
        100.0 * implied_df["abs_implied_pcr_coef"] / total_abs if total_abs > 0 else 0.0
    )
    implied_df = implied_df.sort_values("abs_implied_pcr_coef", ascending=False)

    X_pcr = sm.add_constant(pcs_m.astype(float), has_constant="add")
    pcr_fit = sm.OLS(y.astype(float), X_pcr).fit()
    ols_fit = sm.OLS(y.astype(float), sm.add_constant(z.astype(float), has_constant="add")).fit()

    diagnostics_table = pd.concat({"pcr": pcr_tests, "multivariate_ols": ols_tests}, axis=1)
    fit_summary = pd.DataFrame(
        {
            "pcr": {
                "n": pcr_tests.attrs["n"],
                "n_regressors": len(retained),
                "r2": pcr_tests.attrs["r2"],
                "adj_r2": pcr_tests.attrs["adj_r2"],
                "aic": float(pcr_fit.aic),
                "bic": float(pcr_fit.bic),
            },
            "multivariate_ols": {
                "n": ols_tests.attrs["n"],
                "n_regressors": z.shape[1],
                "r2": ols_tests.attrs["r2"],
                "adj_r2": ols_tests.attrs["adj_r2"],
                "aic": float(ols_fit.aic),
                "bic": float(ols_fit.bic),
            },
        }
    )

    return {
        "pcr_coefs": pcr_coefs,
        "ols_coefs": ols_coefs,
        "diagnostics": diagnostics_table,
        "fit_summary": fit_summary,
        "vif_raw": vif_raw,
        "vif_pc": vif_pc,
        "implied_effects": implied_df,
        "pcr_fitted": pcr_fit.fittedvalues,
        "pcr_resid": pcr_fit.resid,
    }


def run_recursive_oos_pcr(
    ds: pd.DataFrame,
    predictors: list[str],
    oos_start: str = "2005Q1",
    k_method: str = "variance",
    variance_threshold: float = 0.80,
    bai_ng_criterion: str = "IC2",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recursive expanding-window OOS evaluation of Full PCA-PCR and Multivariate OLS.

    At every target quarter q >= oos_start, only rows with target_quarter < q are used to fit
    scalers, PCA loadings, component count k, and OLS coefficients (zero look-ahead leakage).
    """
    start = pd.Period(oos_start, freq="Q")
    targets = ds["target_quarter"]
    rows, klog = [], []

    for i in range(len(ds)):
        q = targets.iloc[i]
        if q < start:
            continue
        train_mask = (targets < q).to_numpy()
        tr = ds[train_mask]

        x_tr = tr[predictors].to_numpy(dtype=float)
        x_te = ds[predictors].iloc[[i]].to_numpy(dtype=float)
        y_tr = tr["y"].to_numpy(dtype=float)

        # 1. Full-set train-only PCA + PCR (Methodology Section 3.6)
        tp = TrainOnlyPCA().fit(x_tr)
        f_tr = tp.transform(x_tr)
        f_te = tp.transform(x_te)
        z_tr = tp.scaler.transform(x_tr)
        z_te = tp.scaler.transform(x_te)
        k = select_k(tp, z_tr, k_method, variance_threshold, bai_ng_criterion)

        pcr_res = fit_ols(y_tr, f_tr[:, :k])
        yhat_pcr = float(predict_ols(pcr_res, f_te[:, :k])[0])

        # 2. Unrestricted multivariate OLS benchmark (Methodology Section 3.4)
        ols_res = fit_ols(y_tr, z_tr)
        yhat_ols = float(predict_ols(ols_res, z_te)[0])

        # 3. Prevailing historical average benchmark
        yhat_mean = float(y_tr.mean())

        rows.append({
            "target_quarter": q,
            "predictor_quarter": ds.index[i],
            "n_train": int(train_mask.sum()),
            "k_full_pca": int(k),
            "y": float(ds["y"].iloc[i]),
            "rf_next": float(ds["rf_next"].iloc[i]),
            "yhat_hist_mean": yhat_mean,
            "yhat_pcr": yhat_pcr,
            "yhat_pcr_ct": float(max(0.0, yhat_pcr)),
            "yhat_multivariate_ols": yhat_ols,
            "yhat_multivariate_ols_ct": float(max(0.0, yhat_ols)),
        })
        klog.append({
            "target_quarter": q,
            "n_train": int(train_mask.sum()),
            "k_full_pca": int(k),
            "cum_var_k": float(np.cumsum(tp.pca.explained_variance_ratio_)[k - 1]),
        })

    if not rows:
        raise ValueError(f"No forecast quarters found for oos_start={oos_start}")

    fc = pd.DataFrame(rows).set_index("target_quarter")
    k_df = pd.DataFrame(klog).set_index("target_quarter")

    model_specs = [
        ("historical_mean", "yhat_hist_mean", False),
        ("pcr_full_pca", "yhat_pcr", False),
        ("pcr_full_pca_ct", "yhat_pcr_ct", True),
        ("multivariate_ols", "yhat_multivariate_ols", False),
        ("multivariate_ols_ct", "yhat_multivariate_ols_ct", True),
    ]
    y_true = fc["y"].to_numpy(dtype=float)
    y_bench = fc["yhat_hist_mean"].to_numpy(dtype=float)
    metric_rows = []
    for name, col, is_ct in model_specs:
        yhat = fc[col].to_numpy(dtype=float)
        if col == "yhat_hist_mean":
            row = {
                "model": name,
                "ct_nonneg": is_ct,
                "rmse": rmse(y_true, yhat),
                "mae": mae(y_true, yhat),
                "oos_r2_vs_mean": 0.0,
                "mse_f_stat": np.nan,
                "cw_stat": np.nan,
                "cw_pvalue_one_sided": np.nan,
                "pct_truncated_to_zero": 0.0,
            }
        else:
            raw_col = col.removesuffix("_ct") if is_ct else col
            pct_trunc = float(100.0 * np.mean(fc[raw_col].to_numpy(dtype=float) < 0.0)) if is_ct else 0.0
            cw = clark_west(y_true, y_bench, yhat)
            row = {
                "model": name,
                "ct_nonneg": is_ct,
                "rmse": rmse(y_true, yhat),
                "mae": mae(y_true, yhat),
                "oos_r2_vs_mean": float(oos_r2(y_true, yhat, y_bench)),
                "mse_f_stat": float(mse_f_stat(y_true, y_bench, yhat)),
                "cw_stat": cw["cw_stat"],
                "cw_pvalue_one_sided": cw["cw_pvalue_one_sided"],
                "pct_truncated_to_zero": pct_trunc,
            }
        metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows).set_index("model")
    return fc, k_df, metrics


def plot_scree_and_variance(var_tab: pd.DataFrame, k_var: int, bn_opt: dict, path: Path) -> None:
    """Two-panel scree plot: eigenvalues (Kaiser = 1 line) and variance shares (80% threshold)."""
    comp = np.arange(1, len(var_tab) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    axes[0].bar(comp, var_tab["eigenvalue"], color="#2c5aa0", alpha=0.85, label="Eigenvalue")
    axes[0].axhline(1.0, color="crimson", ls="--", lw=1.0, label="Kaiser rule (eigenvalue = 1)")
    axes[0].axvline(k_var + 0.5, color="seagreen", ls=":", lw=1.3, label=f"80% variance cutoff (m = {k_var})")
    axes[0].set_xticks(comp)
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Eigenvalue")
    axes[0].set_title("Scree Plot (Correlation Matrix Eigenvalues)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(comp, 100 * var_tab["explained_variance_ratio"], color="#4a89dc", alpha=0.8, label="Individual (%)")
    axes[1].plot(comp, 100 * var_tab["cumulative_variance_ratio"], marker="o", color="#b22222", lw=1.6, label="Cumulative (%)")
    axes[1].axhline(80.0, color="gray", ls="--", lw=0.9, label="80% threshold")
    axes[1].axvline(k_var + 0.5, color="seagreen", ls=":", lw=1.3, label=f"Retained m = {k_var} (Bai-Ng IC2 = {bn_opt['IC2']})")
    axes[1].set_xticks(comp)
    axes[1].set_xlabel("Principal component")
    axes[1].set_ylabel("Explained variance (%)")
    axes[1].set_title("Individual and Cumulative Variance Shares")
    axes[1].set_ylim(0, 105)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("R-F01: PCA Eigenvalue Scree Plot & Cumulative Explained Variance", fontsize=12, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_loadings_heatmap(corr_x_pc: pd.DataFrame, k_var: int, path: Path) -> None:
    """R-F02: Annotated heatmap of Corr(X_i, PC_j) for the retained components."""
    sub = corr_x_pc.iloc[:, :k_var]
    fig, ax = plt.subplots(figsize=(max(6.5, 1.2 * k_var + 2.2), max(5.2, 0.55 * len(sub))))
    vals = sub.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(k_var))
    ax.set_xticklabels(list(sub.columns), fontsize=10)
    ax.set_yticks(np.arange(len(sub)))
    ax.set_yticklabels(list(sub.index), fontsize=10)

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            color = "white" if abs(v) >= 0.55 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Corr(Predictor, PC)", fontsize=10)
    ax.set_title(
        f"R-F02: Factor Interpretability — Predictor Correlations with PC1–PC{k_var}",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pcr_residuals(fitted: pd.Series, resid: pd.Series, path: Path) -> None:
    """R-F03: Two-panel residual diagnostic plot: residuals vs fitted values and residual distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    axes[0].scatter(fitted, resid, s=18, alpha=0.65, color="#2c5aa0", edgecolors="none")
    axes[0].axhline(0.0, color="crimson", ls="--", lw=1.0)
    axes[0].set_xlabel("Fitted log excess return")
    axes[0].set_ylabel("OLS residual")
    axes[0].set_title("(a) PCR Residuals vs. Fitted Values")
    axes[0].grid(alpha=0.25)

    axes[1].hist(resid, bins=24, density=True, color="#4a89dc", alpha=0.7, edgecolor="white")
    xs = np.linspace(float(resid.min()), float(resid.max()), 200)
    mu, sd = float(resid.mean()), float(resid.std(ddof=1))
    normal_pdf = (1.0 / (sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xs - mu) / sd) ** 2)
    axes[1].plot(xs, normal_pdf, color="crimson", lw=1.5, label="Normal reference")
    axes[1].set_xlabel("PCR residual")
    axes[1].set_ylabel("Density")
    axes[1].set_title("(b) PCR Residual Distribution")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.suptitle("R-F03: PCR In-Sample Residual Diagnostics", fontsize=12, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_oos_cssed(fc: pd.DataFrame, path: Path) -> None:
    """R-F04: Cumulative squared-error difference (CSSED) vs prevailing historical mean."""
    dates = pd.PeriodIndex(fc.index, freq="Q").to_timestamp(how="end")
    y = fc["y"]
    bench = fc["yhat_hist_mean"]

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.plot(dates, cssed(y, fc["yhat_pcr"], bench), lw=1.7, color="#1f77b4", label="Full PCA-PCR (unrestricted)")
    ax.plot(dates, cssed(y, fc["yhat_pcr_ct"], bench), lw=1.8, ls="--", color="#2ca02c", label="Full PCA-PCR (CT max(0, r̂))")
    ax.plot(dates, cssed(y, fc["yhat_multivariate_ols"], bench), lw=1.4, color="#d62728", alpha=0.85, label="Multivariate OLS (unrestricted)")
    ax.plot(dates, cssed(y, fc["yhat_multivariate_ols_ct"], bench), lw=1.3, ls=":", color="#ff7f0e", label="Multivariate OLS (CT max(0, r̂))")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_title(
        "R-F04: Recursive Expanding-Window CSSED vs. Prevailing Historical Mean (Positive = Beats Mean)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_ylabel("Cumulative squared-error difference")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_economic_weights(weights: pd.DataFrame, path: Path) -> None:
    """R-F05: Out-of-sample mean-variance equity allocation weights over time."""
    dates = pd.PeriodIndex(weights.index, freq="Q").to_timestamp(how="end")
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    specs = [
        ("historical_mean", "Historical mean", "#444444", "--", 1.5),
        ("pcr_full_pca", "PCA-PCR (unrestricted / CT)", "#1b9e77", "-", 2.0),
        ("multivariate_ols", "Multivariate OLS", "#d95f02", "-", 1.3),
        ("all_equity", "All-equity (w = 1)", "#888888", ":", 1.1),
    ]
    for col, lbl, color, ls, lw in specs:
        if col in weights.columns:
            ax.plot(dates, weights[col], label=lbl, color=color, ls=ls, lw=lw, alpha=0.92)
    ax.set_ylim(-0.05, 1.62)
    ax.set_ylabel("Portfolio weight in equities (w)")
    ax.set_title(
        "R-F05: Out-of-Sample Mean-Variance Equity Weights (γ = 3, clipped to [0, 1.5])",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.25)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_step5_pca_pcr(
    raw: pd.DataFrame,
    start: str = "1947Q1",
    publication_lag: int = 1,
    oos_start: str = "2005Q1",
    k_method: str = "variance",
    variance_threshold: float = 0.80,
    bai_ng_criterion: str = "IC2",
    bg_lags: int = 4,
    hac_lags: int | None = None,
    gamma: float = 3.0,
    weight_min: float = 0.0,
    weight_max: float = 1.5,
    variance_window: int = 20,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_SEED,
    out_dir: Path = DEFAULT_OUT_DIR,
    extended: bool = True,
    exclude_predictors: Sequence[str] | None = tuple(DEFAULT_EXCLUDED_PREDICTORS),
) -> dict:
    """Run the full Multivariate OLS + PCA/PCR + OOS + Portfolio pipeline and save all outputs."""
    base_cols = list(EXTENDED_PREDICTORS if extended else PREDICTORS)
    excluded = [c for c in dict.fromkeys(exclude_predictors or []) if c.lower() != "none"]
    unknown = [c for c in excluded if c not in base_cols]
    if unknown:
        raise ValueError(f"Unknown predictor(s) in exclude_predictors: {unknown}. Valid options: {base_cols}")
    pred_cols = [c for c in base_cols if c not in excluded]
    if len(pred_cols) < 2:
        raise ValueError(f"At least 2 predictors must remain after exclusions; got {pred_cols}")

    ds = build_dataset(raw, start=start, publication_lag=publication_lag, extended=extended)
    x = ds[pred_cols]
    y = ds["y"]

    pca_info = fit_full_sample_pca(x, variance_threshold=variance_threshold)
    insample = fit_insample_pcr_and_diagnostics(
        y, x, pca_info, bg_lags=bg_lags, hac_lags=hac_lags, n_boot=bootstrap_reps, seed=seed
    )
    fc, k_df, oos_metrics = run_recursive_oos_pcr(
        ds,
        pred_cols,
        oos_start=oos_start,
        k_method=k_method,
        variance_threshold=variance_threshold,
        bai_ng_criterion=bai_ng_criterion,
    )

    # Portfolio / economic value evaluation against historical mean AND all-equity (w=1)
    ler_realised = log_excess_return(raw)
    var_fc = variance_forecast(ler_realised, fc.index, window=variance_window)
    econ_metrics, econ_weights = economic_value(
        fc,
        var_fc,
        {
            "historical_mean": "yhat_hist_mean",
            "pcr_full_pca": "yhat_pcr",
            "pcr_full_pca_ct": "yhat_pcr_ct",
            "multivariate_ols": "yhat_multivariate_ols",
            "multivariate_ols_ct": "yhat_multivariate_ols_ct",
        },
        gamma=gamma,
        wmin=weight_min,
        wmax=weight_max,
        include_all_equity=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pca_info["variance_table"].to_csv(out_dir / "R-T01_pca_eigenvalues_variance.csv")
    pca_info["bai_ng_table"].to_csv(out_dir / "R-T02_pca_bai_ng_criteria.csv")
    pca_info["loadings"].to_csv(out_dir / "R-T03_pca_loadings.csv")
    pca_info["corr_x_pc"].to_csv(out_dir / "R-T04_pca_predictor_correlations.csv")
    pca_info["auxiliary_r2"].to_csv(out_dir / "R-T05_pca_auxiliary_r2.csv")

    insample["vif_raw"].to_csv(out_dir / "R-T06_vif_raw_predictors.csv")
    insample["vif_pc"].to_csv(out_dir / "R-T07_vif_pca_components.csv")
    insample["fit_summary"].to_csv(out_dir / "R-T08_pcr_insample_fit_summary.csv")
    insample["pcr_coefs"].to_csv(out_dir / "R-T09_pcr_insample_coefficients.csv")
    insample["ols_coefs"].to_csv(out_dir / "R-T10_multivariate_ols_coefficients.csv")
    insample["diagnostics"].to_csv(out_dir / "R-T11_pcr_diagnostics.csv")
    insample["implied_effects"].to_csv(out_dir / "R-T12_pcr_implied_predictor_effects.csv")

    oos_metrics.to_csv(out_dir / "R-T13_pcr_oos_metrics.csv")
    fc.to_csv(out_dir / "R-T14_pcr_oos_forecasts.csv")
    k_df.to_csv(out_dir / "R-T15_pcr_k_by_window.csv")
    econ_metrics.to_csv(out_dir / "R-T16_pcr_economic_value.csv")
    econ_weights.to_csv(out_dir / "R-T17_pcr_economic_weights.csv")

    metadata = {
        "sample_start": str(ds.index.min()),
        "sample_end": str(ds.index.max()),
        "n_obs": int(len(ds)),
        "predictors": list(pred_cols),
        "excluded_predictors": list(excluded),
        "publication_lag": int(publication_lag),
        "oos_start": str(fc.index.min()),
        "oos_end": str(fc.index.max()),
        "n_oos": int(len(fc)),
        "variance_threshold": float(variance_threshold),
        "full_sample_k_variance": int(pca_info["k_var"]),
        "full_sample_cum_var_k": float(pca_info["variance_table"]["cumulative_variance_ratio"].iloc[pca_info["k_var"] - 1]),
        "full_sample_bai_ng_optimal": pca_info["bai_ng_optimal"],
        "oos_k_method": k_method,
        "oos_k_median": float(k_df["k_full_pca"].median()),
        "oos_k_range": [int(k_df["k_full_pca"].min()), int(k_df["k_full_pca"].max())],
        "bootstrap_reps": int(bootstrap_reps),
    }
    (out_dir / "R-J01_pca_pcr_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    plot_scree_and_variance(
        pca_info["variance_table"], pca_info["k_var"], pca_info["bai_ng_optimal"], out_dir / "R-F01_scree_plot.png"
    )
    plot_loadings_heatmap(pca_info["corr_x_pc"], pca_info["k_var"], out_dir / "R-F02_pca_loadings_heatmap.png")
    plot_pcr_residuals(insample["pcr_fitted"], insample["pcr_resid"], out_dir / "R-F03_pcr_residual_diagnostics.png")
    plot_oos_cssed(fc, out_dir / "R-F04_pcr_oos_cssed.png")
    plot_economic_weights(econ_weights, out_dir / "R-F05_pcr_economic_weights.png")

    return {
        "dataset": ds,
        "pca": pca_info,
        "insample": insample,
        "oos_forecasts": fc,
        "oos_k": k_df,
        "oos_metrics": oos_metrics,
        "economic_value": econ_metrics,
        "economic_weights": econ_weights,
        "metadata": metadata,
    }


def main() -> dict:
    ap = argparse.ArgumentParser(description="p09: Multivariate OLS + Full-Set PCA/PCR + OOS + Portfolio pipeline.")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    ap.add_argument("--data", default=None, help="Override path to PredictorData2025.xlsx")
    ap.add_argument("--start", default=None, help="Start quarter (defaults to config.yaml)")
    ap.add_argument("--oos-start", default=None, help="First OOS target quarter (defaults to config.yaml)")
    ap.add_argument("--k-method", default=None, choices=["variance", "bai_ng"], help="OOS component retention rule")
    ap.add_argument("--variance-threshold", type=float, default=None, help="Cumulative variance share threshold")
    ap.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS, help="Residual bootstrap draws")
    ap.add_argument(
        "--exclude-predictors",
        nargs="*",
        default=None,
        help="Predictors to exclude from modeling (defaults to data.exclude_predictors in config.yaml; pass 'none' for all 16)",
    )
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory (default: files/pca_pcr)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data_path = Path(args.data or cfg["data"]["path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    excl = (
        args.exclude_predictors
        if args.exclude_predictors is not None
        else cfg["data"].get("exclude_predictors", DEFAULT_EXCLUDED_PREDICTORS)
    )

    e = cfg["economic"]
    raw = load_quarterly(data_path, cfg["data"]["sheet"])
    res = run_step5_pca_pcr(
        raw=raw,
        start=args.start or cfg["data"]["start"],
        publication_lag=cfg["data"]["publication_lag"],
        oos_start=args.oos_start or cfg["sample"]["oos_start"],
        k_method=args.k_method or cfg["pca"]["k_method"],
        variance_threshold=(
            args.variance_threshold if args.variance_threshold is not None else cfg["pca"]["variance_threshold"]
        ),
        bai_ng_criterion=cfg["pca"]["bai_ng_criterion"],
        bg_lags=cfg["models"]["bg_lags"],
        hac_lags=cfg["models"]["hac_lags"],
        gamma=e["gamma"],
        weight_min=e["weight_min"],
        weight_max=e["weight_max"],
        variance_window=e["variance_window"],
        bootstrap_reps=args.bootstrap_reps,
        out_dir=out_dir,
        exclude_predictors=excl,
    )

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    m = res["metadata"]
    print(f"p09 PCA/PCR outputs saved to {out_dir}")
    print(f"Sample: {m['sample_start']}–{m['sample_end']} (n={m['n_obs']}) | OOS: {m['oos_start']}–{m['oos_end']} (P={m['n_oos']})")
    print(f"Predictors ({len(m['predictors'])}): {m['predictors']} | Excluded: {m['excluded_predictors']}")
    print(f"Full-sample m (80% var): {m['full_sample_k_variance']} ({100 * m['full_sample_cum_var_k']:.1f}% var) | Bai-Ng: {m['full_sample_bai_ng_optimal']}\n")
    print("=== Recursive Expanding-Window Out-of-Sample Metrics ===")
    print(res["oos_metrics"].to_string())
    print("\n=== Economic Value (vs. Historical Mean and All-Equity w = 1) ===")
    print(res["economic_value"].to_string())
    return res


if __name__ == "__main__":
    main()
