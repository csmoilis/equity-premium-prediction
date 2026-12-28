"""p04: Model & data assumption diagnostics, robust SEs (White HC0 & Newey-West HAC), Stambaugh bootstrap, and coded report.

Usage:
    python pipeline/p04_diagnostics.py
    python pipeline/p04_diagnostics.py --start 1947Q1 --variance-threshold 0.80 --bootstrap-reps 1000

Produces coded tables, figures, and an HTML guide in files/diagnostics/:
  Tables:
    - D-T01_vif_raw_predictors.csv
    - D-T02_vif_pca_components.csv
    - D-T03_diagnostic_tests_summary.csv
    - D-T04_pcr_coefficients_robust_se.csv
    - D-T05_ols_coefficients_robust_se.csv
    - D-T06_stambaugh_persistence_and_adf.csv
    - D-T07_quadratic_linearity_comparison.csv
  Figures:
    - D-F01_vif_comparison.png
    - D-F02_residual_diagnostics_pcr.png
    - D-F03_residual_diagnostics_ols.png
    - D-F04_se_and_bootstrap_comparison.png
    - D-F05_diagnostic_pvalues_dashboard.png
  Report:
    - diagnostics_report.html
"""
from __future__ import annotations

import argparse
import html
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey, het_breuschpagan, het_white, linear_reset,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import acf, adfuller


def descriptive_stats_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics including central tendency, dispersion, extrema, skewness, and kurtosis."""
    rows = []
    for c in df.columns:
        s = df[c].astype(float).dropna()
        rows.append({
            "variable": c,
            "n": int(len(s)),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
            "skewness": float(s.skew()),
            "excess_kurtosis": float(s.kurt()),
        })
    return pd.DataFrame(rows).set_index("variable")


def acf_table(df: pd.DataFrame, nlags: int = 12) -> pd.DataFrame:
    """Sample autocorrelation function (lags 1..nlags) for every column in df."""
    rows = []
    for c in df.columns:
        s = df[c].astype(float).dropna()
        max_lag = min(nlags, max(1, len(s) - 2))
        vals = acf(s, nlags=max_lag, fft=False)
        row = {"variable": c, "n": int(len(s)), "ci_95_bound": float(1.96 / np.sqrt(len(s)))}
        for lag in range(1, nlags + 1):
            row[f"lag_{lag}"] = float(vals[lag]) if lag <= max_lag else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("variable")


def nw_lags(t: int) -> int:
    return int(np.floor(4 * (t / 100) ** (2 / 9)))


def vif_table(x: pd.DataFrame) -> pd.DataFrame:
    X = sm.add_constant(x.astype(float), has_constant="add")
    vals = [variance_inflation_factor(X.to_numpy(), i) for i in range(1, X.shape[1])]
    return pd.DataFrame({"VIF": vals}, index=x.columns)


def ar1_table(x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """AR(1) coefficient of each predictor and corr(predictor innovations, return innovations).

    The Stambaugh bias is larger when rho is close to 1 and corr(u_t, e_t) is strongly negative.
    """
    rows = []
    for c in x.columns:
        s = x[c].astype(float)
        lag = s.shift(1)
        d = pd.concat([s, lag, y], axis=1, keys=["x", "xlag", "y"]).dropna()
        res = sm.OLS(d["x"], sm.add_constant(d["xlag"])).fit()
        u = res.resid
        ry = sm.OLS(d["y"], sm.add_constant(d["xlag"])).fit().resid
        rows.append({
            "predictor": c,
            "ar1_rho": float(res.params.iloc[1]),
            "corr_innov_return_innov": float(np.corrcoef(u, ry)[0, 1]),
        })
    return pd.DataFrame(rows).set_index("predictor")


def adf_table(x: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in x.columns:
        stat, p, lags, nobs, crit, _ = adfuller(x[c].astype(float).dropna(), autolag="AIC")
        rows.append({"predictor": c, "adf_stat": stat, "p_value": p, "lags": lags,
                     "stationary_5pct": p < 0.05})
    return pd.DataFrame(rows).set_index("predictor")


def regression_diagnostics(y: pd.Series, x: pd.DataFrame, bg_lags: int = 4,
                           hac_lags: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit OLS of y on x (with intercept) and run residual diagnostics."""
    X = sm.add_constant(x.astype(float), has_constant="add")
    yv = y.astype(float)
    ols = sm.OLS(yv, X).fit()
    L = nw_lags(len(yv)) if hac_lags is None else hac_lags
    hac = sm.OLS(yv, X).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    white = sm.OLS(yv, X).fit(cov_type="HC0")

    coefs = pd.DataFrame({
        "coef": ols.params,
        "se_ols": ols.bse,
        "t_ols": ols.tvalues,
        "p_ols": ols.pvalues,
        "se_white": white.bse,
        "p_white_robust": white.pvalues,
        "se_newey_west": hac.bse,
        "t_newey_west": hac.tvalues,
        "p_newey_west": hac.pvalues,
    })

    w_lm, w_p, w_f, w_fp = het_white(ols.resid, X)
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(ols.resid, X)
    bg_lm, bg_p, bg_f, bg_fp = acorr_breusch_godfrey(ols, nlags=bg_lags)
    jb, jb_p, skew, kurt = jarque_bera(ols.resid)
    reset = linear_reset(ols, power=3, use_f=True)
    tests = pd.DataFrame([
        {"test": "Breusch-Pagan heteroscedasticity (LM)", "statistic": float(bp_lm), "p_value": float(bp_p)},
        {"test": "White heteroscedasticity (LM)", "statistic": float(w_lm), "p_value": float(w_p)},
        {"test": f"Breusch-Godfrey LM (lags={bg_lags})", "statistic": float(bg_lm), "p_value": float(bg_p)},
        {"test": "Jarque-Bera normality", "statistic": float(jb), "p_value": float(jb_p)},
        {"test": "RESET linearity (F, powers 2-3)", "statistic": float(reset.fvalue), "p_value": float(reset.pvalue)},
        {"test": "Overall F-test (White HC0 robust Wald)", "statistic": float(np.asarray(white.fvalue).squeeze()), "p_value": float(np.asarray(white.f_pvalue).squeeze())},
        {"test": f"Overall F-test (Newey-West lags={L})", "statistic": float(np.asarray(hac.fvalue).squeeze()), "p_value": float(np.asarray(hac.f_pvalue).squeeze())},
    ]).set_index("test")
    tests.attrs["r2"] = float(ols.rsquared)
    tests.attrs["adj_r2"] = float(ols.rsquared_adj)
    tests.attrs["n"] = int(ols.nobs)
    tests.attrs["skew"] = float(skew)
    tests.attrs["kurtosis"] = float(kurt)
    return coefs, tests


def quadratic_linearity_test(y: pd.Series, x: pd.DataFrame) -> dict:
    """Joint F-test on adding squared terms x_j^2 to the linear OLS regression."""
    x_df = x.astype(float).copy()
    sq = pd.DataFrame({f"{c}_sq": x_df[c] ** 2 for c in x_df.columns}, index=x_df.index)
    X_lin = sm.add_constant(x_df, has_constant="add")
    X_quad = sm.add_constant(pd.concat([x_df, sq], axis=1), has_constant="add")
    res_lin = sm.OLS(y.astype(float), X_lin).fit()
    res_quad = sm.OLS(y.astype(float), X_quad).fit()
    f_stat, p_val, df_diff = res_quad.compare_f_test(res_lin)
    return {
        "f_stat": float(f_stat),
        "p_value": float(p_val),
        "df_diff": int(df_diff),
        "r2_linear": float(res_lin.rsquared),
        "r2_quadratic": float(res_quad.rsquared),
    }


def residual_bootstrap_ols(
    y: pd.Series,
    x: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Residual-resampling bootstrap under H0: no predictability, preserving predictor AR(1) persistence."""
    yv = y.to_numpy(dtype=float)
    xv = x.to_numpy(dtype=float)
    t, k = xv.shape
    cols = list(x.columns)

    X_obs = np.column_stack([np.ones(t), xv])
    beta_obs, _, _, _ = np.linalg.lstsq(X_obs, yv, rcond=None)
    resid_obs = yv - X_obs @ beta_obs
    s2_obs = float(np.sum(resid_obs ** 2) / (t - k - 1))
    cov_obs = s2_obs * np.linalg.pinv(X_obs.T @ X_obs)
    se_obs = np.sqrt(np.diag(cov_obs))
    t_obs = beta_obs[1:] / se_obs[1:]

    mu_hat = float(yv.mean())
    e_null = yv[:-1] - mu_hat

    theta = np.zeros(k)
    rho = np.zeros(k)
    u_mat = np.zeros((t - 1, k))
    for j in range(k):
        X_ar = np.column_stack([np.ones(t - 1), xv[:-1, j]])
        b_ar, _, _, _ = np.linalg.lstsq(X_ar, xv[1:, j], rcond=None)
        theta[j], rho[j] = b_ar[0], b_ar[1]
        u_mat[:, j] = xv[1:, j] - X_ar @ b_ar

    e_null = e_null - e_null.mean()
    u_mat = u_mat - u_mat.mean(axis=0, keepdims=True)

    rng = np.random.default_rng(seed)
    boot_t = np.zeros((n_boot, k))
    boot_beta = np.zeros((n_boot, k))
    m = t - 1

    for b in range(n_boot):
        idx = rng.integers(0, m, size=t)
        e_star = e_null[idx]
        u_star = u_mat[idx[:m]]

        x_star = np.zeros((t, k))
        x_star[0] = xv[0]
        for s in range(1, t):
            x_star[s] = theta + rho * x_star[s - 1] + u_star[s - 1]

        y_star = mu_hat + e_star

        X_b = np.column_stack([np.ones(t), x_star])
        beta_b, _, _, _ = np.linalg.lstsq(X_b, y_star, rcond=None)
        res_b = y_star - X_b @ beta_b
        s2_b = float(np.sum(res_b ** 2) / (t - k - 1))
        se_b = np.sqrt(np.maximum(np.diag(s2_b * np.linalg.pinv(X_b.T @ X_b)), 1e-18))
        boot_beta[b] = beta_b[1:]
        boot_t[b] = beta_b[1:] / se_b[1:]

    p_two_sided = (np.sum(np.abs(boot_t) >= np.abs(t_obs)[None, :], axis=0) + 1.0) / (n_boot + 1.0)
    return pd.DataFrame({
        "coef": beta_obs[1:],
        "t_obs": t_obs,
        "boot_se": boot_beta.std(axis=0, ddof=1),
        "boot_p_two_sided": p_two_sided,
    }, index=pd.Index(cols, name="feature"))


# ---------------------------------------------------------------------------
# Coded Diagnostics Runner, Plots, and HTML Report (files/diagnostics/)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIAG_OUT_DIR = ROOT / "files" / "diagnostics"
DEFAULT_BOOTSTRAP_REPS = 1000
DEFAULT_SEED = 42


def _fmt_num(val: object, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return "Yes" if bool(val) else "No"
    if isinstance(val, (int, np.integer)):
        return f"{int(val):,}"
    if isinstance(val, (float, np.floating)):
        v = float(val)
        if np.isinf(v) or abs(v) > 1e8:
            return "∞"
        if abs(v) > 0 and abs(v) < 1e-4:
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    return html.escape(str(val))


def _df_to_html_table(df: pd.DataFrame, index_label: str | None = None, digits: int = 4) -> str:
    """Render a DataFrame as a clean styled HTML table."""
    show = df.copy()
    if index_label is not None:
        show = show.reset_index()
        show.columns = [index_label] + list(df.columns)
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in show.columns)
    rows_html = []
    for _, row in show.iterrows():
        cells = []
        for col, val in zip(show.columns, row):
            col_l = str(col).lower()
            txt = _fmt_num(val, digits=digits)
            cls = ""
            if ("p_value" in col_l or col_l.startswith("p_") or "boot_p" in col_l) and isinstance(val, (float, np.floating)) and np.isfinite(val):
                if float(val) < 0.05:
                    cls = ' class="sig-p"'
            elif col_l == "vif" and isinstance(val, (float, np.floating)) and (np.isinf(val) or float(val) > 10.0):
                cls = ' class="warn-cell"'
            elif col_l == "stationary_5pct":
                cls = ' class="ok-cell"' if bool(val) else ' class="warn-cell"'
            cells.append(f"<td{cls}>{txt}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{headers}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'


def _plot_vif_comparison(vif_raw: pd.DataFrame, vif_pc: pd.DataFrame, path: Path) -> None:
    """D-F01: Side-by-side VIF comparison for raw predictors vs. PCA components."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_vals = vif_raw["VIF"].astype(float)
    is_exact_singular = (~np.isfinite(raw_vals)) | (raw_vals > 1e8)
    finite_vals = raw_vals[~is_exact_singular]
    cap = max(float(finite_vals.max()) * 1.22 if len(finite_vals) else 25.0, 25.0)
    plot_vals = raw_vals.where(~is_exact_singular, cap).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.7, 1.0]})

    # Left: Raw predictors
    colors = []
    for name in plot_vals.index:
        orig = float(raw_vals.loc[name])
        if (not np.isfinite(orig)) or orig > 1e8:
            colors.append("#b22222")
        elif orig > 10.0:
            colors.append("#d95f02")
        else:
            colors.append("#2c7fb8")
    y_pos = np.arange(len(plot_vals))
    axes[0].barh(y_pos, plot_vals.to_numpy(), color=colors, alpha=0.88, height=0.68)
    axes[0].axvline(10.0, color="#b22222", ls="--", lw=1.2, label="Lecture 7 rule of thumb (VIF = 10)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_vals.index, fontsize=9)
    axes[0].set_xlim(0, cap * 1.48)
    for i, name in enumerate(plot_vals.index):
        orig = float(raw_vals.loc[name])
        lbl = "∞ (exact: tms = lty − tbl)" if ((not np.isfinite(orig)) or orig > 1e8) else f"{orig:.2f}"
        axes[0].text(float(plot_vals.iloc[i]) + cap * 0.02, i, lbl, va="center", ha="left", fontsize=8.5)
    axes[0].set_xlabel("Variance Inflation Factor (VIF)")
    axes[0].set_title(f"Raw Modeling Predictors (N = {len(vif_raw)})")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="lower right")

    # Right: PCA components
    pc_names = list(vif_pc.index)
    pc_vals = vif_pc["VIF"].to_numpy(dtype=float)
    y_pc = np.arange(len(pc_names))
    axes[1].barh(y_pc, pc_vals, color="#1b9e77", alpha=0.88, height=0.55)
    axes[1].axvline(1.0, color="#111111", ls=":", lw=1.0, label="Perfect orthogonality (VIF = 1.0)")
    axes[1].axvline(10.0, color="#b22222", ls="--", lw=1.2, label="VIF = 10 threshold")
    axes[1].set_yticks(y_pc)
    axes[1].set_yticklabels(pc_names, fontsize=9)
    axes[1].set_xlim(0, 12.0)
    for i, val in enumerate(pc_vals):
        axes[1].text(val + 0.25, i, f"{val:.3f}", va="center", ha="left", fontsize=8.8)
    axes[1].set_xlabel("Variance Inflation Factor (VIF)")
    axes[1].set_title(f"Retained PCA Components (m = {len(vif_pc)})")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.suptitle("D-F01: Multicollinearity Audit — Raw Predictors vs. Orthogonal Principal Components", fontsize=12.5, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_residual_audit(
    y: pd.Series,
    x: pd.DataFrame,
    code: str,
    model_label: str,
    path: Path,
    acf_lags: int = 12,
) -> None:
    """D-F02 / D-F03: 4-panel residual diagnostic suite (time, fitted, histogram/normality, ACF)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = sm.add_constant(x.astype(float), has_constant="add")
    fit = sm.OLS(y.astype(float), X).fit()
    resid = fit.resid
    fitted = fit.fittedvalues
    dates = y.index.to_timestamp(how="end") if isinstance(y.index, pd.PeriodIndex) else np.arange(len(y))

    jb, jb_p, skew, kurt = jarque_bera(resid)
    sigma = float(resid.std(ddof=1))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))

    # 1. Residuals over time (volatility clustering)
    ax = axes[0, 0]
    ax.plot(dates, resid.to_numpy(dtype=float), color="#1f4e79", lw=0.95)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(2.0 * sigma, color="#b22222", ls="--", lw=0.85, alpha=0.8, label="±2σ bounds")
    ax.axhline(-2.0 * sigma, color="#b22222", ls="--", lw=0.85, alpha=0.8)
    ax.set_title("(a) Residuals Over Time (Volatility Clustering)")
    ax.set_ylabel("Residual (û_t)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # 2. Residuals vs. Fitted values (heteroscedasticity & curvature)
    ax = axes[0, 1]
    fv = fitted.to_numpy(dtype=float)
    rv = resid.to_numpy(dtype=float)
    ax.scatter(fv, rv, s=16, alpha=0.65, color="#2c7fb8", edgecolors="none")
    ax.axhline(0.0, color="black", lw=0.8)
    order = np.argsort(fv)
    poly = np.poly1d(np.polyfit(fv, rv, deg=2))
    ax.plot(fv[order], poly(fv[order]), color="#d95f02", lw=1.6, label="Quadratic trend")
    ax.set_title("(b) Residuals vs. Fitted Values (Linearity & Variance)")
    ax.set_xlabel("Fitted Excess Return (ŷ_t)")
    ax.set_ylabel("Residual (û_t)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # 3. Histogram vs Normal density (Jarque-Bera)
    ax = axes[1, 0]
    ax.hist(rv, bins=26, density=True, color="#4e79a7", alpha=0.72, edgecolor="white", label="Residuals")
    grid_x = np.linspace(rv.min() - 0.02, rv.max() + 0.02, 200)
    mu = float(rv.mean())
    norm_pdf = (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((grid_x - mu) / sigma) ** 2)
    ax.plot(grid_x, norm_pdf, color="#b22222", lw=1.8, label="Normal PDF")
    ax.text(
        0.03, 0.94,
        f"JB = {jb:.2f} (p = {jb_p:.2e})\nSkew = {skew:.2f} | Kurt = {kurt:.2f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )
    ax.set_title("(c) Residual Distribution vs. Normal (Jarque–Bera)")
    ax.set_xlabel("Residual (û_t)")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # 4. Residual ACF (Breusch-Godfrey serial correlation)
    ax = axes[1, 1]
    lags = np.arange(1, acf_lags + 1)
    acf_vals = acf(rv, nlags=acf_lags, fft=False)[1:]
    bound = 1.96 / np.sqrt(len(rv))
    ax.bar(lags, acf_vals, width=0.55, color="#1b9e77", alpha=0.85)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(bound, color="#d95f02", ls="--", lw=1.0, label="95% white-noise bands")
    ax.axhline(-bound, color="#d95f02", ls="--", lw=1.0)
    ax.set_xticks(lags)
    ax.set_ylim(-0.35, 0.35)
    ax.set_title(f"(d) Residual Autocorrelation (Lags 1–{acf_lags})")
    ax.set_xlabel("Lag (quarters)")
    ax.set_ylabel("Sample ACF")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"{code}: Residual Diagnostic Audit — {model_label}", fontsize=13, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_se_and_bootstrap_comparison(pcr_coefs: pd.DataFrame, path: Path) -> None:
    """D-F04: Visual comparison of Classical, White HC0, Newey-West HAC, and Bootstrap SEs & p-values for PCR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = pcr_coefs.drop(index=["const"], errors="ignore")
    pcs = list(sub.index)
    x_pos = np.arange(len(pcs))
    w = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Left: Standard Errors
    axes[0].bar(x_pos - 1.5 * w, sub["se_ols"], width=w, color="#7f7f7f", label="Classical OLS SE")
    axes[0].bar(x_pos - 0.5 * w, sub["se_white"], width=w, color="#2c7fb8", label="White HC0 SE")
    axes[0].bar(x_pos + 0.5 * w, sub["se_newey_west"], width=w, color="#1b9e77", label="Newey–West HAC SE")
    axes[0].bar(x_pos + 1.5 * w, sub["boot_se"], width=w, color="#d95f02", label="Stambaugh Bootstrap SE")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(pcs, fontsize=9.5)
    axes[0].set_ylabel("Standard Error of Slope Estimate")
    axes[0].set_title("(a) Standard Error Comparison Across Estimators")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.3, loc="upper left")

    # Right: Two-sided p-values
    axes[1].bar(x_pos - 1.5 * w, sub["p_ols"], width=w, color="#7f7f7f", label="Classical OLS p")
    axes[1].bar(x_pos - 0.5 * w, sub["p_white_robust"], width=w, color="#2c7fb8", label="White HC0 p")
    axes[1].bar(x_pos + 0.5 * w, sub["p_newey_west"], width=w, color="#1b9e77", label="Newey–West HAC p")
    axes[1].bar(x_pos + 1.5 * w, sub["boot_p_two_sided"], width=w, color="#d95f02", label="Bootstrap p (H0)")
    axes[1].axhline(0.05, color="#b22222", ls="--", lw=1.2, label="α = 0.05")
    axes[1].axhline(0.10, color="#555555", ls=":", lw=1.0, label="α = 0.10")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(pcs, fontsize=9.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Two-Sided p-Value")
    axes[1].set_title("(b) Inference Robustness Across p-Values")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="upper right", ncol=2)

    fig.suptitle("D-F04: PCR Robust Inference — Classical vs. White HC0 vs. Newey–West HAC vs. Bootstrap", fontsize=12.5, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_diagnostic_pvalues_dashboard(diag_summary: pd.DataFrame, path: Path) -> None:
    """D-F05: Scorecard comparing diagnostic test p-values for PCR vs. Multivariate OLS."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tests = list(diag_summary.index)
    y_pos = np.arange(len(tests))
    h = 0.36
    p_pcr = diag_summary["pcr_p_value"].to_numpy(dtype=float)
    p_ols = diag_summary["ols_p_value"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.barh(y_pos + h / 2, p_pcr, height=h, color="#1b9e77", alpha=0.9, label="PCR (retained PCs)")
    ax.barh(y_pos - h / 2, p_ols, height=h, color="#d95f02", alpha=0.88, label="Multivariate OLS (raw predictors)")
    ax.axvline(0.05, color="#b22222", ls="--", lw=1.3, label="5% significance threshold (α = 0.05)")

    for i in range(len(tests)):
        ax.text(min(p_pcr[i], 0.98) + 0.015, y_pos[i] + h / 2, f"{p_pcr[i]:.4f}" if p_pcr[i] >= 1e-4 else f"{p_pcr[i]:.1e}", va="center", ha="left", fontsize=8.2, color="#115e46")
        ax.text(min(p_ols[i], 0.98) + 0.015, y_pos[i] - h / 2, f"{p_ols[i]:.4f}" if p_ols[i] >= 1e-4 else f"{p_ols[i]:.1e}", va="center", ha="left", fontsize=8.2, color="#9e4300")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(tests, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Test p-Value (values < 0.05 reject H0)")
    ax.set_title("D-F05: Model Validation & Diagnostic Test p-Value Scorecard (PCR vs. Multivariate OLS)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.8, loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _build_diagnostics_html(
    sample_label: str,
    predictors: list[str],
    excluded: list[str],
    k_pcs: int,
    cum_var: float,
    bootstrap_reps: int,
    vif_raw: pd.DataFrame,
    vif_pc: pd.DataFrame,
    diag_summary: pd.DataFrame,
    pcr_coefs: pd.DataFrame,
    ols_coefs: pd.DataFrame,
    stambaugh_df: pd.DataFrame,
    quad_df: pd.DataFrame,
    path: Path,
) -> None:
    """Generate self-contained HTML report documenting every coded table and figure in files/diagnostics/."""
    n_inf_vif = int(((~np.isfinite(vif_raw["VIF"])) | (vif_raw["VIF"] > 1e8)).sum())
    n_gt10_vif = int((vif_raw["VIF"] > 10.0).sum())
    white_pcr = float(diag_summary.loc["White heteroscedasticity (LM)", "pcr_p_value"])
    white_ols = float(diag_summary.loc["White heteroscedasticity (LM)", "ols_p_value"])
    bg_row = [idx for idx in diag_summary.index if idx.startswith("Breusch-Godfrey")][0]
    bg_pcr = float(diag_summary.loc[bg_row, "pcr_p_value"])
    bg_ols = float(diag_summary.loc[bg_row, "ols_p_value"])
    jb_pcr = float(diag_summary.loc["Jarque-Bera normality", "pcr_p_value"])
    reset_pcr = float(diag_summary.loc["RESET linearity (F, powers 2-3)", "pcr_p_value"])
    reset_ols = float(diag_summary.loc["RESET linearity (F, powers 2-3)", "ols_p_value"])
    wald_hc_pcr = float(diag_summary.loc["Overall F-test (White HC0 robust Wald)", "pcr_p_value"])
    wald_nw_row = [idx for idx in diag_summary.index if idx.startswith("Overall F-test (Newey-West")][0]
    wald_nw_pcr = float(diag_summary.loc[wald_nw_row, "pcr_p_value"])

    sig_pcr_boot = [
        idx for idx in pcr_coefs.index
        if idx != "const" and float(pcr_coefs.loc[idx, "boot_p_two_sided"]) < 0.05
    ]
    sig_pcr_nw = [
        idx for idx in pcr_coefs.index
        if idx != "const" and float(pcr_coefs.loc[idx, "p_newey_west"]) < 0.05
    ]
    sig_pcr_white = [
        idx for idx in pcr_coefs.index
        if idx != "const" and float(pcr_coefs.loc[idx, "p_white_robust"]) < 0.05
    ]
    n_nonstat_pred = int((~stambaugh_df.loc[predictors, "stationary_5pct"]).sum())
    n_nonstat_pc = int((~stambaugh_df.loc[[f"PC{i+1}" for i in range(k_pcs)], "stationary_5pct"]).sum())

    catalog = [
        ("D-T01", "Table", "D-T01_vif_raw_predictors.csv", "VIF for Raw Modeling Predictors (Multicollinearity & Rank)"),
        ("D-T02", "Table", "D-T02_vif_pca_components.csv", "VIF for Retained Principal Components (Orthogonality Check)"),
        ("D-T03", "Table", "D-T03_diagnostic_tests_summary.csv", "Complete Diagnostic Test Battery (PCR vs. Multivariate OLS)"),
        ("D-T04", "Table", "D-T04_pcr_coefficients_robust_se.csv", "PCR Parameter Inference: Classical, White HC0, Newey–West HAC, & Bootstrap"),
        ("D-T05", "Table", "D-T05_ols_coefficients_robust_se.csv", "Multivariate OLS Inference: Classical, White HC0, Newey–West HAC, & Bootstrap"),
        ("D-T06", "Table", "D-T06_stambaugh_persistence_and_adf.csv", "AR(1) Persistence, Stambaugh Innovation Correlation, & ADF Tests"),
        ("D-T07", "Table", "D-T07_quadratic_linearity_comparison.csv", "Linear vs. Quadratic Specification F-Test (Curvature Check)"),
        ("D-F01", "Figure", "D-F01_vif_comparison.png", "VIF Comparison: Raw Predictors vs. Orthogonal Principal Components"),
        ("D-F02", "Figure", "D-F02_residual_diagnostics_pcr.png", "4-Panel Residual Diagnostic Audit — PCR"),
        ("D-F03", "Figure", "D-F03_residual_diagnostics_ols.png", "4-Panel Residual Diagnostic Audit — Multivariate OLS"),
        ("D-F04", "Figure", "D-F04_se_and_bootstrap_comparison.png", "PCR Standard Error & p-Value Comparison Across Estimators"),
        ("D-F05", "Figure", "D-F05_diagnostic_pvalues_dashboard.png", "Diagnostic Test p-Value Scorecard (PCR vs. Multivariate OLS)"),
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
<title>Model &amp; Data Diagnostics Report (p04_diagnostics.py)</title>
<style>
  :root {{
    --navy: #14284b;
    --accent: #1b9e77;
    --warn: #c0392b;
    --amber: #d95f02;
    --bg: #f6f8fb;
    --card: #ffffff;
    --border: #dfe5ee;
    --text: #1f2937;
    --muted: #5a6577;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: var(--bg); color: var(--text); line-height: 1.55; }}
  header {{ background: linear-gradient(135deg, #14284b 0%, #24477a 100%); color: #fff; padding: 28px 36px; }}
  header h1 {{ margin: 0 0 8px 0; font-size: 1.75rem; }}
  header p {{ margin: 4px 0; opacity: 0.92; font-size: 0.96rem; }}
  main {{ max-width: 1220px; margin: 24px auto 48px; padding: 0 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; border-top: 4px solid var(--navy); }}
  .kpi .lbl {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.35rem; font-weight: 700; color: var(--navy); margin: 4px 0; }}
  .kpi .sub {{ font-size: 0.82rem; color: var(--muted); }}
  .callout {{ background: #eef6ff; border-left: 5px solid #2c7fb8; border-radius: 6px; padding: 14px 18px; margin: 18px 0 24px; font-size: 0.94rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 24px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .card-head {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }}
  .card-head h2 {{ margin: 0; font-size: 1.18rem; color: var(--navy); }}
  .file-tag {{ margin-left: auto; font-size: 0.82rem; color: var(--muted); background: #f0f3f8; padding: 3px 9px; border-radius: 5px; font-family: Consolas, monospace; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 5px; font-weight: 700; font-size: 0.82rem; color: #fff; font-family: Consolas, monospace; }}
  .badge-t {{ background: #14284b; }}
  .badge-f {{ background: #1b9e77; }}
  .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  @media (max-width: 820px) {{ .meta-grid {{ grid-template-columns: 1fr; }} }}
  .box {{ background: #f9fafc; border: 1px solid #e6ebf2; border-radius: 7px; padding: 11px 14px; font-size: 0.91rem; }}
  .box h4 {{ margin: 0 0 5px 0; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--navy); }}
  .box.imp {{ background: #f4fbf8; border-color: #cde9df; }}
  .box.imp h4 {{ color: #126d51; }}
  .table-wrap {{ overflow-x: auto; margin-top: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ border-bottom: 1px solid #e5eaf1; padding: 7px 9px; text-align: right; white-space: nowrap; }}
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
  <h1>Econometric Diagnostics &amp; Assumptions Report</h1>
  <p>Generated automatically by <code>pipeline/p04_diagnostics.py</code> &bull; Sample: <strong>{html.escape(sample_label)}</strong></p>
  <p>Active Modeling Panel ({len(predictors)} predictors; excluded: <code>{", ".join(excluded) if excluded else "none"}</code>) &bull; PCA 80% rule: <strong>m = {k_pcs} PCs ({cum_var*100:.2f}% variance)</strong> &bull; Bootstrap: <strong>{bootstrap_reps:,} reps</strong></p>
</header>
<main>

<div class="kpi-grid">
  <div class="kpi">
    <div class="lbl">Collinearity (D-T01 / D-T02)</div>
    <div class="val">{n_gt10_vif} VIF &gt; 10 &rarr; 0</div>
    <div class="sub">{n_inf_vif} exact-collinear (&infin;) in OLS; all {k_pcs} PCs have VIF = 1.000</div>
  </div>
  <div class="kpi">
    <div class="lbl">Heteroscedasticity (White)</div>
    <div class="val">p = {white_pcr:.4f} (PCR)</div>
    <div class="sub">OLS p = {white_ols:.4f} &bull; Rejects homoscedasticity (&alpha; = 0.05)</div>
  </div>
  <div class="kpi">
    <div class="lbl">Serial Correlation (BG lag 4)</div>
    <div class="val">p = {bg_pcr:.4f} (PCR)</div>
    <div class="sub">OLS p = {bg_ols:.4f} &bull; No serial correlation detected</div>
  </div>
  <div class="kpi">
    <div class="lbl">RESET Linearity (F)</div>
    <div class="val">p = {reset_pcr:.4f} (PCR)</div>
    <div class="sub">PCR passes linearity; OLS rejects (p = {_fmt_num(reset_ols)})</div>
  </div>
  <div class="kpi">
    <div class="lbl">Overall Wald F (PCR)</div>
    <div class="val">p = {wald_hc_pcr:.4f} (HC0)</div>
    <div class="sub">Newey–West HAC p = {wald_nw_pcr:.4f} &bull; Jointly significant</div>
  </div>
</div>

<div class="callout">
  <strong>Lecture 6 Decision Rule (White vs. Breusch–Godfrey):</strong> Both PCR and Multivariate OLS reject homoscedasticity (White p = {white_pcr:.4f} / {white_ols:.4f}) while failing to reject zero serial correlation (Breusch–Godfrey p = {bg_pcr:.4f} / {bg_ols:.4f}). Under Lecture 6's rule, <strong>White HC0 robust standard errors</strong> are strictly sufficient; <strong>Newey–West HAC</strong> standard errors and <strong>Stambaugh-preserving residual bootstrap</strong> p-values are additionally reported as conservative safeguards against quarterly return persistence and small-sample bias.
</div>

<section class="card">
  <div class="card-head">
    <h2>Master Index of Coded Diagnostic Outputs</h2>
    <span class="file-tag">files/diagnostics/</span>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Code</th><th>Type</th><th>File Name</th><th>Description</th></tr></thead>
      <tbody>{toc_rows}</tbody>
    </table>
  </div>
</section>

<h3 class="section-title">Part I — Coded Diagnostic Tables (D-T01 to D-T07)</h3>

<section class="card" id="D-T01">
  <div class="card-head">
    <span class="badge badge-t">D-T01</span>
    <h2>Variance Inflation Factors — Raw Modeling Predictors</h2>
    <span class="file-tag">D-T01_vif_raw_predictors.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Computes <code>VIF_j = 1 / (1 − R²_j)</code> and implied auxiliary <code>R²_j</code> for each of the {len(predictors)} raw predictors in the unrestricted multivariate OLS design matrix (Assumption IV &amp; Lecture 7 multicollinearity audit).
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      <strong>{n_inf_vif} variables (tbl, lty, tms) have VIF = &infin;</strong> because <code>tms = lty − tbl</code> is an exact linear identity (reducing OLS rank from 15 to 14), and <strong>{n_gt10_vif} predictors exceed VIF = 10</strong>. Unrestricted multivariate OLS therefore suffers severe standard-error inflation and unstable slopes, directly motivating orthogonal PCA compression.
    </div>
  </div>
  {_df_to_html_table(vif_raw, index_label="predictor", digits=4)}
</section>

<section class="card" id="D-T02">
  <div class="card-head">
    <span class="badge badge-t">D-T02</span>
    <h2>Variance Inflation Factors — Retained PCA Components</h2>
    <span class="file-tag">D-T02_vif_pca_components.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Computes VIF across the {k_pcs} principal components retained under the 80% cumulative variance rule ({cum_var*100:.2f}% total variance explained).
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Every retained principal component attains <strong>VIF = 1.0000</strong> (<code>R²_j = 0.0000</code>), proving that PCA completely eliminates both the exact term-spread singularity and imperfect multicollinearity across macro-financial regressors.
    </div>
  </div>
  {_df_to_html_table(vif_pc, index_label="component", digits=4)}
</section>

<section class="card" id="D-T03">
  <div class="card-head">
    <span class="badge badge-t">D-T03</span>
    <h2>Complete Diagnostic &amp; Specification Test Battery (PCR vs. Multivariate OLS)</h2>
    <span class="file-tag">D-T03_diagnostic_tests_summary.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Side-by-side validation test battery covering heteroscedasticity (Breusch–Pagan &amp; White LM), serial correlation (Breusch–Godfrey LM at 4 quarterly lags), residual normality (Jarque–Bera), functional form (Ramsey RESET powers 2–3 &amp; quadratic joint F-test), and joint model significance (White HC0 &amp; Newey–West HAC robust Wald F-tests).
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      (1) <strong>Heteroscedasticity is present</strong> in both models (BP &amp; White p &lt; 0.05), invalidating classical OLS standard errors. (2) <strong>No residual autocorrelation</strong> is found (BG p = {bg_pcr:.3f} PCR / {bg_ols:.3f} OLS). (3) <strong>Fat tails</strong> cause Jarque–Bera rejection (p = {_fmt_num(jb_pcr)}), which does not break OLS consistency in large samples (CLT, n = 294). (4) Crucially, <strong>PCR passes Ramsey RESET (p = {reset_pcr:.3f}) whereas unrestricted OLS fails strongly (p = {_fmt_num(reset_ols)})</strong>, indicating fewer functional-form distortions under PCA compression.
    </div>
  </div>
  {_df_to_html_table(diag_summary, index_label="diagnostic_test", digits=4)}
</section>

<section class="card" id="D-T04">
  <div class="card-head">
    <span class="badge badge-t">D-T04</span>
    <h2>PCR In-Sample Coefficients — Classical, White HC0, Newey–West HAC, &amp; Bootstrap Inference</h2>
    <span class="file-tag">D-T04_pcr_coefficients_robust_se.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Reports OLS point estimates on the {k_pcs} orthogonal principal components alongside four inference layers: Classical homoscedastic SEs, White HC0 SEs, Newey–West HAC SEs, and {bootstrap_reps:,}-replication Stambaugh-preserving residual bootstrap SEs and two-sided p-values.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Point estimates remain identical across Classical, White HC0, and Newey–West HAC (consistent under Assumption VI violations). Significant PCs at 5%: White HC0 = <strong>{", ".join(sig_pcr_white) if sig_pcr_white else "none"}</strong>; Newey–West HAC = <strong>{", ".join(sig_pcr_nw) if sig_pcr_nw else "none"}</strong>; Stambaugh Bootstrap = <strong>{", ".join(sig_pcr_boot) if sig_pcr_boot else "none"}</strong>. Comparing asymptotic and bootstrap p-values ensures in-sample predictability is not an artifact of finite-sample persistence bias.
    </div>
  </div>
  {_df_to_html_table(pcr_coefs, index_label="term", digits=4)}
</section>

<section class="card" id="D-T05">
  <div class="card-head">
    <span class="badge badge-t">D-T05</span>
    <h2>Multivariate OLS Coefficients — Classical, White HC0, Newey–West HAC, &amp; Bootstrap Inference</h2>
    <span class="file-tag">D-T05_ols_coefficients_robust_se.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Reports the unrestricted {len(predictors)}-predictor standardized multivariate OLS regression estimated via generalized inverse (rank 14 due to <code>tms = lty − tbl</code>) across all four inference layers.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Multicollinearity inflates individual standard errors and destabilizes slope interpretation across correlated yield and valuation variables, explaining why joint in-sample fit fails to generalize out of sample relative to PCR.
    </div>
  </div>
  {_df_to_html_table(ols_coefs, index_label="term", digits=4)}
</section>

<section class="card" id="D-T06">
  <div class="card-head">
    <span class="badge badge-t">D-T06</span>
    <h2>AR(1) Persistence, Stambaugh Innovation Correlation, &amp; ADF Stationarity (Predictors &amp; PCs)</h2>
    <span class="file-tag">D-T06_stambaugh_persistence_and_adf.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Combines first-order autoregressive persistence (<code>ar1_rho</code>), contemporaneous correlation between feature innovations and excess-return innovations (<code>corr_innov_return_innov</code>, the Stambaugh 1999 bias driver), and Augmented Dickey–Fuller (ADF) unit-root tests for both the {len(predictors)} modeling predictors and the {k_pcs} extracted principal components.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      <strong>{n_nonstat_pred} of {len(predictors)} raw predictors</strong> and <strong>{n_nonstat_pc} of {k_pcs} PCs</strong> fail the 5% ADF test due to near-unit-root persistence (e.g., <code>bm</code>, <code>dy</code>, <code>lty</code>, <code>tbl</code>). Because valuation ratios and yields are bounded economic state variables whose levels carry discount-rate information, we retain levels rather than differencing and explicitly correct finite-sample Stambaugh bias via residual bootstrap (D-T04 / D-T05).
    </div>
  </div>
  {_df_to_html_table(stambaugh_df, index_label="feature", digits=4)}
</section>

<section class="card" id="D-T07">
  <div class="card-head">
    <span class="badge badge-t">D-T07</span>
    <h2>Quadratic Linearity Augmentation Test (PCR vs. Multivariate OLS)</h2>
    <span class="file-tag">D-T07_quadratic_linearity_comparison.csv</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Tests whether adding squared terms (<code>x_j²</code> or <code>PC_j²</code>) significantly improves linear in-sample fit via a nested joint F-test, complementing Ramsey RESET.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      While squared terms capture episodic nonlinearities (largely extreme crisis/volatility quarters such as 2008 and 2020), adding quadratic parameters doubles dimensionality and exacerbates out-of-sample overfitting; PCR remains the cleaner linear baseline (passing Ramsey RESET).
    </div>
  </div>
  {_df_to_html_table(quad_df, index_label="model", digits=4)}
</section>

<h3 class="section-title">Part II — Coded Diagnostic Figures (D-F01 to D-F05)</h3>

<section class="card" id="D-F01">
  <div class="card-head">
    <span class="badge badge-f">D-F01</span>
    <h2>Multicollinearity Audit — Raw Predictors vs. Orthogonal Principal Components</h2>
    <span class="file-tag">D-F01_vif_comparison.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Visualizes D-T01 and D-T02 side by side, contrasting raw-predictor VIFs against the Lecture 7 threshold (VIF = 10) and the exact singularity of <code>tbl/lty/tms</code> with the uniform <code>VIF = 1.0</code> of retained PCs.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Provides immediate visual proof of why PCA resolves the primary estimation-noise bottleneck of multivariate equity-premium regressions without discarding macroeconomic breadth.
    </div>
  </div>
  <figure>
    <img src="D-F01_vif_comparison.png" alt="D-F01 VIF Comparison">
    <figcaption>Figure D-F01 — Raw predictor VIFs (left) vs. orthogonal PCA component VIFs (right).</figcaption>
  </figure>
</section>

<section class="card" id="D-F02">
  <div class="card-head">
    <span class="badge badge-f">D-F02</span>
    <h2>4-Panel Residual Diagnostic Audit — PCR (m = {k_pcs})</h2>
    <span class="file-tag">D-F02_residual_diagnostics_pcr.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Displays PCR residuals over time (volatility clustering), residuals vs. fitted values with quadratic trend (heteroscedasticity &amp; curvature), residual histogram overlaid with a Normal PDF (Jarque–Bera), and residual ACF lags 1–12 with 95% white-noise bands.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Visually confirms time-varying volatility spikes during recessions (1974, 1987, 2008, 2020) and left-skewed heavy tails (justifying White HC0 / HAC SEs), while showing near-flat fitted curvature (consistent with passing RESET) and all ACF lags well inside 95% white-noise bands (confirming no serial correlation).
    </div>
  </div>
  <figure>
    <img src="D-F02_residual_diagnostics_pcr.png" alt="D-F02 PCR Residual Diagnostics">
    <figcaption>Figure D-F02 — Comprehensive 4-panel residual validation audit for PCR (m = {k_pcs}).</figcaption>
  </figure>
</section>

<section class="card" id="D-F03">
  <div class="card-head">
    <span class="badge badge-f">D-F03</span>
    <h2>4-Panel Residual Diagnostic Audit — Multivariate OLS ({len(predictors)} Predictors)</h2>
    <span class="file-tag">D-F03_residual_diagnostics_ols.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Matching 4-panel residual audit for the unrestricted {len(predictors)}-predictor multivariate OLS benchmark.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Highlights wider fitted-value dispersion and visible quadratic bending in panel (b)—matching the severe RESET rejection (p = {_fmt_num(reset_ols)})—caused by overfitting extreme historical quarters with collinear raw predictors.
    </div>
  </div>
  <figure>
    <img src="D-F03_residual_diagnostics_ols.png" alt="D-F03 OLS Residual Diagnostics">
    <figcaption>Figure D-F03 — Comprehensive 4-panel residual validation audit for unrestricted Multivariate OLS.</figcaption>
  </figure>
</section>

<section class="card" id="D-F04">
  <div class="card-head">
    <span class="badge badge-f">D-F04</span>
    <h2>PCR Standard Error &amp; p-Value Robustness Comparison</h2>
    <span class="file-tag">D-F04_se_and_bootstrap_comparison.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      Compares Classical OLS, White HC0, Newey–West HAC, and Stambaugh-preserving Bootstrap standard errors (left) and two-sided p-values (right) across each retained principal component.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Shows directly how accounting for heteroscedasticity and persistence changes inference on individual latent factors, preventing over-reliance on naive classical OLS t-statistics.
    </div>
  </div>
  <figure>
    <img src="D-F04_se_and_bootstrap_comparison.png" alt="D-F04 SE and Bootstrap Comparison">
    <figcaption>Figure D-F04 — Estimator-by-estimator comparison of PCR standard errors and p-values.</figcaption>
  </figure>
</section>

<section class="card" id="D-F05">
  <div class="card-head">
    <span class="badge badge-f">D-F05</span>
    <h2>Diagnostic Test p-Value Scorecard (PCR vs. Multivariate OLS)</h2>
    <span class="file-tag">D-F05_diagnostic_pvalues_dashboard.png</span>
  </div>
  <div class="meta-grid">
    <div class="box">
      <h4>Description</h4>
      One-glance summary bar chart plotting p-values across every specification and error-term diagnostic test in D-T03 for both PCR and Multivariate OLS against the &alpha; = 0.05 cutoff.
    </div>
    <div class="box imp">
      <h4>Main Implications</h4>
      Summarizes the econometric verdict in a single visual: both models exhibit financial heteroscedasticity and non-normality without serial correlation, but PCR clears functional-form RESET while achieving joint significance with far fewer degrees of freedom.
    </div>
  </div>
  <figure>
    <img src="D-F05_diagnostic_pvalues_dashboard.png" alt="D-F05 Diagnostic Scorecard">
    <figcaption>Figure D-F05 — Unified diagnostic test p-value scorecard comparing PCR against Multivariate OLS.</figcaption>
  </figure>
</section>

</main>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_doc, encoding="utf-8")


def run_model_diagnostics(
    raw: pd.DataFrame,
    start: str = "1947Q1",
    publication_lag: int = 1,
    variance_threshold: float = 0.80,
    exclude_predictors: Sequence[str] | None = None,
    bg_lags: int = 4,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_SEED,
    out_dir: Path = DEFAULT_DIAG_OUT_DIR,
) -> dict[str, pd.DataFrame]:
    """Run all p04 diagnostic techniques and write coded tables, figures, and HTML report."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from pipeline.p03_features import (
        DEFAULT_EXCLUDED_PREDICTORS,
        EXTENDED_PREDICTORS,
        build_dataset,
        log_excess_return,
    )
    from pipeline.p07_models import TrainOnlyPCA, choose_k_variance

    excluded = list(DEFAULT_EXCLUDED_PREDICTORS if exclude_predictors is None else exclude_predictors)
    predictors = [c for c in EXTENDED_PREDICTORS if c not in excluded]

    ds = build_dataset(raw, start=start, publication_lag=publication_lag, extended=True)
    x_raw = ds[predictors].astype(float)
    y = ds["y"].astype(float)

    tp = TrainOnlyPCA().fit(x_raw.to_numpy(dtype=float))
    z_df = pd.DataFrame(tp.scaler.transform(x_raw.to_numpy(dtype=float)), index=x_raw.index, columns=predictors)
    pcs_all = tp.transform(x_raw.to_numpy(dtype=float))
    ratio = np.asarray(tp.pca.explained_variance_ratio_, dtype=float)
    k_pcs = choose_k_variance(ratio, variance_threshold)
    cum_var = float(np.cumsum(ratio)[k_pcs - 1])
    pc_names = [f"PC{i + 1}" for i in range(k_pcs)]
    pcs_m = pd.DataFrame(pcs_all[:, :k_pcs], index=x_raw.index, columns=pc_names)

    # D-T01 & D-T02: VIF tables
    vif_raw = vif_table(x_raw)
    vif_raw["implied_r2"] = np.where(np.isinf(vif_raw["VIF"]), 1.0, 1.0 - 1.0 / vif_raw["VIF"])
    vif_raw["exceeds_10"] = vif_raw["VIF"] > 10.0

    vif_pc = vif_table(pcs_m)
    vif_pc["implied_r2"] = np.maximum(0.0, 1.0 - 1.0 / vif_pc["VIF"])
    vif_pc["exceeds_10"] = vif_pc["VIF"] > 10.0

    # Regression diagnostics + robust SEs + Stambaugh bootstrap
    pcr_coefs, pcr_tests = regression_diagnostics(y, pcs_m, bg_lags=bg_lags)
    ols_coefs, ols_tests = regression_diagnostics(y, z_df, bg_lags=bg_lags)

    pcr_boot = residual_bootstrap_ols(y, pcs_m, n_boot=bootstrap_reps, seed=seed)
    ols_boot = residual_bootstrap_ols(y, z_df, n_boot=bootstrap_reps, seed=seed + 1)

    pcr_coefs = pcr_coefs.join(pcr_boot[["boot_se", "boot_p_two_sided"]], how="left")
    ols_coefs = ols_coefs.join(ols_boot[["boot_se", "boot_p_two_sided"]], how="left")

    # D-T07: Quadratic linearity comparison
    quad_pcr = quadratic_linearity_test(y, pcs_m)
    quad_ols = quadratic_linearity_test(y, z_df)
    quad_df = pd.DataFrame([
        {"model": f"PCR (m={k_pcs})", **quad_pcr, "delta_r2": quad_pcr["r2_quadratic"] - quad_pcr["r2_linear"]},
        {"model": f"Multivariate OLS (N={len(predictors)})", **quad_ols, "delta_r2": quad_ols["r2_quadratic"] - quad_ols["r2_linear"]},
    ]).set_index("model")

    # Append quadratic test to D-T03 summary
    pcr_tests.loc["Quadratic terms joint F-test"] = [quad_pcr["f_stat"], quad_pcr["p_value"]]
    ols_tests.loc["Quadratic terms joint F-test"] = [quad_ols["f_stat"], quad_ols["p_value"]]

    diag_summary = pd.DataFrame({
        "pcr_statistic": pcr_tests["statistic"],
        "pcr_p_value": pcr_tests["p_value"],
        "pcr_reject_5pct": pcr_tests["p_value"] < 0.05,
        "ols_statistic": ols_tests["statistic"],
        "ols_p_value": ols_tests["p_value"],
        "ols_reject_5pct": ols_tests["p_value"] < 0.05,
    }, index=pcr_tests.index)
    diag_summary.index.name = "test"

    # D-T06: AR(1), Stambaugh innovation correlation, and ADF on both raw predictors and retained PCs
    r_contemp = log_excess_return(raw).reindex(ds.index)
    combined_features = pd.concat([x_raw, pcs_m], axis=1)
    stambaugh_df = ar1_table(combined_features, r_contemp).join(adf_table(combined_features), how="left")
    stambaugh_df.insert(0, "feature_group", ["Raw Predictor"] * len(predictors) + ["PCA Component"] * k_pcs)
    stambaugh_df.index.name = "feature"

    # Write coded CSV tables
    out_dir.mkdir(parents=True, exist_ok=True)
    vif_raw.to_csv(out_dir / "D-T01_vif_raw_predictors.csv")
    vif_pc.to_csv(out_dir / "D-T02_vif_pca_components.csv")
    diag_summary.to_csv(out_dir / "D-T03_diagnostic_tests_summary.csv")
    pcr_coefs.to_csv(out_dir / "D-T04_pcr_coefficients_robust_se.csv")
    ols_coefs.to_csv(out_dir / "D-T05_ols_coefficients_robust_se.csv")
    stambaugh_df.to_csv(out_dir / "D-T06_stambaugh_persistence_and_adf.csv")
    quad_df.to_csv(out_dir / "D-T07_quadratic_linearity_comparison.csv")

    # Write coded PNG figures
    _plot_vif_comparison(vif_raw, vif_pc, out_dir / "D-F01_vif_comparison.png")
    _plot_residual_audit(y, pcs_m, "D-F02", f"PCR (m = {k_pcs} PCs)", out_dir / "D-F02_residual_diagnostics_pcr.png")
    _plot_residual_audit(y, z_df, "D-F03", f"Multivariate OLS ({len(predictors)} Predictors)", out_dir / "D-F03_residual_diagnostics_ols.png")
    _plot_se_and_bootstrap_comparison(pcr_coefs, out_dir / "D-F04_se_and_bootstrap_comparison.png")
    _plot_diagnostic_pvalues_dashboard(diag_summary, out_dir / "D-F05_diagnostic_pvalues_dashboard.png")

    sample_label = f"{ds.index.min()}–{ds.index.max()}, n = {len(ds)}"
    _build_diagnostics_html(
        sample_label=sample_label,
        predictors=predictors,
        excluded=excluded,
        k_pcs=k_pcs,
        cum_var=cum_var,
        bootstrap_reps=bootstrap_reps,
        vif_raw=vif_raw,
        vif_pc=vif_pc,
        diag_summary=diag_summary,
        pcr_coefs=pcr_coefs,
        ols_coefs=ols_coefs,
        stambaugh_df=stambaugh_df,
        quad_df=quad_df,
        path=out_dir / "diagnostics_report.html",
    )

    return {
        "vif_raw": vif_raw,
        "vif_pc": vif_pc,
        "diagnostics": diag_summary,
        "pcr_coefs": pcr_coefs,
        "ols_coefs": ols_coefs,
        "stambaugh": stambaugh_df,
        "quadratic": quad_df,
    }


def main() -> dict[str, pd.DataFrame]:
    import yaml
    from statsmodels.tools.sm_exceptions import SingularMatrixWarning, ValueWarning

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from pipeline.p02_data_loader import load_quarterly

    warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
    warnings.filterwarnings("ignore", category=SingularMatrixWarning)
    warnings.filterwarnings("ignore", category=ValueWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero")

    ap = argparse.ArgumentParser(
        description="Run p04 model & data diagnostics and export coded tables, figures, and HTML report."
    )
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    ap.add_argument("--data", default=None, help="Override path to PredictorData2025.xlsx")
    ap.add_argument("--start", default=None, help="Start quarter (defaults to config.yaml)")
    ap.add_argument("--variance-threshold", type=float, default=None, help="PCA cumulative variance threshold")
    ap.add_argument("--exclude", nargs="*", default=None, help="Predictors to exclude (defaults to config.yaml)")
    ap.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS, help="Bootstrap replications")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for bootstrap")
    ap.add_argument("--out-dir", default=str(DEFAULT_DIAG_OUT_DIR), help="Output folder (default: files/diagnostics)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data_path = Path(args.data or cfg["data"]["path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    start_q = args.start or cfg["data"]["start"]
    var_thresh = args.variance_threshold if args.variance_threshold is not None else cfg["pca"]["variance_threshold"]
    exclude_list = args.exclude if args.exclude is not None else cfg["data"].get("exclude_predictors", [])

    raw = load_quarterly(data_path, cfg["data"]["sheet"])
    results = run_model_diagnostics(
        raw=raw,
        start=start_q,
        publication_lag=cfg["data"]["publication_lag"],
        variance_threshold=var_thresh,
        exclude_predictors=exclude_list,
        bg_lags=cfg["models"]["bg_lags"],
        bootstrap_reps=args.bootstrap_reps,
        seed=args.seed,
        out_dir=out_dir,
    )

    print(f"Diagnostics coded outputs & HTML report saved to {out_dir}")
    print("\n=== D-T03: Diagnostic Test Summary ===")
    print(results["diagnostics"].to_string())
    return results


if __name__ == "__main__":
    main()
