"""p04: Preliminary screening, OLS assumption diagnostics, HAC SEs, and Stambaugh bootstrap."""
from __future__ import annotations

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
        {"test": "Breusch-Pagan heteroscedasticity (LM)", "statistic": bp_lm, "p_value": bp_p},
        {"test": "White heteroscedasticity (LM)", "statistic": w_lm, "p_value": w_p},
        {"test": f"Breusch-Godfrey LM (lags={bg_lags})", "statistic": bg_lm, "p_value": bg_p},
        {"test": "Jarque-Bera normality", "statistic": jb, "p_value": jb_p},
        {"test": "RESET linearity (F, powers 2-3)", "statistic": float(reset.fvalue), "p_value": float(reset.pvalue)},
        {"test": f"Overall F-test (Newey-West lags={L})", "statistic": float(hac.fvalue), "p_value": float(hac.f_pvalue)},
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
