"""Full-sample OLS assumption diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import (
    acorr_breusch_godfrey, het_white, linear_reset,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import adfuller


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
        # return innovation: residual of y on lagged predictor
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
    """Fit OLS of y on x (with intercept) and run residual diagnostics.

    Returns (coefficient table with classical and Newey-West SEs, test table).
    """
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
    bg_lm, bg_p, bg_f, bg_fp = acorr_breusch_godfrey(ols, nlags=bg_lags)
    jb, jb_p, skew, kurt = jarque_bera(ols.resid)
    reset = linear_reset(ols, power=3, use_f=True)
    tests = pd.DataFrame([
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


def logit_summary(y: pd.Series, x: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    X = sm.add_constant(x.astype(float), has_constant="add")
    res = sm.Logit(y.astype(float), X).fit(disp=0, maxiter=200)
    tab = pd.DataFrame({"coef": res.params, "se": res.bse, "z": res.tvalues, "p_value": res.pvalues})
    info = {
        "mcfadden_pseudo_r2": float(res.prsquared),
        "llf": float(res.llf),
        "llnull": float(res.llnull),
        "lr_stat": float(res.llr),
        "lr_pvalue": float(res.llr_pvalue),
        "n": int(res.nobs),
        "converged": bool(res.mle_retvals.get("converged", True)),
    }
    return tab, info
