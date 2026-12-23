"""p08: Out-of-sample evaluation metrics (R^2_OS, CT truncation, MSE-F, Clark-West, CSSED) and portfolio CER."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def oos_r2(y: np.ndarray, yhat: np.ndarray, yhat_bench: np.ndarray) -> float:
    """Campbell & Thompson (2008) out-of-sample R^2."""
    y, yhat, yhat_bench = map(lambda a: np.asarray(a, float), (y, yhat, yhat_bench))
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - yhat_bench) ** 2)


def ct_truncate(yhat: np.ndarray) -> np.ndarray:
    """Campbell & Thompson (2008) non-negativity restriction: max(0, yhat)."""
    return np.maximum(0.0, np.asarray(yhat, dtype=float))


def mse_f_stat(y: np.ndarray, yhat_restricted: np.ndarray, yhat_unrestricted: np.ndarray) -> float:
    """Clark & McCracken (2001) MSE-F test statistic for nested models.

    MSE-F = P * (MSE_restricted - MSE_unrestricted) / MSE_unrestricted.
    Positive values indicate lower MSPE for the unrestricted model.
    """
    y = np.asarray(y, float)
    r = np.asarray(yhat_restricted, float)
    u = np.asarray(yhat_unrestricted, float)
    p = len(y)
    mse_r = float(np.mean((y - r) ** 2))
    mse_u = float(np.mean((y - u) ** 2))
    return float(p * (mse_r - mse_u) / mse_u) if mse_u > 0 else float("nan")


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def clark_west(y, yhat_restricted, yhat_unrestricted) -> dict:
    """Clark & West (2007) MSPE-adjusted test for nested models."""
    y = np.asarray(y, float)
    r = np.asarray(yhat_restricted, float)
    u = np.asarray(yhat_unrestricted, float)
    f = (y - r) ** 2 - ((y - u) ** 2 - (r - u) ** 2)
    n = len(f)
    mean = f.mean()
    se = f.std(ddof=1) / np.sqrt(n)
    t = mean / se
    p_one = 1.0 - stats.norm.cdf(t)
    return {"cw_stat": float(t), "cw_pvalue_one_sided": float(p_one), "n": int(n)}


def regression_metrics(fc: pd.DataFrame, models: dict[str, str],
                       bench_col: str = "yhat_hist_mean") -> pd.DataFrame:
    rows = []
    for name, col in models.items():
        row = {
            "model": name,
            "rmse": rmse(fc["y"], fc[col]),
            "mae": mae(fc["y"], fc[col]),
        }
        if col == bench_col:
            row.update({"oos_r2_vs_mean": 0.0, "mse_f_stat": np.nan, "cw_stat": np.nan, "cw_pvalue_one_sided": np.nan})
        else:
            cw = clark_west(fc["y"], fc[bench_col], fc[col])
            row.update({
                "oos_r2_vs_mean": oos_r2(fc["y"], fc[col], fc[bench_col]),
                "mse_f_stat": mse_f_stat(fc["y"], fc[bench_col], fc[col]),
                "cw_stat": cw["cw_stat"],
                "cw_pvalue_one_sided": cw["cw_pvalue_one_sided"],
            })
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def cssed(y, yhat_model, yhat_bench) -> np.ndarray:
    """Cumulative squared-error difference: sum(e_bench^2 - e_model^2). Positive = model better."""
    eb = np.asarray(y, float) - np.asarray(yhat_bench, float)
    em = np.asarray(y, float) - np.asarray(yhat_model, float)
    return np.cumsum(eb ** 2 - em ** 2)


def variance_forecast(excess_by_quarter: pd.Series, target_quarters: pd.Index,
                      window: int = 20) -> pd.Series:
    """Rolling variance of the `window` excess returns realised before each target quarter."""
    out = {}
    for q in target_quarters:
        past = excess_by_quarter[excess_by_quarter.index < q].dropna()
        out[q] = float(past.iloc[-window:].var(ddof=1))
    return pd.Series(out, name="var_forecast")


def economic_value(fc: pd.DataFrame, var_fc: pd.Series, forecast_cols: dict[str, str],
                   gamma: float = 3.0, wmin: float = 0.0, wmax: float = 1.5,
                   include_all_equity: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean-variance investor: w = clip(forecast / (gamma * var), wmin, wmax).

    Portfolio return = rf + w * excess return. Reports annualised mean, volatility,
    Sharpe ratio, and certainty-equivalent return (CER = mu - gamma/2 * sigma^2),
    alongside an optional all-equity-all-the-time (w = 1.0) benchmark.
    """
    weights = pd.DataFrame(index=fc.index)
    rows = []
    simple_ex = np.expm1(fc["y"])

    for name, col in forecast_cols.items():
        w = (fc[col] / (gamma * var_fc.reindex(fc.index))).clip(wmin, wmax)
        weights[name] = w
        rp = fc["rf_next"] + w * simple_ex
        mu, sd = rp.mean(), rp.std(ddof=1)
        ex = w * simple_ex
        cer = mu - 0.5 * gamma * sd ** 2
        rows.append({
            "strategy": name,
            "avg_weight": float(w.mean()),
            "mean_return_ann": float(mu * 4),
            "volatility_ann": float(sd * 2),
            "sharpe_ann": float(ex.mean() / ex.std(ddof=1) * 2),
            "cer_ann": float(cer * 4),
        })

    if include_all_equity:
        w_eq = pd.Series(1.0, index=fc.index)
        weights["all_equity"] = w_eq
        rp_eq = fc["rf_next"] + simple_ex
        mu_eq, sd_eq = rp_eq.mean(), rp_eq.std(ddof=1)
        cer_eq = mu_eq - 0.5 * gamma * sd_eq ** 2
        rows.append({
            "strategy": "all_equity",
            "avg_weight": 1.0,
            "mean_return_ann": float(mu_eq * 4),
            "volatility_ann": float(sd_eq * 2),
            "sharpe_ann": float(simple_ex.mean() / simple_ex.std(ddof=1) * 2),
            "cer_ann": float(cer_eq * 4),
        })

    res = pd.DataFrame(rows).set_index("strategy")
    if "historical_mean" in res.index:
        res["cer_gain_vs_mean_ann"] = res["cer_ann"] - res.loc["historical_mean", "cer_ann"]
    if "all_equity" in res.index:
        res["cer_gain_vs_all_equity_ann"] = res["cer_ann"] - res.loc["all_equity", "cer_ann"]
    return res, weights
