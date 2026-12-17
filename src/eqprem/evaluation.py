"""Out-of-sample evaluation metrics and economic value."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def oos_r2(y: np.ndarray, yhat: np.ndarray, yhat_bench: np.ndarray) -> float:
    """Campbell & Thompson (2008) out-of-sample R^2."""
    y, yhat, yhat_bench = map(lambda a: np.asarray(a, float), (y, yhat, yhat_bench))
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - yhat_bench) ** 2)


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def clark_west(y, yhat_restricted, yhat_unrestricted) -> dict:
    """Clark & West (2007) MSPE-adjusted test for nested models.

    f_t = e_r^2 - [e_u^2 - (yhat_r - yhat_u)^2]; regress f on a constant.
    H0: equal MSPE; H1: unrestricted model has lower MSPE (one-sided).
    """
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
            row.update({"oos_r2_vs_mean": 0.0, "cw_stat": np.nan, "cw_pvalue_one_sided": np.nan})
        else:
            cw = clark_west(fc["y"], fc[bench_col], fc[col])
            row.update({
                "oos_r2_vs_mean": oos_r2(fc["y"], fc[col], fc[bench_col]),
                "cw_stat": cw["cw_stat"],
                "cw_pvalue_one_sided": cw["cw_pvalue_one_sided"],
            })
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def classification_metrics(fc: pd.DataFrame, models: dict[str, str], threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    y = fc["y_up"].to_numpy(int)
    for name, col in models.items():
        p = fc[col].to_numpy(float)
        pred = (p >= threshold).astype(int)
        auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
        if np.all(p == p[0]):
            auc = 0.5  # constant probability carries no ranking information
        rows.append({
            "model": name,
            "hit_rate": float(np.mean(pred == y)),
            "auc": float(auc),
            "brier": float(np.mean((p - y) ** 2)),
            "share_predicted_up": float(pred.mean()),
        })
    return pd.DataFrame(rows).set_index("model")


def cssed(y, yhat_model, yhat_bench) -> np.ndarray:
    """Cumulative squared-error difference: sum(e_bench^2 - e_model^2). Positive = model better."""
    eb = np.asarray(y, float) - np.asarray(yhat_bench, float)
    em = np.asarray(y, float) - np.asarray(yhat_model, float)
    return np.cumsum(eb ** 2 - em ** 2)


def variance_forecast(excess_by_quarter: pd.Series, target_quarters: pd.Index,
                      window: int = 20) -> pd.Series:
    """Rolling variance of the `window` excess returns realised before each target quarter.

    excess_by_quarter is indexed by the quarter in which the return is realised.
    For target quarter q only returns realised in quarters < q are used.
    """
    out = {}
    for q in target_quarters:
        past = excess_by_quarter[excess_by_quarter.index < q].dropna()
        out[q] = float(past.iloc[-window:].var(ddof=1))
    return pd.Series(out, name="var_forecast")


def economic_value(fc: pd.DataFrame, var_fc: pd.Series, forecast_cols: dict[str, str],
                   gamma: float = 3.0, wmin: float = 0.0, wmax: float = 1.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean-variance investor: w = clip(forecast / (gamma * var), wmin, wmax).

    Portfolio return = rf + w * excess return. Reports annualised mean, volatility,
    Sharpe ratio and certainty-equivalent return (CER = mu - gamma/2 * sigma^2).
    """
    weights = pd.DataFrame(index=fc.index)
    rows = []
    for name, col in forecast_cols.items():
        w = (fc[col] / (gamma * var_fc.reindex(fc.index))).clip(wmin, wmax)
        weights[name] = w
        rp = fc["rf_next"] + w * fc["y"].pipe(np.expm1)  # simple excess return
        mu, sd = rp.mean(), rp.std(ddof=1)
        ex = w * np.expm1(fc["y"])
        cer = mu - 0.5 * gamma * sd ** 2
        rows.append({
            "strategy": name,
            "avg_weight": float(w.mean()),
            "mean_return_ann": float(mu * 4),
            "volatility_ann": float(sd * 2),
            "sharpe_ann": float(ex.mean() / ex.std(ddof=1) * 2),
            "cer_ann": float(cer * 4),
        })
    res = pd.DataFrame(rows).set_index("strategy")
    if "historical_mean" in res.index:
        res["cer_gain_vs_mean_ann"] = res["cer_ann"] - res.loc["historical_mean", "cer_ann"]
    return res, weights
