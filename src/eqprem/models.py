"""PCA, OLS and logistic models, and the expanding/rolling out-of-sample loop."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class TrainOnlyPCA:
    """Standardise + PCA fitted on the training window only.

    The scaler and the PCA are fitted in `fit` on the training predictors; `transform`
    only applies them, so test observations never influence means, scales or loadings.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.pca = PCA()
        self.fitted_ = False

    def fit(self, x_train: np.ndarray) -> "TrainOnlyPCA":
        z = self.scaler.fit_transform(np.asarray(x_train, dtype=float))
        self.pca.fit(z)
        self.fitted_ = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TrainOnlyPCA must be fitted before transform")
        return self.pca.transform(self.scaler.transform(np.asarray(x, dtype=float)))


def choose_k_variance(explained_ratio: np.ndarray, threshold: float = 0.8) -> int:
    """Smallest k such that the first k components explain at least `threshold` of variance."""
    cum = np.cumsum(explained_ratio)
    return int(np.searchsorted(cum, threshold - 1e-12) + 1)


def bai_ng_k(z: np.ndarray, criterion: str = "IC2", kmax: int | None = None) -> int:
    """Bai & Ng (2002) information criterion for the number of factors.

    z: T x N standardised panel. For k factors, V(k) is the average squared residual
    from projecting the panel on the first k principal components (divided by N*T).
    """
    z = np.asarray(z, dtype=float)
    t, n = z.shape
    kmax = min(n, t) if kmax is None else min(kmax, n, t)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    total = float((z ** 2).sum())
    ics = []
    for k in range(kmax + 1):
        resid_ss = total - float((s[:k] ** 2).sum())
        v = resid_ss / (n * t)
        cnt = (n + t) / (n * t)
        if criterion == "IC1":
            pen = k * cnt * np.log(n * t / (n + t))
        elif criterion == "IC2":
            pen = k * cnt * np.log(min(n, t))
        elif criterion == "IC3":
            pen = k * np.log(min(n, t)) / min(n, t)
        else:
            raise ValueError(f"Unknown Bai-Ng criterion {criterion}")
        ics.append(np.log(v) + pen if v > 0 else -np.inf)
    return int(np.argmin(ics))


def select_k(tp: TrainOnlyPCA, x_train_std: np.ndarray, method: str = "variance",
             threshold: float = 0.8, criterion: str = "IC2") -> int:
    if method == "variance":
        k = choose_k_variance(tp.pca.explained_variance_ratio_, threshold)
    elif method == "bai_ng":
        k = bai_ng_k(x_train_std, criterion)
    else:
        raise ValueError(f"Unknown k method {method}")
    return max(1, k)


def fit_ols(y: np.ndarray, x: np.ndarray):
    """OLS with intercept."""
    return sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float), has_constant="add")).fit()


def predict_ols(res, x: np.ndarray) -> np.ndarray:
    return np.asarray(res.predict(sm.add_constant(np.atleast_2d(np.asarray(x, float)), has_constant="add")))


def fit_logit(y: np.ndarray, x: np.ndarray):
    """Logistic regression with intercept (MLE via statsmodels)."""
    X = sm.add_constant(np.asarray(x, float), has_constant="add")
    try:
        return sm.Logit(np.asarray(y, float), X).fit(disp=0, maxiter=200)
    except Exception:
        return sm.Logit(np.asarray(y, float), X).fit_regularized(disp=0, alpha=1e-4)


def predict_logit(res, x: np.ndarray) -> np.ndarray:
    X = sm.add_constant(np.atleast_2d(np.asarray(x, float)), has_constant="add")
    return np.asarray(res.predict(X))


def oos_forecasts(data: pd.DataFrame, predictors: list[str], oos_start: str = "1970Q1",
                 window: str = "expanding", rolling_quarters: int = 80,
                 k_method: str = "variance", variance_threshold: float = 0.8,
                 bai_ng_criterion: str = "IC2",
                 oos_end: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recursive out-of-sample forecasts for every target quarter >= oos_start (<= oos_end).

    For a target quarter q, the training set contains only rows whose target quarter is
    strictly before q (i.e. returns already realised when q starts). Scaler, PCA, k,
    OLS and logit are all estimated on that training set only.
    """
    start = pd.Period(oos_start, freq="Q")
    targets = data["target_quarter"]
    rows, klog = [], []
    for i in range(len(data)):
        q = targets.iloc[i]
        if q < start:
            continue
        if oos_end is not None and q > pd.Period(oos_end, freq="Q"):
            continue
        train_mask = (targets < q).to_numpy()
        if window == "rolling":
            idx = np.flatnonzero(train_mask)
            keep = idx[-rolling_quarters:]
            train_mask = np.zeros(len(data), dtype=bool)
            train_mask[keep] = True
        elif window != "expanding":
            raise ValueError(f"Unknown window {window}")

        tr = data[train_mask]
        x_tr = tr[predictors].to_numpy(float)
        x_te = data[predictors].iloc[[i]].to_numpy(float)
        y_tr = tr["y"].to_numpy(float)
        up_tr = tr["y_up"].to_numpy(float)

        tp = TrainOnlyPCA().fit(x_tr)
        f_tr = tp.transform(x_tr)
        f_te = tp.transform(x_te)
        k = select_k(tp, tp.scaler.transform(x_tr), k_method, variance_threshold, bai_ng_criterion)

        # Model 1: OLS on the first k principal components
        ols_pc = fit_ols(y_tr, f_tr[:, :k])
        yhat_pc = float(predict_ols(ols_pc, f_te[:, :k])[0])

        # Benchmark: kitchen-sink OLS on all raw (standardised) predictors
        z_tr = tp.scaler.transform(x_tr)
        z_te = tp.scaler.transform(x_te)
        ols_ks = fit_ols(y_tr, z_tr)
        yhat_ks = float(predict_ols(ols_ks, z_te)[0])

        # Benchmark: historical mean
        yhat_mean = float(y_tr.mean())

        # Model 2: logistic regression on the same k components
        logit_pc = fit_logit(up_tr, f_tr[:, :k])
        p_pc = float(predict_logit(logit_pc, f_te[:, :k])[0])
        logit_ks = fit_logit(up_tr, z_tr)
        p_ks = float(predict_logit(logit_ks, z_te)[0])
        p_freq = float(up_tr.mean())

        # Variance forecast for the economic-value exercise: past realised excess returns
        rows.append({
            "target_quarter": q,
            "predictor_quarter": data.index[i],
            "y": float(data["y"].iloc[i]),
            "y_up": int(data["y_up"].iloc[i]),
            "rf_next": float(data["rf_next"].iloc[i]),
            "n_train": int(train_mask.sum()),
            "k": k,
            "yhat_pca_ols": yhat_pc,
            "yhat_kitchen_ols": yhat_ks,
            "yhat_hist_mean": yhat_mean,
            "p_pca_logit": p_pc,
            "p_kitchen_logit": p_ks,
            "p_hist_freq": p_freq,
            "p_always_up": 1.0,
        })
        klog.append({"target_quarter": q, "k": k,
                     "cum_var_k": float(np.cumsum(tp.pca.explained_variance_ratio_)[k - 1])})

    if not rows:
        raise ValueError("No forecast quarters in the requested out-of-sample period")
    fc = pd.DataFrame(rows).set_index("target_quarter")
    return fc, pd.DataFrame(klog).set_index("target_quarter")
