"""Predictor construction and alignment of predictors at t with returns in t+1."""
from __future__ import annotations

import numpy as np
import pandas as pd

PREDICTORS = [
    "dp",    # log dividend-price ratio
    "ep",    # log earnings-price ratio (E12 lagged one extra quarter)
    "bm",    # book-to-market
    "tbl",   # 3-month T-bill rate
    "tms",   # term spread = lty - tbl
    "dfy",   # default spread = BAA - AAA
    "ntis",  # net equity issuance
    "svar",  # stock variance
    "infl",  # inflation (lagged one extra quarter)
    "ik",    # investment-to-capital ratio
]


def log_excess_return(df: pd.DataFrame) -> pd.Series:
    """Quarterly log excess market return: log(1 + CRSP_SPvw) - log(1 + Rfree)."""
    return np.log1p(df["CRSP_SPvw"]) - np.log1p(df["Rfree"])


def build_predictors(df: pd.DataFrame, publication_lag: int = 1) -> pd.DataFrame:
    """Predictors dated at the end of quarter t.

    E12 and inflation are shifted by `publication_lag` extra quarters because they
    are published with a delay, so row t only uses values public before t+1 starts.
    """
    x = pd.DataFrame(index=df.index)
    x["dp"] = np.log(df["D12"]) - np.log(df["Index"])
    x["ep"] = np.log(df["E12"].shift(publication_lag)) - np.log(df["Index"].shift(publication_lag))
    x["bm"] = df["b/m"]
    x["tbl"] = df["tbl"]
    x["tms"] = df["lty"] - df["tbl"]
    x["dfy"] = df["BAA"] - df["AAA"]
    x["ntis"] = df["ntis"]
    x["svar"] = df["svar"]
    x["infl"] = df["infl"].shift(publication_lag)
    x["ik"] = df["ik"]
    return x[PREDICTORS]


def build_dataset(df: pd.DataFrame, start: str = "1947Q1",
                 publication_lag: int = 1) -> pd.DataFrame:
    """One row per predictor quarter t with the target realised in quarter t+1.

    Columns: predictor_quarter (index), target_quarter, the predictors, y (next-quarter
    log excess return), y_up (1 if y > 0), rf_next and mkt_next (simple returns in t+1).
    The last quarter is dropped because its t+1 return is unknown.
    """
    x = build_predictors(df, publication_lag)
    ler = log_excess_return(df)

    out = x.copy()
    out["y"] = ler.shift(-1)
    out["rf_next"] = df["Rfree"].shift(-1)
    out["mkt_next"] = df["CRSP_SPvw"].shift(-1)
    out["target_quarter"] = out.index + 1

    out = out[out.index >= pd.Period(start, freq="Q")]
    out = out.dropna(subset=PREDICTORS + ["y"])
    out["y_up"] = (out["y"] > 0).astype(int)
    out.index.name = "predictor_quarter"
    return out


def market_total_return(df: pd.DataFrame, proxy_before_crsp: bool = False) -> pd.Series:
    """Quarterly simple market return including dividends.

    CRSP_SPvw is used where available (from 1926Q1). With `proxy_before_crsp=True`,
    earlier quarters use an S&P Index based total return,
    (Index_t + D12_t / 4) / Index_{t-1} - 1, which tracks CRSP_SPvw closely after 1926
    (correlation > 0.999).
    """
    ret = df["CRSP_SPvw"].copy()
    if proxy_before_crsp:
        proxy = (df["Index"] + df["D12"] / 4.0) / df["Index"].shift(1) - 1.0
        ret = ret.fillna(proxy)
    return ret


def available_predictors(df: pd.DataFrame, start: str = "1947Q1",
                         publication_lag: int = 1,
                         candidates: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Split predictors into those complete from `start` to the end and those missing early.

    A predictor is kept only if it has no missing value in any predictor quarter from
    `start` up to the last quarter with a known next-quarter return.
    """
    candidates = list(PREDICTORS if candidates is None else candidates)
    x = build_predictors(df, publication_lag)
    start_p = pd.Period(start, freq="Q")
    # Leading gaps caused only by the publication lag (at most `publication_lag`
    # quarters) do not disqualify a predictor; those first rows are dropped instead.
    kept = []
    for c in candidates:
        first = x[c].first_valid_index()
        if first is not None and first <= start_p + publication_lag and x.loc[x.index >= first, c].notna().all():
            kept.append(c)
    dropped = [c for c in candidates if c not in kept]
    return kept, dropped


def build_dataset_available(df: pd.DataFrame, start: str = "1947Q1",
                            publication_lag: int = 1,
                            proxy_before_crsp: bool = False) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Dataset for a given sample start using the predictors complete from that start.

    Returns (dataset, predictors_used, predictors_dropped).
    """
    kept, dropped = available_predictors(df, start, publication_lag)
    x = build_predictors(df, publication_lag)
    mret = market_total_return(df, proxy_before_crsp)
    ler = np.log1p(mret) - np.log1p(df["Rfree"])

    out = x.copy()
    out["y"] = ler.shift(-1)
    out["rf_next"] = df["Rfree"].shift(-1)
    out["mkt_next"] = mret.shift(-1)
    out["target_quarter"] = out.index + 1
    out = out[out.index >= pd.Period(start, freq="Q")]
    out = out.dropna(subset=kept + ["y"])
    out["y_up"] = (out["y"] > 0).astype(int)
    out.index.name = "predictor_quarter"
    return out, kept, dropped
