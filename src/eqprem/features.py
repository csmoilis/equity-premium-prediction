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
