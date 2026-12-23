"""p02: Loading and cleaning Amit Goyal's PredictorData (Quarterly sheet, all 21 raw columns)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_COLUMNS = [
    "yyyyq", "Index", "D12", "E12", "b/m", "tbl", "AAA", "BAA", "lty", "ntis",
    "Rfree", "infl", "svar", "ik", "CRSP_SPvw",
]

OPTIONAL_COLUMNS = [
    "cay", "ltr", "corpr", "csp", "CRSP_SPvwx", "D3", "E3",
]


def _to_numeric(s: pd.Series) -> pd.Series:
    """Convert a column to float, stripping thousands separators such as '1,234.5'."""
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def yyyyq_to_period(yyyyq: pd.Series) -> pd.PeriodIndex:
    """Convert Goyal's yyyyq code (e.g. 19471 = 1947Q1) to a quarterly PeriodIndex."""
    codes = pd.to_numeric(yyyyq, errors="coerce").astype("Int64")
    year = codes // 10
    quarter = codes % 10
    if not quarter.dropna().between(1, 4).all():
        raise ValueError("yyyyq codes must end in a quarter between 1 and 4")
    return pd.PeriodIndex([pd.Period(year=int(y), quarter=int(q), freq="Q")
                           for y, q in zip(year, quarter)], freq="Q")


def load_quarterly(path: str | Path, sheet: str = "Quarterly") -> pd.DataFrame:
    """Read the quarterly sheet and return a DataFrame indexed by quarter."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python pipeline/p01_download_data.py` first."
        )
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {sheet}: {missing}")
    keep_cols = RAW_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df.columns]
    df = df[keep_cols].copy()
    for c in keep_cols:
        df[c] = _to_numeric(df[c])
    df = df.dropna(subset=["yyyyq"])
    df.index = yyyyq_to_period(df["yyyyq"])
    df.index.name = "quarter"
    df = df.drop(columns=["yyyyq"]).sort_index()
    if df.index.has_duplicates:
        raise ValueError("Duplicate quarters in the data")
    return df
