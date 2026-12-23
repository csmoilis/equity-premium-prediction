import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_synthetic_raw(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """SYNTHETIC Goyal-like quarterly data for tests only (not real market data)."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1945Q1", periods=n, freq="Q")
    index = 15 * np.exp(np.cumsum(rng.normal(0.015, 0.07, n)))
    df = pd.DataFrame({
        "Index": index,
        "D12": index * np.exp(rng.normal(-3.1, 0.2, n)),
        "E12": index * np.exp(rng.normal(-2.7, 0.25, n)),
        "b/m": rng.uniform(0.3, 0.9, n),
        "tbl": rng.uniform(0.0, 0.04, n),
        "AAA": rng.uniform(0.03, 0.08, n),
        "lty": rng.uniform(0.02, 0.06, n),
        "ntis": rng.normal(0.02, 0.01, n),
        "Rfree": rng.uniform(0.0, 0.015, n),
        "infl": rng.normal(0.01, 0.01, n),
        "svar": rng.uniform(0.001, 0.02, n),
        "ik": rng.uniform(0.03, 0.04, n),
        "ltr": rng.normal(0.015, 0.04, n),
        "corpr": rng.normal(0.017, 0.045, n),
        "cay": rng.normal(0.0, 0.015, n),
        "csp": rng.normal(0.0, 0.01, n),
        "CRSP_SPvw": rng.normal(0.02, 0.08, n),
    }, index=idx)
    df["BAA"] = df["AAA"] + rng.uniform(0.005, 0.02, n)
    df.index.name = "quarter"
    return df


@pytest.fixture
def raw():
    return make_synthetic_raw()
