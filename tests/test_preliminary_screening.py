from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.p03_features import ALL_GWZ_PREDICTORS, EXTENDED_PREDICTORS
from pipeline.p04_diagnostics import acf_table, descriptive_stats_table
from pipeline import p06_preliminary_screening as screening_mod


def _load_screening_module():
    return screening_mod


def test_descriptive_stats_table_columns_and_values():
    df = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0, 10.0],
        "b": [-2.0, -1.0, 0.0, 1.0, 2.0],
    })
    tab = descriptive_stats_table(df)
    expected_cols = [
        "n", "mean", "median", "std", "min", "p25", "p75", "max", "skewness", "excess_kurtosis",
    ]
    assert list(tab.columns) == expected_cols
    assert tab.loc["a", "n"] == 5
    assert np.isclose(tab.loc["a", "mean"], 4.0)
    assert np.isclose(tab.loc["a", "median"], 3.0)
    assert tab.loc["a", "skewness"] > 0
    assert np.isclose(tab.loc["b", "skewness"], 0.0)


def test_acf_table_shape_and_bounds(raw):
    tab = acf_table(raw[["Index", "tbl", "CRSP_SPvw"]], nlags=8)
    assert list(tab.index) == ["Index", "tbl", "CRSP_SPvw"]
    lag_cols = [f"lag_{k}" for k in range(1, 9)]
    assert all(c in tab.columns for c in lag_cols)
    vals = tab[lag_cols].to_numpy(dtype=float)
    assert np.all(np.isfinite(vals))
    assert np.all((vals >= -1.0) & (vals <= 1.0))
    # Synthetic Index is a random walk so lag-1 autocorrelation must be high
    assert tab.loc["Index", "lag_1"] > 0.85


def test_run_preliminary_screening_writes_all_outputs(raw, tmp_path):
    mod = _load_screening_module()
    res = mod.run_preliminary_screening(raw, start="1947Q1", publication_lag=1, out_dir=tmp_path, acf_lags=8)

    expected_vars = ["Index_level", "y"] + ALL_GWZ_PREDICTORS
    assert list(res["descriptive"].index) == expected_vars
    assert set(expected_vars).issubset(set(res["stationarity"].index))
    assert list(res["acf"].index) == expected_vars
    assert list(res["correlation"].columns) == EXTENDED_PREDICTORS

    expected_files = [
        "descriptive_statistics.csv",
        "stationarity_and_persistence.csv",
        "acf_values.csv",
        "correlation_matrix.csv",
        "high_correlation_pairs.csv",
        "time_series_plots.png",
        "acf_plots.png",
        "correlation_matrix.png",
    ]
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty output: {fname}"
