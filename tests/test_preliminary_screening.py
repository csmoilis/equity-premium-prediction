from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.p03_features import ALL_GWZ_PREDICTORS, EXTENDED_PREDICTORS
from pipeline.p04_diagnostics import acf_table, descriptive_stats_table, run_model_diagnostics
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
        "P-T01_descriptive_statistics.csv",
        "P-T02_stationarity_and_persistence.csv",
        "P-T03_acf_values.csv",
        "P-T04_correlation_matrix.csv",
        "P-T05_high_correlation_pairs.csv",
        "P-F01_time_series_plots.png",
        "P-F02_acf_plots.png",
        "P-F03_correlation_matrix.png",
        "P-F04_stationarity_and_stambaugh_map.png",
        "preliminary_report.html",
    ]
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty output: {fname}"


def test_run_model_diagnostics_writes_coded_outputs_and_html(raw, tmp_path):
    res = run_model_diagnostics(raw, start="1947Q1", publication_lag=1, bootstrap_reps=50, out_dir=tmp_path)
    assert "diagnostics" in res
    assert "Overall F-test (White HC0 robust Wald)" in res["diagnostics"].index
    expected_files = [
        "D-T01_vif_raw_predictors.csv",
        "D-T02_vif_pca_components.csv",
        "D-T03_diagnostic_tests_summary.csv",
        "D-T04_pcr_coefficients_robust_se.csv",
        "D-T05_ols_coefficients_robust_se.csv",
        "D-T06_stambaugh_persistence_and_adf.csv",
        "D-T07_quadratic_linearity_comparison.csv",
        "D-F01_vif_comparison.png",
        "D-F02_residual_diagnostics_pcr.png",
        "D-F03_residual_diagnostics_ols.png",
        "D-F04_se_and_bootstrap_comparison.png",
        "D-F05_diagnostic_pvalues_dashboard.png",
        "diagnostics_report.html",
    ]
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty diagnostic output: {fname}"
