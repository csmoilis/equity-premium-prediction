from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.p03_features import PREDICTORS, build_dataset
from pipeline.p07_models import bai_ng_table
from pipeline.p08_evaluation import ct_truncate, mse_f_stat
from pipeline import p09_pca_pcr as step5_mod


def _load_step5_module():
    return step5_mod


def test_full_sample_pca_properties(raw):
    mod = _load_step5_module()
    ds = build_dataset(raw, start="1947Q1")
    pca_info = mod.fit_full_sample_pca(ds[PREDICTORS], variance_threshold=0.80)

    # Explained variance sums to 1 and retained k achieves threshold
    vt = pca_info["variance_table"]
    assert np.isclose(vt["explained_variance_ratio"].sum(), 1.0)
    k = pca_info["k_var"]
    assert vt["cumulative_variance_ratio"].iloc[k - 1] >= 0.80 - 1e-12

    # PCs are mutually orthogonal
    pc_corr = pca_info["pcs"].corr().to_numpy(dtype=float)
    assert np.allclose(pc_corr, np.eye(len(PREDICTORS)), atol=1e-10)

    # Auxiliary R^2 equals squared predictor-to-PC correlations and communality <= 1
    aux = pca_info["auxiliary_r2"]
    corr_x_pc = pca_info["corr_x_pc"]
    assert np.allclose(aux["r2_PC1"], corr_x_pc["PC1"] ** 2)
    comm_col = f"communality_PC1_to_PC{k}"
    assert (aux[comm_col] >= 0.0).all() and (aux[comm_col] <= 1.0 + 1e-10).all()

    # Bai-Ng table spans k = 0..len(PREDICTORS)
    bn_tab = bai_ng_table(pca_info["z"].to_numpy(dtype=float))
    assert list(bn_tab.index) == list(range(len(PREDICTORS) + 1))


def test_insample_pcr_diagnostics_and_bootstrap(raw):
    mod = _load_step5_module()
    ds = build_dataset(raw, start="1947Q1")
    pca_info = mod.fit_full_sample_pca(ds[PREDICTORS], variance_threshold=0.80)
    insample = mod.fit_insample_pcr_and_diagnostics(
        ds["y"], ds[PREDICTORS], pca_info, n_boot=100, seed=7
    )

    # All PC VIFs must be exactly 1.0
    assert np.allclose(insample["vif_pc"]["VIF_pca_components"], 1.0, atol=1e-8)

    # Diagnostic tests include Breusch-Pagan, White, BG, JB, RESET, NW F, and Quadratic F
    diag_idx = set(insample["diagnostics"].index)
    for name in (
        "Breusch-Pagan heteroscedasticity (LM)",
        "White heteroscedasticity (LM)",
        "Jarque-Bera normality",
        "RESET linearity (F, powers 2-3)",
        "Quadratic terms joint F-test",
    ):
        assert name in diag_idx

    # Bootstrap p-values are valid probabilities in (0, 1]
    boot_p = insample["pcr_coefs"].loc[pca_info["retained_pcs"], "boot_p_two_sided"]
    assert ((boot_p > 0.0) & (boot_p <= 1.0)).all()

    # Implied predictor weights match V_m @ gamma_m
    retained = pca_info["retained_pcs"]
    expected_implied = (
        pca_info["loadings"][retained].to_numpy(dtype=float)
        @ insample["pcr_coefs"].loc[retained, "coef"].to_numpy(dtype=float)
    )
    actual_implied = insample["implied_effects"].loc[PREDICTORS, "implied_pcr_coef"].to_numpy(dtype=float)
    assert np.allclose(actual_implied, expected_implied)


def test_recursive_oos_no_lookahead_and_ct_truncation(raw):
    mod = _load_step5_module()
    ds = build_dataset(raw, start="1947Q1")
    fc1, _, metrics = mod.run_recursive_oos_pcr(ds, PREDICTORS, oos_start="1960Q1")

    # CT truncated predictions must be >= 0
    assert (fc1["yhat_pcr_ct"] >= 0.0).all()
    assert np.allclose(fc1["yhat_pcr_ct"], ct_truncate(fc1["yhat_pcr"]))

    # MSE-F matches closed-form formula
    expected_mse_f = mse_f_stat(fc1["y"], fc1["yhat_hist_mean"], fc1["yhat_pcr"])
    assert np.isclose(metrics.loc["pcr_full_pca", "mse_f_stat"], expected_mse_f)

    # Perturbing data from 1968Q1 onward must not alter earlier forecasts
    cut = pd.Period("1968Q1", freq="Q")
    ds2 = ds.copy()
    mask = ds2["target_quarter"] >= cut
    rng = np.random.default_rng(99)
    ds2.loc[mask, PREDICTORS] = ds2.loc[mask, PREDICTORS] + rng.normal(0, 4, (mask.sum(), len(PREDICTORS)))
    ds2.loc[mask, "y"] = ds2.loc[mask, "y"] * -2.5
    fc2, _, _ = mod.run_recursive_oos_pcr(ds2, PREDICTORS, oos_start="1960Q1")

    cols = ["yhat_pcr", "yhat_pcr_ct", "yhat_multivariate_ols", "yhat_hist_mean"]
    pd.testing.assert_frame_equal(fc1.loc[fc1.index < cut, cols], fc2.loc[fc2.index < cut, cols])


def test_run_step5_writes_all_outputs(raw, tmp_path):
    mod = _load_step5_module()
    res = mod.run_step5_pca_pcr(
        raw=raw,
        start="1947Q1",
        oos_start="1960Q1",
        bootstrap_reps=50,
        out_dir=tmp_path,
    )
    assert res["metadata"]["excluded_predictors"] == ["dp"]
    assert "dp" not in res["metadata"]["predictors"]
    assert len(res["metadata"]["predictors"]) == 15
    assert "dp" not in res["pca"]["loadings"].index
    assert "dp" not in res["insample"]["ols_coefs"].index
    expected_files = [
        "R-T01_pca_eigenvalues_variance.csv",
        "R-T02_pca_bai_ng_criteria.csv",
        "R-T03_pca_loadings.csv",
        "R-T04_pca_predictor_correlations.csv",
        "R-T05_pca_auxiliary_r2.csv",
        "R-T06_vif_raw_predictors.csv",
        "R-T07_vif_pca_components.csv",
        "R-T08_pcr_insample_fit_summary.csv",
        "R-T09_pcr_insample_coefficients.csv",
        "R-T10_multivariate_ols_coefficients.csv",
        "R-T11_pcr_diagnostics.csv",
        "R-T12_pcr_implied_predictor_effects.csv",
        "R-T13_pcr_oos_metrics.csv",
        "R-T14_pcr_oos_forecasts.csv",
        "R-T15_pcr_k_by_window.csv",
        "R-T16_pcr_economic_value.csv",
        "R-T17_pcr_economic_weights.csv",
        "R-J01_pca_pcr_summary.json",
        "R-F01_scree_plot.png",
        "R-F02_pca_loadings_heatmap.png",
        "R-F03_pcr_residual_diagnostics.png",
        "R-F04_pcr_oos_cssed.png",
        "R-F05_pcr_economic_weights.png",
    ]
    for fname in expected_files:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty: {fname}"
