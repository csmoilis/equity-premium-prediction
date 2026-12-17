"""Run the equity premium prediction MVP end to end.

Usage: python run_mvp.py [--config config.yaml] [--data path/to/PredictorData.xlsx]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from eqprem.data import load_quarterly  # noqa: E402
from eqprem.features import PREDICTORS, build_dataset, log_excess_return  # noqa: E402
from eqprem.models import TrainOnlyPCA, bai_ng_k, choose_k_variance, oos_forecasts  # noqa: E402
from eqprem.evaluation import (  # noqa: E402
    classification_metrics, economic_value, regression_metrics, variance_forecast,
)
from eqprem import diagnostics as dg  # noqa: E402
from eqprem import plots  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--start", default=None,
                    help="first predictor quarter, e.g. 1927Q1 (overrides data.start)")
    ap.add_argument("--train-end", default=None,
                    help="last target quarter of the initial training sample, e.g. 1979Q4 "
                         "(overrides sample.train_end; forecasts start the next quarter)")
    ap.add_argument("--oos-start", default=None,
                    help="first forecast (target) quarter (overrides sample.oos_start)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.start:
        cfg["data"]["start"] = args.start
    if args.train_end:
        cfg["sample"]["train_end"] = args.train_end
        if not args.oos_start:
            cfg["sample"]["oos_start"] = str(pd.Period(args.train_end, freq="Q") + 1)
    if args.oos_start:
        cfg["sample"]["oos_start"] = args.oos_start
    data_path = Path(args.data or cfg["data"]["path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    out = Path(args.out or cfg["output"]["dir"])
    if not out.is_absolute():
        out = ROOT / out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    T, F = out / "tables", out / "figures"

    # ---------------- Data ----------------
    raw = load_quarterly(data_path, cfg["data"]["sheet"])
    ds = build_dataset(raw, cfg["data"]["start"], cfg["data"]["publication_lag"])
    ds.to_csv(T / "dataset.csv")
    desc = ds[PREDICTORS + ["y"]].describe().T
    desc.to_csv(T / "descriptive_statistics.csv")
    print(f"Sample: predictor quarters {ds.index.min()} to {ds.index.max()} "
          f"(targets {ds['target_quarter'].min()} to {ds['target_quarter'].max()}), n = {len(ds)}")

    # ---------------- Out-of-sample forecasts ----------------
    s, p = cfg["sample"], cfg["pca"]
    fc, klog = oos_forecasts(
        ds, PREDICTORS, s["oos_start"], s["window"], s["rolling_quarters"],
        p["k_method"], p["variance_threshold"], p["bai_ng_criterion"],
    )
    fc.to_csv(T / "oos_forecasts.csv")
    klog.to_csv(T / "k_by_window.csv")

    reg = regression_metrics(fc, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    })
    reg.to_csv(T / "oos_regression_metrics.csv")

    clf = classification_metrics(fc, {
        "pca_logit": "p_pca_logit",
        "kitchen_sink_logit": "p_kitchen_logit",
        "historical_frequency": "p_hist_freq",
        "always_up": "p_always_up",
    })
    clf.to_csv(T / "oos_logit_metrics.csv")

    # Rolling-window robustness for the regression models
    fc_roll, _ = oos_forecasts(
        ds, PREDICTORS, s["oos_start"], "rolling", s["rolling_quarters"],
        p["k_method"], p["variance_threshold"], p["bai_ng_criterion"],
    )
    reg_roll = regression_metrics(fc_roll, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    })
    reg_roll.to_csv(T / "oos_regression_metrics_rolling.csv")

    # Bai & Ng k option for comparison
    fc_bn, klog_bn = oos_forecasts(
        ds, PREDICTORS, s["oos_start"], s["window"], s["rolling_quarters"],
        "bai_ng", p["variance_threshold"], p["bai_ng_criterion"],
    )
    reg_bn = regression_metrics(fc_bn, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    })
    reg_bn.to_csv(T / "oos_regression_metrics_bai_ng_k.csv")

    # ---------------- Economic value ----------------
    e = cfg["economic"]
    ler_realised = log_excess_return(raw)
    var_fc = variance_forecast(ler_realised, fc.index, e["variance_window"])
    econ, weights = economic_value(fc, var_fc, {
        "historical_mean": "yhat_hist_mean",
        "pca_ols": "yhat_pca_ols",
        "kitchen_sink_ols": "yhat_kitchen_ols",
    }, e["gamma"], e["weight_min"], e["weight_max"])
    econ.to_csv(T / "economic_value.csv")
    weights.to_csv(T / "economic_weights.csv")

    # ---------------- Full-sample PCA and diagnostics ----------------
    x = ds[PREDICTORS]
    tp = TrainOnlyPCA().fit(x.to_numpy(float))
    ratio = tp.pca.explained_variance_ratio_
    k_full = choose_k_variance(ratio, p["variance_threshold"])
    z = tp.scaler.transform(x.to_numpy(float))
    bn = {c: bai_ng_k(z, c) for c in ("IC1", "IC2", "IC3")}
    pcs = pd.DataFrame(tp.transform(x.to_numpy(float)), index=ds.index,
                       columns=[f"PC{i+1}" for i in range(len(PREDICTORS))])
    loadings = pd.DataFrame(tp.pca.components_.T, index=PREDICTORS, columns=pcs.columns)
    var_tab = pd.DataFrame({"explained_variance_ratio": ratio,
                            "cumulative": np.cumsum(ratio)}, index=pcs.columns)
    var_tab.to_csv(T / "pca_explained_variance.csv")
    loadings.to_csv(T / "pca_loadings.csv")

    x.corr().to_csv(T / "predictor_correlation.csv")
    dg.vif_table(x).to_csv(T / "vif_raw_predictors.csv")
    dg.vif_table(pcs.iloc[:, :k_full]).to_csv(T / "vif_pca_components.csv")
    dg.ar1_table(x, ds["y"]).to_csv(T / "predictor_ar1.csv")
    dg.adf_table(x).to_csv(T / "predictor_adf.csv")

    m = cfg["models"]
    c_pc, t_pc = dg.regression_diagnostics(ds["y"], pcs.iloc[:, :k_full], m["bg_lags"], m["hac_lags"])
    c_ks, t_ks = dg.regression_diagnostics(ds["y"], x, m["bg_lags"], m["hac_lags"])
    c_pc.to_csv(T / "insample_pca_ols_coefficients.csv")
    c_ks.to_csv(T / "insample_kitchen_ols_coefficients.csv")
    tests = pd.concat({"pca_ols": t_pc, "kitchen_sink_ols": t_ks}, axis=1)
    tests.to_csv(T / "insample_diagnostics.csv")
    fit_stats = pd.DataFrame({
        "pca_ols": {k: t_pc.attrs[k] for k in ("r2", "adj_r2", "n")},
        "kitchen_sink_ols": {k: t_ks.attrs[k] for k in ("r2", "adj_r2", "n")},
    })

    l_pc, li_pc = dg.logit_summary(ds["y_up"], pcs.iloc[:, :k_full])
    l_ks, li_ks = dg.logit_summary(ds["y_up"], x)
    l_pc.to_csv(T / "insample_pca_logit_coefficients.csv")
    l_ks.to_csv(T / "insample_kitchen_logit_coefficients.csv")
    logit_info = pd.DataFrame({"pca_logit": li_pc, "kitchen_sink_logit": li_ks})
    logit_info.to_csv(T / "insample_logit_fit.csv")

    # ---------------- Figures ----------------
    plots.plot_cssed(fc, F / "cssed.png")
    plots.plot_scree(ratio, k_full, F / "scree_plot.png")
    plots.plot_weights(weights, F / "economic_weights.png")
    plots.plot_forecasts(fc, F / "oos_forecasts.png")

    # ---------------- Console summary ----------------
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"\nOOS period: {fc.index.min()} to {fc.index.max()} ({len(fc)} forecasts), window = {s['window']}")
    print(f"k (method={p['k_method']}): median {klog['k'].median():.0f}, range {klog['k'].min()}-{klog['k'].max()}")
    print(f"Full-sample k by 80% variance: {k_full}; Bai-Ng: {bn}")
    print("\nOut-of-sample regression metrics (expanding):\n", reg)
    print(f"\nRolling window ({s['rolling_quarters']} quarters):\n", reg_roll)
    print(f"\nBai-Ng {p['bai_ng_criterion']} k (median {klog_bn['k'].median():.0f}):\n", reg_bn)
    print("\nOut-of-sample logit metrics:\n", clf)
    print("\nEconomic value:\n", econ)
    print("\nIn-sample fit:\n", fit_stats)
    print("\nDiagnostics:\n", tests)
    print("\nPCA-OLS coefficients (full sample):\n", c_pc)
    print("\nKitchen-sink coefficients (full sample):\n", c_ks)
    print("\nVIF raw predictors:\n", dg.vif_table(x))
    print("\nAR(1) of predictors:\n", dg.ar1_table(x, ds["y"]))
    print("\nADF:\n", dg.adf_table(x))
    print("\nLogit in-sample fit:\n", logit_info)
    print("\nPCA loadings:\n", loadings.iloc[:, :k_full])
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
