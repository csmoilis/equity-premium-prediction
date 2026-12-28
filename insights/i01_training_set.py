"""i01: Choose the training start date on a validation period, keeping 2005–2025 as an untouched test.

Three-way split (all forecasts use recursive expanding windows, re-fitting scaler, PCA, m and
PCR/OLS slopes at every forecast quarter q on rows with target_quarter < q):

    Training   : sample start -> quarter before each forecast
    Validation : target quarters 1985Q1–2004Q4 (80 quarters), split into two folds
                   Fold A 1985Q1–1994Q4, Fold B 1995Q1–2004Q4
    Test       : target quarters 2005Q1–2025Q4 (84 quarters), reported only

Selection rule (validation data only):
    Test rows (target_quarter >= test start) are deleted from the dataset before any validation
    forecast is produced. The start date with the highest mean PCR R²_OS across the two
    validation folds is selected. A start date is only eligible if the first validation forecast
    has at least `min_train` training quarters (default 40) and more quarters than predictors.

Test R²_OS (2005Q1–2025Q4) is then reported for every start date, but it plays no role in
the choice. In-sample R² is computed on the pre-test sample (sample start -> 2004Q4 targets),
so the test period never enters any number used for selection.

Usage:
    python insights/i01_training_set.py
    python insights/i01_training_set.py --starts 1947 1960 1970 1980 1990
    python insights/i01_training_set.py --val-start 1985Q1 --val-split 1995Q1 --test-start 2005Q1
    python insights/i01_training_set.py --predictor-set base

Outputs (in files/insights/):
    - i01_training_set_r2.csv   (in-sample, validation per fold, test R²_OS, ranks, selected flag)
    - i01_training_set_r2.png   (in-sample R², validation R²_OS with folds, test R²_OS)
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import yaml  # noqa: E402
from statsmodels.tools.sm_exceptions import SingularMatrixWarning, ValueWarning  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.p02_data_loader import load_quarterly  # noqa: E402
from pipeline.p03_features import (  # noqa: E402
    EXTENDED_PREDICTORS,
    PREDICTORS,
    available_predictors,
    build_dataset,
    build_predictors,
    log_excess_return,
)
from pipeline.p04_diagnostics import nw_lags  # noqa: E402
from pipeline.p07_models import TrainOnlyPCA, choose_k_variance  # noqa: E402
from pipeline.p08_evaluation import clark_west, oos_r2  # noqa: E402
from pipeline.p09_pca_pcr import run_recursive_oos_pcr  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
warnings.filterwarnings("ignore", category=SingularMatrixWarning)
warnings.filterwarnings("ignore", category=ValueWarning)

DEFAULT_START_YEARS = [1947, 1960, 1970, 1980, 1990]
DEFAULT_VAL_START = "1985Q1"
DEFAULT_VAL_SPLIT = "1995Q1"   # first target quarter of validation fold B
DEFAULT_TEST_START = "2005Q1"
DEFAULT_MIN_TRAIN = 40
DEFAULT_OUT_DIR = ROOT / "files" / "insights"

OOS_MODELS = {"pcr": "yhat_pcr", "pcr_ct": "yhat_pcr_ct", "ols": "yhat_multivariate_ols"}


def _normalize_start_quarter(token: str | int) -> str:
    s = str(token).strip().upper()
    return f"{s}Q1" if "Q" not in s else s


def build_panel(
    raw: pd.DataFrame,
    start_q: str,
    publication_lag: int = 1,
    predictor_set: str = "extended",
) -> tuple[pd.DataFrame, list[str]]:
    """Aligned t -> t+1 dataset from `start_q` to the last available quarter."""
    if predictor_set == "extended":
        ds = build_dataset(raw, start=start_q, publication_lag=publication_lag, extended=True)
        return ds, list(EXTENDED_PREDICTORS)
    if predictor_set == "base":
        ds = build_dataset(raw, start=start_q, publication_lag=publication_lag, extended=False)
        return ds, list(PREDICTORS)
    if predictor_set == "available":
        kept, _ = available_predictors(
            raw, start=start_q, publication_lag=publication_lag, candidates=EXTENDED_PREDICTORS
        )
        x_all = build_predictors(raw, publication_lag=publication_lag, extended=True)
        ler = log_excess_return(raw)
        ds = x_all[kept].copy()
        ds["y"] = ler.shift(-1)
        ds["rf_next"] = raw["Rfree"].shift(-1)
        ds["mkt_next"] = raw["CRSP_SPvw"].shift(-1)
        ds["target_quarter"] = ds.index + 1
        ds = ds[ds.index >= pd.Period(start_q, freq="Q")].dropna(subset=kept + ["y"])
        ds["y_up"] = (ds["y"] > 0).astype(int)
        ds.index.name = "predictor_quarter"
        return ds, kept
    raise ValueError(f"Unknown predictor_set: {predictor_set}")


def insample_fit(ds: pd.DataFrame, pred_cols: list[str], variance_threshold: float = 0.80) -> dict:
    """In-sample PCR (80% variance PCs) and multivariate OLS on `ds` with Newey–West F-tests."""
    x = ds[pred_cols]
    y = ds["y"].astype(float)

    tp = TrainOnlyPCA().fit(x.to_numpy(dtype=float))
    z = pd.DataFrame(tp.scaler.transform(x.to_numpy(dtype=float)), index=x.index, columns=pred_cols)
    pcs_all = tp.transform(x.to_numpy(dtype=float))
    ratio = np.asarray(tp.pca.explained_variance_ratio_, dtype=float)
    m = choose_k_variance(ratio, variance_threshold)
    pcs_m = pd.DataFrame(pcs_all[:, :m], index=x.index, columns=[f"PC{i + 1}" for i in range(m)])

    lags = nw_lags(len(y))
    X_pcr = sm.add_constant(pcs_m, has_constant="add")
    X_ols = sm.add_constant(z, has_constant="add")
    pcr_fit = sm.OLS(y, X_pcr).fit()
    pcr_hac = sm.OLS(y, X_pcr).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ols_fit = sm.OLS(y, X_ols).fit()
    ols_hac = sm.OLS(y, X_ols).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    return {
        "n": int(len(ds)),
        "pcr_m": int(m),
        "pca_cum_var": float(np.cumsum(ratio)[m - 1]),
        "pcr_r2": float(pcr_fit.rsquared),
        "pcr_adj_r2": float(pcr_fit.rsquared_adj),
        "pcr_aic": float(pcr_fit.aic),
        "pcr_bic": float(pcr_fit.bic),
        "pcr_nw_f_pvalue": float(pcr_hac.f_pvalue),
        "ols_r2": float(ols_fit.rsquared),
        "ols_adj_r2": float(ols_fit.rsquared_adj),
        "ols_aic": float(ols_fit.aic),
        "ols_bic": float(ols_fit.bic),
        "ols_nw_f_pvalue": float(ols_hac.f_pvalue),
    }


def oos_block_metrics(fc: pd.DataFrame, prefix: str) -> dict:
    """R²_OS vs. the prevailing historical mean (PCR, PCR-CT, OLS) and Clark–West p for PCR."""
    y = fc["y"].to_numpy(dtype=float)
    bench = fc["yhat_hist_mean"].to_numpy(dtype=float)
    out: dict = {f"{prefix}_n": int(len(fc))}
    for name, col in OOS_MODELS.items():
        out[f"{prefix}_r2_{name}"] = float(oos_r2(y, fc[col].to_numpy(dtype=float), bench))
    cw = clark_west(y, bench, fc["yhat_pcr"].to_numpy(dtype=float))
    out[f"{prefix}_cw_p_pcr"] = float(cw["cw_pvalue_one_sided"])
    return out


def _empty_block(prefix: str) -> dict:
    keys = [f"{prefix}_n"] + [f"{prefix}_r2_{n}" for n in OOS_MODELS] + [f"{prefix}_cw_p_pcr"]
    return {k: np.nan for k in keys}


def evaluate_training_period(
    raw: pd.DataFrame,
    start_q: str,
    publication_lag: int = 1,
    variance_threshold: float = 0.80,
    predictor_set: str = "extended",
    val_start: str = DEFAULT_VAL_START,
    val_split: str = DEFAULT_VAL_SPLIT,
    test_start: str = DEFAULT_TEST_START,
    min_train: int = DEFAULT_MIN_TRAIN,
) -> dict:
    """In-sample (pre-test), validation (two folds) and test metrics for one training start date."""
    ds, pred_cols = build_panel(raw, start_q, publication_lag, predictor_set)
    val_p = pd.Period(val_start, freq="Q")
    split_p = pd.Period(val_split, freq="Q")
    test_p = pd.Period(test_start, freq="Q")

    # Pre-test sample: the test period is physically removed before any selection metric
    pretest = ds[ds["target_quarter"] < test_p]

    row: dict = {
        "requested_start": start_q,
        "predictor_start": str(ds.index.min()),
        "n_predictors": int(len(pred_cols)),
        "pretest_target_end": str(pretest["target_quarter"].max()),
        "test_target_end": str(ds["target_quarter"].max()),
    }
    row.update({f"is_{k}": v for k, v in insample_fit(pretest, pred_cols, variance_threshold).items()})

    # --- Validation (selection data) ---
    n_train_first_val = int((pretest["target_quarter"] < val_p).sum())
    feasible = n_train_first_val >= max(min_train, len(pred_cols) + 2)
    row["n_train_first_val"] = n_train_first_val
    row["val_feasible"] = bool(feasible)

    if feasible:
        fc_val, k_val, _ = run_recursive_oos_pcr(
            pretest, pred_cols, oos_start=val_start, k_method="variance", variance_threshold=variance_threshold
        )
        tq = pd.PeriodIndex(fc_val.index, freq="Q")
        row.update(oos_block_metrics(fc_val, "val"))
        row.update(oos_block_metrics(fc_val[tq < split_p], "valA"))
        row.update(oos_block_metrics(fc_val[tq >= split_p], "valB"))
        row["val_m_median"] = float(k_val["k_full_pca"].median())
        row["val_score"] = 0.5 * (row["valA_r2_pcr"] + row["valB_r2_pcr"])
    else:
        for p in ("val", "valA", "valB"):
            row.update(_empty_block(p))
        row["val_m_median"] = np.nan
        row["val_score"] = np.nan

    # --- Test (reported only; training includes validation years) ---
    row["n_train_first_test"] = int((ds["target_quarter"] < test_p).sum())
    fc_test, k_test, _ = run_recursive_oos_pcr(
        ds, pred_cols, oos_start=test_start, k_method="variance", variance_threshold=variance_threshold
    )
    row.update(oos_block_metrics(fc_test, "test"))
    row["test_m_median"] = float(k_test["k_full_pca"].median())
    return row


def select_start(res: pd.DataFrame) -> pd.DataFrame:
    """Rank eligible start dates on the validation score and flag the selected one."""
    res = res.copy()
    for col, rank_col in (("val_score", "val_rank"), ("valA_r2_pcr", "valA_rank"), ("valB_r2_pcr", "valB_rank")):
        res[rank_col] = res[col].rank(ascending=False, method="min").astype("Int64")
    res["selected"] = False
    if res["val_feasible"].any():
        best = res.loc[res["val_feasible"], "val_score"].idxmax()
        res.loc[best, "selected"] = True
    return res


def plot_training_set_validation(
    df: pd.DataFrame,
    val_start: str,
    val_split: str,
    test_start: str,
    path: Path,
) -> None:
    """Three panels: pre-test in-sample R², validation R²_OS (folds) and test R²_OS (reported only)."""
    val_p = pd.Period(val_start, freq="Q")
    split_p = pd.Period(val_split, freq="Q")
    test_p = pd.Period(test_start, freq="Q")
    fold_a = f"{val_p}–{split_p - 1}"
    fold_b = f"{split_p}–{test_p - 1}"

    x = np.arange(len(df))
    labels = []
    for _, r in df.iterrows():
        lab = str(r["requested_start"])
        if r["requested_start"] != r["predictor_start"]:
            lab += f"\n(eff. {r['predictor_start']})"
        labels.append(lab)
    sel = df["selected"].to_numpy(dtype=bool)
    feas = df["val_feasible"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))

    # Panel 1: in-sample R² on the pre-test sample
    w = 0.38
    is_pcr = 100 * df["is_pcr_r2"].to_numpy(dtype=float)
    is_ols = 100 * df["is_ols_r2"].to_numpy(dtype=float)
    axes[0].bar(x - w / 2, is_pcr, w, color="#2c5aa0", label="PCR (80% var PCs)")
    axes[0].bar(x + w / 2, is_ols, w, color="#d95f02", label="Multivariate OLS")
    for i, (a, b) in enumerate(zip(is_pcr, is_ols)):
        axes[0].text(i - w / 2, a + 0.2, f"{a:.1f}%", ha="center", va="bottom", fontsize=8)
        axes[0].text(i + w / 2, b + 0.2, f"{b:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("In-sample R² (%)")
    axes[0].set_title(f"In-Sample R² (start → {test_p - 1}, test excluded)", fontsize=10.5)
    axes[0].set_ylim(0, max(is_pcr.max(), is_ols.max()) * 1.18)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")

    # Panel 2: validation R²_OS (selection)
    score = 100 * df["val_score"].to_numpy(dtype=float)
    va = 100 * df["valA_r2_pcr"].to_numpy(dtype=float)
    vb = 100 * df["valB_r2_pcr"].to_numpy(dtype=float)
    colors = ["#1b9e77" if s else "#4a89dc" for s in sel]
    axes[1].bar(x[feas], score[feas], 0.55, color=[c for c, f in zip(colors, feas) if f],
                label="PCR: mean of folds (selection score)")
    axes[1].scatter(x[feas], va[feas], marker="^", s=40, color="black", zorder=4, label=f"PCR fold A ({fold_a})")
    axes[1].scatter(x[feas], vb[feas], marker="s", s=34, color="dimgray", zorder=4, label=f"PCR fold B ({fold_b})")
    for i in x[feas]:
        v = score[i]
        axes[1].text(i + 0.30, v, f"{v:+.2f}%" + ("\n★ selected" if sel[i] else ""),
                     ha="left", va="center", fontsize=8.2, fontweight="bold" if sel[i] else "normal")
    for i in x[~feas]:
        axes[1].text(i, 0.3, f"not eligible\n(n_train = {int(df['n_train_first_val'].iloc[i])})",
                     ha="center", va="bottom", fontsize=8, color="gray")
    axes[1].axhline(0.0, color="black", lw=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Out-of-sample R² vs. historical mean (%)")
    axes[1].set_title(f"Validation R²_OS ({val_p}–{test_p - 1}) — used for selection", fontsize=10.5)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="lower left")

    # Panel 3: test R²_OS (reported only)
    t = 100 * df["test_r2_pcr"].to_numpy(dtype=float)
    tct = 100 * df["test_r2_pcr_ct"].to_numpy(dtype=float)
    tcolors = ["#1b9e77" if s else "#bdbdbd" for s in sel]
    axes[2].bar(x, t, 0.55, color=tcolors, edgecolor=["black" if s else "none" for s in sel], label="PCR (unrestricted)")
    axes[2].scatter(x, tct, marker="D", s=30, color="#111111", zorder=4, label="PCR (CT max(0, r̂))")
    for i, v in enumerate(t):
        axes[2].text(i + 0.30, v, f"{v:+.2f}%", ha="left", va="center", fontsize=8.2,
                     fontweight="bold" if sel[i] else "normal")
    axes[2].axhline(0.0, color="black", lw=0.9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_title(f"Test R²_OS ({test_p}–{df['test_target_end'].iloc[0]}) — reported only", fontsize=10.5)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=8.0, loc="lower left")

    # Common y-range for the two R²_OS panels
    vals = np.concatenate([score[feas], va[feas], vb[feas], t, tct, [0.0]])
    vals = vals[np.isfinite(vals)]
    lo, hi = vals.min(), vals.max()
    pad = 0.15 * (hi - lo if hi > lo else 1.0)
    for ax in (axes[1], axes[2]):
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(-0.6, len(df) - 0.1)

    fig.suptitle("V-F01: Training Start Date Chosen on Validation (Test 2005–2025 Kept Untouched)", fontsize=12, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_training_set_comparison(
    data_path: Path,
    sheet: str = "Quarterly",
    starts: list[str | int] | None = None,
    publication_lag: int = 1,
    variance_threshold: float = 0.80,
    predictor_set: str = "extended",
    val_start: str = DEFAULT_VAL_START,
    val_split: str = DEFAULT_VAL_SPLIT,
    test_start: str = DEFAULT_TEST_START,
    min_train: int = DEFAULT_MIN_TRAIN,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> pd.DataFrame:
    """Evaluate all start dates, select on validation, and save CSV + PNG in `out_dir`."""
    raw = load_quarterly(data_path, sheet)
    start_quarters = [_normalize_start_quarter(s) for s in (starts or DEFAULT_START_YEARS)]

    rows = [
        evaluate_training_period(
            raw=raw,
            start_q=sq,
            publication_lag=publication_lag,
            variance_threshold=variance_threshold,
            predictor_set=predictor_set,
            val_start=val_start,
            val_split=val_split,
            test_start=test_start,
            min_train=min_train,
        )
        for sq in start_quarters
    ]
    res = select_start(pd.DataFrame(rows))

    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "V-T01_training_set_r2.csv", index=False)
    plot_training_set_validation(res, val_start, val_split, test_start, out_dir / "V-F01_training_set_r2.png")
    return res


def main() -> pd.DataFrame:
    ap = argparse.ArgumentParser(
        description="i01: Choose the training start date on validation (1985–2004); test 2005–2025 reported only."
    )
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    ap.add_argument("--data", default=None, help="Override path to PredictorData2025.xlsx")
    ap.add_argument("--starts", nargs="+", default=[str(y) for y in DEFAULT_START_YEARS],
                    help="Training start years or quarters (default: 1947 1960 1970 1980 1990)")
    ap.add_argument("--predictor-set", choices=["extended", "base", "available"], default="extended",
                    help="Predictor panel: 'extended' (16 vars, default), 'base' (10 vars), or 'available'")
    ap.add_argument("--variance-threshold", type=float, default=None, help="PCA cumulative variance cutoff")
    ap.add_argument("--val-start", default=DEFAULT_VAL_START, help="First validation target quarter (default: 1985Q1)")
    ap.add_argument("--val-split", default=DEFAULT_VAL_SPLIT, help="First target quarter of fold B (default: 1995Q1)")
    ap.add_argument("--test-start", default=None, help="First test target quarter (defaults to config oos_start)")
    ap.add_argument("--min-train", type=int, default=DEFAULT_MIN_TRAIN,
                    help="Minimum training quarters at the first validation forecast (default: 40)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory (default: files/insights)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data_path = Path(args.data or cfg["data"]["path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    var_thresh = args.variance_threshold if args.variance_threshold is not None else cfg["pca"]["variance_threshold"]
    test_start = args.test_start or cfg["sample"]["oos_start"]

    res = run_training_set_comparison(
        data_path=data_path,
        sheet=cfg["data"]["sheet"],
        starts=args.starts,
        publication_lag=cfg["data"]["publication_lag"],
        variance_threshold=var_thresh,
        predictor_set=args.predictor_set,
        val_start=args.val_start,
        val_split=args.val_split,
        test_start=test_start,
        min_train=args.min_train,
        out_dir=out_dir,
    )

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"Results saved to {out_dir / 'V-T01_training_set_r2.csv'} and {out_dir / 'V-F01_training_set_r2.png'}\n")

    print("=== Selection: in-sample (pre-test) and validation ===")
    sel_cols = [
        "requested_start", "predictor_start", "n_train_first_val", "val_feasible",
        "is_n", "is_pcr_m", "is_pcr_r2", "is_pcr_adj_r2", "is_pcr_aic", "is_pcr_bic",
        "is_ols_r2", "is_ols_adj_r2",
        "val_r2_pcr", "valA_r2_pcr", "valB_r2_pcr", "val_score", "val_rank",
        "val_r2_pcr_ct", "val_cw_p_pcr", "val_r2_ols", "selected",
    ]
    print(res[sel_cols].to_string(index=False))

    print("\n=== Test 2005–2025 (reported only, not used for selection) ===")
    test_cols = [
        "requested_start", "n_train_first_test", "test_r2_pcr", "test_r2_pcr_ct",
        "test_cw_p_pcr", "test_r2_ols", "selected",
    ]
    print(res[test_cols].to_string(index=False))

    if res["selected"].any():
        best = res.loc[res["selected"]].iloc[0]
        print(
            f"\nSelected start: {best['requested_start']} (effective {best['predictor_start']}) | "
            f"validation score {best['val_score']:+.4f} | test R²_OS PCR {best['test_r2_pcr']:+.4f}"
        )
    return res


if __name__ == "__main__":
    main()
