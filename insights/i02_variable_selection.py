"""i02: Unified leave-one-out (N - 1) and greedy backward elimination using two-fold validation.

Unifies the earlier leave-one-out (i02) and stepwise backward elimination (i03) scripts under
the exact same leakage-free three-way split used in i01_training_set.py:

    Training   : sample start -> quarter before each forecast (expanding window)
    Validation : target quarters 1985Q1–2004Q4 (80 quarters), split into two folds:
                   Fold A 1985Q1–1994Q4 (40Q), Fold B 1995Q1–2004Q4 (40Q)
    Test       : target quarters 2005Q1–2025Q4 (84 quarters), physically removed during
                 selection and evaluated only once per frozen subset for reporting.

Selection rule (validation data only):
    - Every subset uses the exact same balanced sample (anchored on all 16 predictors from
      `start` onward, e.g. 1952Q2 when start=1947Q1) so subsets differ only in their variables.
    - Selection score: mean PCR R²_OS across Fold A and Fold B (`val_score`).
    - Stepwise greedy backward elimination drops the single predictor whose removal maximizes
      `val_score`, stopping when no drop improves `val_score` by at least `min_gain` (default
      +0.25 percentage points; optionally also requiring neither fold to worsen via
      `--require-no-fold-hurt`).

Usage:
    python insights/i02_variable_selection.py
    python insights/i02_variable_selection.py --start 1947Q1 --min-gain 0.0025
    python insights/i02_variable_selection.py --require-no-fold-hurt

Outputs (in files/insights/):
    - i02_round1_leave_one_out.csv
    - i02_backward_elimination_path.csv
    - i02_selected_variables.json
    - i02_variable_selection.png
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from statsmodels.tools.sm_exceptions import SingularMatrixWarning, ValueWarning  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from insights.i01_training_set import (  # noqa: E402
    DEFAULT_TEST_START,
    DEFAULT_VAL_SPLIT,
    DEFAULT_VAL_START,
    build_panel,
    insample_fit,
    oos_block_metrics,
)
from pipeline.p02_data_loader import load_quarterly  # noqa: E402
from pipeline.p09_pca_pcr import run_recursive_oos_pcr  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
warnings.filterwarnings("ignore", category=SingularMatrixWarning)
warnings.filterwarnings("ignore", category=ValueWarning)

DEFAULT_START = "1947Q1"
DEFAULT_MIN_GAIN = 0.0025  # +0.25 percentage points minimum validation gain
DEFAULT_MIN_PREDICTORS = 4
DEFAULT_OUT_DIR = ROOT / "files" / "insights"
BASELINE_LABEL = "none (all)"


def evaluate_subset_validation(
    pretest: pd.DataFrame,
    pred_cols: list[str],
    val_start: str = DEFAULT_VAL_START,
    val_split: str = DEFAULT_VAL_SPLIT,
    variance_threshold: float = 0.80,
) -> dict:
    """Evaluate a predictor subset strictly on pre-test data (in-sample + 2-fold validation)."""
    split_p = pd.Period(val_split, freq="Q")

    row: dict = {
        "n_predictors": int(len(pred_cols)),
    }
    row.update({f"is_{k}": v for k, v in insample_fit(pretest, pred_cols, variance_threshold).items()})

    fc_val, k_val, _ = run_recursive_oos_pcr(
        pretest,
        pred_cols,
        oos_start=val_start,
        k_method="variance",
        variance_threshold=variance_threshold,
    )
    tq = pd.PeriodIndex(fc_val.index, freq="Q")
    row.update(oos_block_metrics(fc_val, "val"))
    row.update(oos_block_metrics(fc_val[tq < split_p], "valA"))
    row.update(oos_block_metrics(fc_val[tq >= split_p], "valB"))
    row["val_m_median"] = float(k_val["k_full_pca"].median())
    row["val_score"] = 0.5 * (row["valA_r2_pcr"] + row["valB_r2_pcr"])
    row["val_score_ct"] = 0.5 * (row["valA_r2_pcr_ct"] + row["valB_r2_pcr_ct"])
    return row


def evaluate_subset_test(
    ds: pd.DataFrame,
    pred_cols: list[str],
    test_start: str = DEFAULT_TEST_START,
    variance_threshold: float = 0.80,
) -> dict:
    """Evaluate a frozen predictor subset on the held-out test set (reported only)."""
    fc_test, k_test, _ = run_recursive_oos_pcr(
        ds,
        pred_cols,
        oos_start=test_start,
        k_method="variance",
        variance_threshold=variance_threshold,
    )
    out = oos_block_metrics(fc_test, "test")
    out["test_m_median"] = float(k_test["k_full_pca"].median())
    return out


def plot_validation_selection(
    round1_df: pd.DataFrame,
    path_df: pd.DataFrame,
    effective_start: str,
    val_start: str,
    val_split: str,
    test_start: str,
    out_path: Path,
) -> None:
    """Two-panel chart: Round-1 (N-1) validation ranking (left) and backward elimination path (right)."""
    val_p = pd.Period(val_start, freq="Q")
    split_p = pd.Period(val_split, freq="Q")
    test_p = pd.Period(test_start, freq="Q")
    fold_a = f"{val_p}–{split_p - 1}"
    fold_b = f"{split_p}–{test_p - 1}"

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.6))

    # --- Panel 1: Round 1 (N - 1) ranked by validation score ---
    ordered = round1_df.sort_values("val_score", ascending=True).reset_index(drop=True)
    base_val = 100.0 * float(
        round1_df.loc[round1_df["dropped_var"] == BASELINE_LABEL, "val_score"].iloc[0]
    )
    n_all = int(round1_df["n_predictors"].max())
    start_dropped = str(path_df.iloc[0]["dropped_cumulative"])
    base_name = f"Baseline (all {n_all})" if start_dropped == "none" else f"Start (-{start_dropped}, {n_all} vars)"

    y_pos = np.arange(len(ordered))
    labels = [
        base_name if v == BASELINE_LABEL else f"Drop {v} ({n_all - 1} vars)"
        for v in ordered["dropped_var"]
    ]
    v_score = 100.0 * ordered["val_score"].to_numpy(dtype=float)
    v_a = 100.0 * ordered["valA_r2_pcr"].to_numpy(dtype=float)
    v_b = 100.0 * ordered["valB_r2_pcr"].to_numpy(dtype=float)

    colors = []
    for v, val in zip(ordered["dropped_var"], v_score):
        if v == BASELINE_LABEL:
            colors.append("#333333")
        elif val > 0.0:
            colors.append("#1b9e77")
        elif val > base_val:
            colors.append("#2c7fb8")
        else:
            colors.append("#d95f02")

    axes[0].barh(y_pos, v_score, color=colors, height=0.66, alpha=0.88, label="Mean of folds (selection score)")
    axes[0].scatter(v_a, y_pos, marker="^", s=26, color="black", zorder=4, label=f"Fold A ({fold_a})")
    axes[0].scatter(v_b, y_pos, marker="s", s=22, color="dimgray", zorder=4, label=f"Fold B ({fold_b})")
    axes[0].axvline(0.0, color="black", lw=0.9, label="Historical mean (0%)")
    axes[0].axvline(base_val, color="#333333", ls="--", lw=1.0, label=f"{base_name} ({base_val:+.2f}%)")

    xmin = min(v_score.min(), v_a.min(), v_b.min(), -1.0)
    xmax = max(v_score.max(), v_a.max(), v_b.max(), 1.0)
    span = xmax - xmin
    axes[0].set_xlim(xmin - 0.14 * span, xmax + 0.18 * span)
    for i, val in enumerate(v_score):
        if val >= 0:
            axes[0].text(val + 0.015 * span, i, f"{val:+.2f}%", va="center", ha="left", fontsize=8.0)
        else:
            axes[0].text(val - 0.015 * span, i, f"{val:+.2f}%", va="center", ha="right", fontsize=8.0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.8)
    axes[0].set_xlabel(f"Validation PCR R²_OS (%, {val_p}–{test_p - 1})")
    axes[0].set_title("Round 1 (N − 1): Leave-One-Out on Validation")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].legend(fontsize=8.0, loc="upper left")

    # --- Panel 2: Backward Elimination Path (Validation vs. Test reported only) ---
    steps = path_df["step"].to_numpy(dtype=int)
    p_val = 100.0 * path_df["val_score"].to_numpy(dtype=float)
    p_va = 100.0 * path_df["valA_r2_pcr"].to_numpy(dtype=float)
    p_vb = 100.0 * path_df["valB_r2_pcr"].to_numpy(dtype=float)
    p_test = 100.0 * path_df["test_r2_pcr"].to_numpy(dtype=float)
    p_test_ct = 100.0 * path_df["test_r2_pcr_ct"].to_numpy(dtype=float)

    axes[1].plot(steps, p_val, marker="o", lw=2.2, color="#1b9e77", label="Validation score (mean of folds)")
    axes[1].plot(steps, p_va, marker="^", lw=1.1, ls=":", color="black", alpha=0.75, label=f"Validation Fold A ({fold_a})")
    axes[1].plot(steps, p_vb, marker="s", lw=1.1, ls=":", color="dimgray", alpha=0.75, label=f"Validation Fold B ({fold_b})")
    axes[1].plot(steps, p_test, marker="D", lw=1.8, ls="--", color="#2c5aa0", label=f"Test {test_p}–2025Q4 (reported only)")
    axes[1].plot(steps, p_test_ct, marker="x", lw=1.2, ls="-.", color="#756bb1", label="Test CT max(0, r̂) (reported only)")
    axes[1].axhline(0.0, color="black", lw=0.9)

    sel_rows = path_df[path_df["selected"]]
    if not sel_rows.empty:
        sel_step = int(sel_rows["step"].iloc[0])
        sel_val = 100.0 * float(sel_rows["val_score"].iloc[0])
        axes[1].scatter(
            [sel_step], [sel_val], s=140, facecolors="none", edgecolors="crimson", lw=2.2, zorder=6,
            label=f"Frozen selection (step {sel_step}, val {sel_val:+.2f}%)",
        )

    for s, vv, lbl in zip(steps, p_val, path_df["step_dropped"]):
        if s == 0:
            tag = f"all {n_all}" if lbl == "none" else f"start\n(−{lbl})"
        else:
            tag = f"−{lbl}"
        axes[1].annotate(
            f"{tag}\n({vv:+.2f}%)",
            xy=(s, vv),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
        )

    xlabels = [
        f"Step {int(r['step'])}\n(N={int(r['n_predictors'])})"
        for _, r in path_df.iterrows()
    ]
    axes[1].set_xticks(steps)
    axes[1].set_xticklabels(xlabels, fontsize=8.5)
    if len(steps) == 1:
        axes[1].set_xlim(-0.5, 0.5)
    axes[1].set_ylabel("PCR R²_OS vs. Historical Mean (%)")
    axes[1].set_xlabel("Backward Elimination Step")
    axes[1].set_title("Stepwise Backward Elimination (Selected Strictly on Validation)")
    all_y = np.concatenate([p_val, p_va, p_vb, p_test, p_test_ct, [0.0]])
    y_lo, y_hi = float(np.nanmin(all_y)), float(np.nanmax(all_y))
    y_pad = 0.14 * (y_hi - y_lo if y_hi > y_lo else 1.0)
    axes[1].set_ylim(y_lo - y_pad, y_hi + y_pad)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.0, loc="lower right")

    fig.suptitle(
        f"V-F02: Validation-Driven Variable Selection for PCR (Start {effective_start}, Val {val_p}–{test_p - 1}, Test {test_p}–2025Q4)",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_validation_variable_selection(
    data_path: Path,
    sheet: str = "Quarterly",
    start: str = DEFAULT_START,
    publication_lag: int = 1,
    variance_threshold: float = 0.80,
    predictor_set: str = "extended",
    val_start: str = DEFAULT_VAL_START,
    val_split: str = DEFAULT_VAL_SPLIT,
    test_start: str = DEFAULT_TEST_START,
    min_gain: float = DEFAULT_MIN_GAIN,
    require_no_fold_hurt: bool = False,
    min_predictors: int = DEFAULT_MIN_PREDICTORS,
    exclude_vars: list[str] | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run unified Leave-One-Out + Greedy Backward Elimination strictly on two-fold validation.

    If `exclude_vars` is provided, those variables are erased first (while keeping the exact
    same balanced date range anchored on all predictors) and further backward elimination
    starts from the remaining predictors.

    Returns (round1_df, path_df, selection_summary).
    """
    raw = load_quarterly(data_path, sheet)
    ds, all_vars = build_panel(raw, start, publication_lag, predictor_set)
    effective_start = str(ds.index.min())
    test_p = pd.Period(test_start, freq="Q")

    erased_initial = list(dict.fromkeys(exclude_vars or []))
    unknown = [v for v in erased_initial if v not in all_vars]
    if unknown:
        raise ValueError(f"Unknown variable(s) in exclude_vars: {unknown}. Valid options: {all_vars}")

    # Physically remove test rows BEFORE any variable selection begins
    pretest = ds[ds["target_quarter"] < test_p].copy()

    # Step 0: starting predictor set (after any user-specified `exclude_vars`)
    current_vars = [v for v in all_vars if v not in erased_initial]
    if len(current_vars) < 2:
        raise ValueError(f"Need at least 2 predictors remaining; only {len(current_vars)} left after erasing {erased_initial}")
    dropped_so_far: list[str] = list(erased_initial)

    step0 = evaluate_subset_validation(pretest, current_vars, val_start, val_split, variance_threshold)
    step0["step"] = 0
    step0["step_dropped"] = "none" if not erased_initial else ",".join(erased_initial)
    step0["dropped_cumulative"] = "none" if not erased_initial else ",".join(erased_initial)
    step0["kept_predictors"] = ",".join(current_vars)
    step0["gain_vs_prev_step"] = 0.0
    step0["accepted"] = True
    path_rows: list[dict] = [step0]

    round1_rows: list[dict] = []
    current_val_score = float(step0["val_score"])
    current_val_a = float(step0["valA_r2_pcr"])
    current_val_b = float(step0["valB_r2_pcr"])

    step_num = 0
    while len(current_vars) > min_predictors:
        step_num += 1
        candidates: list[dict] = []
        for var in current_vars:
            sub = [c for c in current_vars if c != var]
            row = evaluate_subset_validation(pretest, sub, val_start, val_split, variance_threshold)
            row["candidate_drop"] = var
            row["gain_vs_prev_step"] = float(row["val_score"]) - current_val_score
            row["delta_valA"] = float(row["valA_r2_pcr"]) - current_val_a
            row["delta_valB"] = float(row["valB_r2_pcr"]) - current_val_b
            row["both_folds_ok"] = bool(row["delta_valA"] >= -1e-12 and row["delta_valB"] >= -1e-12)
            row["kept_predictors"] = ",".join(sub)
            candidates.append(row)

        cand_df = pd.DataFrame(candidates).sort_values("val_score", ascending=False).reset_index(drop=True)

        # Save complete Round-1 (N - 1) table
        if step_num == 1:
            base_r1 = step0.copy()
            base_r1["dropped_var"] = BASELINE_LABEL
            base_r1["delta_val_score_vs_all"] = 0.0
            base_r1["delta_pcr_aic_vs_all"] = 0.0
            base_r1["delta_pcr_bic_vs_all"] = 0.0
            round1_rows.append(base_r1)
            for _, crow in cand_df.iterrows():
                d = crow.to_dict()
                d["dropped_var"] = d["candidate_drop"]
                d["delta_val_score_vs_all"] = float(d["val_score"]) - float(step0["val_score"])
                d["delta_pcr_aic_vs_all"] = float(d["is_pcr_aic"]) - float(step0["is_pcr_aic"])
                d["delta_pcr_bic_vs_all"] = float(d["is_pcr_bic"]) - float(step0["is_pcr_bic"])
                round1_rows.append(d)

        # Pick best eligible candidate under stopping rule
        eligible = cand_df[cand_df["both_folds_ok"]] if require_no_fold_hurt else cand_df
        if eligible.empty:
            break

        best_cand = eligible.iloc[0].to_dict()
        gain = float(best_cand["gain_vs_prev_step"])
        if gain < min_gain:
            # Stop: no remaining variable removal clears the minimum validation gain
            break

        chosen_var = str(best_cand["candidate_drop"])
        dropped_so_far.append(chosen_var)
        current_vars = [c for c in current_vars if c != chosen_var]
        current_val_score = float(best_cand["val_score"])
        current_val_a = float(best_cand["valA_r2_pcr"])
        current_val_b = float(best_cand["valB_r2_pcr"])

        best_cand["step"] = step_num
        best_cand["step_dropped"] = chosen_var
        best_cand["dropped_cumulative"] = ",".join(dropped_so_far)
        best_cand["kept_predictors"] = ",".join(current_vars)
        best_cand["accepted"] = True
        path_rows.append(best_cand)

    # --- Selection is now FROZEN. Evaluate held-out test set (2005–2025) for reporting only ---
    for r in path_rows:
        kept = r["kept_predictors"].split(",")
        r.update(evaluate_subset_test(ds, kept, test_start, variance_threshold))
        r["selected"] = False
    path_rows[-1]["selected"] = True

    for r in round1_rows:
        kept = r["kept_predictors"].split(",")
        r.update(evaluate_subset_test(ds, kept, test_start, variance_threshold))

    round1_df = (
        pd.DataFrame(round1_rows)
        .sort_values("val_score", ascending=False)
        .reset_index(drop=True)
    )
    round1_df.insert(0, "rank_val", np.arange(1, len(round1_df) + 1))

    path_df = pd.DataFrame(path_rows)

    base_final = path_df.iloc[0]
    sel_final = path_df.iloc[-1]
    summary = {
        "requested_start": start,
        "effective_predictor_start": effective_start,
        "predictor_set": predictor_set,
        "val_start": val_start,
        "val_split": val_split,
        "test_start": test_start,
        "test_end": str(ds["target_quarter"].max()),
        "min_gain": float(min_gain),
        "require_no_fold_hurt": bool(require_no_fold_hurt),
        "n_initial_predictors": int(len(all_vars)),
        "n_starting_predictors": int(len(all_vars) - len(erased_initial)),
        "n_selected_predictors": int(len(current_vars)),
        "manual_variables_erased": list(erased_initial),
        "auto_additional_erased": [v for v in dropped_so_far if v not in erased_initial],
        "variables_to_erase": list(dropped_so_far),
        "variables_to_keep": list(current_vars),
        "baseline_all": {
            "is_pcr_aic": float(base_final["is_pcr_aic"]),
            "is_pcr_bic": float(base_final["is_pcr_bic"]),
            "val_score": float(base_final["val_score"]),
            "valA_r2_pcr": float(base_final["valA_r2_pcr"]),
            "valB_r2_pcr": float(base_final["valB_r2_pcr"]),
            "test_r2_pcr": float(base_final["test_r2_pcr"]),
            "test_r2_pcr_ct": float(base_final["test_r2_pcr_ct"]),
            "test_cw_p_pcr": float(base_final["test_cw_p_pcr"]),
            "test_r2_ols": float(base_final["test_r2_ols"]),
        },
        "selected_subset": {
            "step": int(sel_final["step"]),
            "val_score": float(sel_final["val_score"]),
            "valA_r2_pcr": float(sel_final["valA_r2_pcr"]),
            "valB_r2_pcr": float(sel_final["valB_r2_pcr"]),
            "is_pcr_r2": float(sel_final["is_pcr_r2"]),
            "is_pcr_adj_r2": float(sel_final["is_pcr_adj_r2"]),
            "is_pcr_aic": float(sel_final["is_pcr_aic"]),
            "is_pcr_bic": float(sel_final["is_pcr_bic"]),
            "test_r2_pcr": float(sel_final["test_r2_pcr"]),
            "test_r2_pcr_ct": float(sel_final["test_r2_pcr_ct"]),
            "test_cw_p_pcr": float(sel_final["test_cw_p_pcr"]),
            "test_r2_ols": float(sel_final["test_r2_ols"]),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    round1_df.to_csv(out_dir / "V-T02_round1_leave_one_out.csv", index=False)
    path_df.to_csv(out_dir / "V-T03_backward_elimination_path.csv", index=False)
    (out_dir / "V-J01_selected_variables.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_validation_selection(
        round1_df, path_df, effective_start, val_start, val_split, test_start, out_dir / "V-F02_variable_selection.png"
    )
    return round1_df, path_df, summary


def main() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ap = argparse.ArgumentParser(
        description="i02: Unified Leave-One-Out + Backward Elimination strictly on two-fold validation."
    )
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    ap.add_argument("--data", default=None, help="Override path to PredictorData2025.xlsx")
    ap.add_argument("--start", default=DEFAULT_START, help="Training start quarter (default: 1947Q1)")
    ap.add_argument("--predictor-set", choices=["extended", "base", "available"], default="extended",
                    help="Initial predictor set (default: extended 16 vars)")
    ap.add_argument("--variance-threshold", type=float, default=None, help="PCA cumulative variance cutoff")
    ap.add_argument("--val-start", default=DEFAULT_VAL_START, help="First validation target quarter (default: 1985Q1)")
    ap.add_argument("--val-split", default=DEFAULT_VAL_SPLIT, help="First target quarter of Fold B (default: 1995Q1)")
    ap.add_argument("--test-start", default=None, help="First test target quarter (defaults to config oos_start)")
    ap.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN,
                    help="Minimum validation score gain to drop a variable (default: 0.0025 = +0.25 pp)")
    ap.add_argument("--require-no-fold-hurt", action="store_true",
                    help="Only drop a variable if neither Fold A nor Fold B worsens")
    ap.add_argument("--min-predictors", type=int, default=DEFAULT_MIN_PREDICTORS,
                    help="Minimum number of predictors to keep (default: 4)")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="Variables to erase before running further selection (e.g. --exclude dp)")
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

    round1_df, path_df, summary = run_validation_variable_selection(
        data_path=data_path,
        sheet=cfg["data"]["sheet"],
        start=args.start,
        publication_lag=cfg["data"]["publication_lag"],
        variance_threshold=var_thresh,
        predictor_set=args.predictor_set,
        val_start=args.val_start,
        val_split=args.val_split,
        test_start=test_start,
        min_gain=args.min_gain,
        require_no_fold_hurt=args.require_no_fold_hurt,
        min_predictors=args.min_predictors,
        exclude_vars=args.exclude,
        out_dir=out_dir,
    )

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")

    print(f"Saved outputs to {out_dir}\n")
    print("=== Round 1 (N - 1): Leave-One-Out Ranked on Validation ===")
    r1_cols = [
        "rank_val", "dropped_var", "n_predictors", "is_pcr_m", "is_pcr_r2", "is_pcr_adj_r2",
        "is_pcr_aic", "is_pcr_bic", "delta_pcr_bic_vs_all",
        "valA_r2_pcr", "valB_r2_pcr", "val_score", "delta_val_score_vs_all",
        "test_r2_pcr", "test_r2_pcr_ct",
    ]
    print(round1_df[r1_cols].to_string(index=False))

    print("\n=== Stepwise Backward Elimination Path (Validation-Driven) ===")
    p_cols = [
        "step", "step_dropped", "n_predictors", "is_pcr_m", "is_pcr_r2", "is_pcr_adj_r2",
        "is_pcr_aic", "is_pcr_bic",
        "valA_r2_pcr", "valB_r2_pcr", "val_score", "gain_vs_prev_step",
        "test_r2_pcr", "test_r2_pcr_ct", "test_cw_p_pcr", "selected",
    ]
    print(path_df[p_cols].to_string(index=False))

    print(f"\nVariables to erase ({len(summary['variables_to_erase'])}): {summary['variables_to_erase']}")
    print(f"Variables to keep  ({len(summary['variables_to_keep'])}): {summary['variables_to_keep']}")
    return round1_df, path_df, summary


if __name__ == "__main__":
    main()
