# Equity premium prediction (market level)

MVP in Python for a project on whether market-wide financial and economic variables
from quarter *t* predict the US equity premium in quarter *t+1*.

## Research question

Can Amit Goyal's quarterly predictors, compressed with principal component analysis (PCA),
forecast the S&P 500 log excess return next quarter (OLS) and whether it will be positive
(logistic regression), out of sample and better than simple benchmarks?

## Data

Amit Goyal's `PredictorData2025.xlsx`, **Quarterly** sheet (Welch & Goyal, 2008, updated by
Goyal: <https://sites.google.com/view/agoyal145>). The raw file is **not** committed.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py                        # saves data/PredictorData2025.xlsx
python run_mvp.py                                      # writes outputs/tables and outputs/figures
python -m pytest -q                                    # alignment and no-look-ahead tests
```

If the download fails, download `PredictorData2025.xlsx` manually from Goyal's website and
save it as `data/PredictorData2025.xlsx`. `data/` is listed in `.gitignore`.

## Method

* **Sample.** Predictor quarters from 1947Q1. The last usable predictor quarter is 2025Q3
  (its target is 2025Q4), giving 315 observations.
* **OLS target.** Next-quarter log excess return
  `log(1 + CRSP_SPvw) - log(1 + Rfree)`, aligned so that predictors at the end of quarter *t*
  predict quarter *t+1*.
* **Logit target.** 1 if the next-quarter log excess return is above 0.
* **Predictors at t.** log D/P (`log D12 - log Index`), log E/P (`log E12 - log Index`),
  `b/m`, `tbl`, term spread (`lty - tbl`), default spread (`BAA - AAA`), `ntis`, `svar`,
  `infl`, `ik`. `infl` and `E12` are lagged one extra quarter for publication delay.
* **Out-of-sample design.** Expanding window. The default split (B) uses an initial
  training sample with targets up to 2004Q4; forecasts run from 2005Q1 to 2025Q4
  (84 quarters). The sample never starts before 1947Q1. For a forecast of quarter
  *q*, only rows whose target was realised before *q* are used. A 20-year (80-quarter)
  rolling window is run as a robustness check.
* **PCA.** In every window the standardiser and PCA are fitted on the training predictors
  only (`TrainOnlyPCA`). *k* is the smallest number of components whose cumulative explained
  variance reaches 0.80 (configurable). A Bai & Ng (2002) information-criterion option is
  available (`pca.k_method: bai_ng`).
* **Model 1.** OLS of the next-quarter log excess return on the first *k* components.
* **Model 2.** Logistic regression of the up/down indicator on the same *k* components.
* **Benchmarks.** Historical mean excess return; kitchen-sink OLS on all ten standardised
  predictors; for the logit, the historical frequency of positive quarters and "always up".
* **Metrics.** Out-of-sample R² (Campbell & Thompson, 2008), RMSE, MAE, Clark & West (2007)
  MSPE-adjusted test; hit rate, AUC and Brier score for the logit.
* **Economic value.** Mean-variance weight `forecast / (gamma × variance)`, gamma = 3,
  clipped to [0, 1.5]; variance = variance of the previous 20 realised excess returns.
  Sharpe ratio and certainty-equivalent return compared with the historical-mean strategy.
* **Diagnostics (full sample).** Correlation matrix, VIF, AR(1) of predictors and the
  correlation of predictor and return innovations (Stambaugh bias), White test,
  Breusch–Godfrey LM, Newey–West standard errors, Jarque–Bera, ADF, RESET; McFadden
  pseudo-R² for the logit.

## Project structure

```
config.yaml              # sample, window, k rule, gamma, output folder
run_mvp.py               # entry point
scripts/download_data.py # downloads the Goyal file into data/
src/eqprem/
  data.py                # load the quarterly sheet, clean numbers, quarter index
  features.py            # predictors, targets, t -> t+1 alignment
  models.py              # train-only scaler/PCA, k selection, OLS, logit, OOS loop
  evaluation.py          # OOS R2, RMSE, MAE, Clark-West, hit rate, AUC, Brier, economic value
  diagnostics.py         # VIF, AR(1), ADF, White, Breusch-Godfrey, Newey-West, JB, RESET, logit
  plots.py               # figures
tests/                   # alignment and no-look-ahead tests (synthetic data)
outputs/                 # tables (CSV) and figures (PNG) from the last run
```

## Results (real Goyal data, default split B: expanding window, forecasts 2005Q1–2025Q4)

| Model | RMSE | MAE | OOS R² vs mean | Clark–West stat | CW p (one-sided) |
|---|---|---|---|---|---|
| Historical mean | 0.0794 | 0.0589 | 0 | – | – |
| PCA-OLS | 0.0840 | 0.0615 | −0.121 | −1.02 | 0.847 |
| Kitchen-sink OLS | 0.0911 | 0.0668 | −0.320 | −2.42 | 0.992 |

| Logit model | Hit rate | AUC | Brier |
|---|---|---|---|
| PCA logit | 0.738 | 0.390 | 0.217 |
| Kitchen-sink logit | 0.714 | 0.301 | 0.230 |
| Historical frequency | 0.738 | 0.527 | 0.202 |
| Always up | 0.738 | 0.500 | 0.262 |

* **Training size.** 231 training quarters at the first forecast (2005Q1), 84 test quarters.
* **k.** The 80% variance rule selects k = 4–5 across windows (median 5; 5 on the full
  sample). The first five components explain 84.7% of predictor variance.
* **Predictability.** Neither regression beats the historical mean out of sample, and
  Clark–West does not reject equal accuracy. PCA-OLS loses less than kitchen-sink OLS,
  which is consistent with kitchen-sink overfitting. In the CSSED plot
  (`outputs/figures/cssed.png`) almost all of the loss against the mean occurs in
  2008–2009; afterwards both curves are roughly flat.
* **Rolling window (80 quarters).** PCA-OLS OOS R² = −0.077 (CW p = 0.138), kitchen-sink
  −0.682.
* **Bai & Ng k.** IC1, IC2 and IC3 all select k = 10, i.e. all components, so PCA-OLS
  becomes identical to kitchen-sink OLS. The variance rule is kept as the default.
* **Logit.** The PCA logit AUC is 0.39, below chance. Its hit rate (0.738) equals always
  up, because it predicts "up" in every quarter, and its Brier score (0.217) is worse than
  the historical frequency (0.202).
* **Economic value (annualised).** Sharpe: historical mean 0.361, PCA-OLS 0.375,
  kitchen-sink 0.221. CER: 3.56%, 3.43%, 1.09%. PCA-OLS has a slightly higher Sharpe ratio
  (+0.014) but a slightly lower CER (−0.13 percentage points per year) than the
  historical-mean strategy.
* **Diagnostics.**
  * Multicollinearity: corr(dp, bm) = 0.90, corr(dp, ep) = 0.80; VIF 9.6 for bm and 8.3 for
    dp. The components have VIF ≈ 1.
  * Persistence: AR(1) of dp 0.99, bm 0.98, ik 0.96, ep and tbl 0.96. The ADF test does not
    reject a unit root for dp, ep, bm, tbl, ntis and infl.
  * Heteroscedasticity: the White test rejects for both regressions (p = 0.0008).
  * Autocorrelation: Breusch–Godfrey does not reject (p = 0.77 and 0.75).
  * Normality: Jarque–Bera rejects strongly (fat tails).
  * Linearity: RESET does not reject (p = 0.46 and 0.30).
  * Joint significance with Newey–West errors: PCA-OLS F p = 0.005 (PC2 and PC4
    significant); kitchen-sink F p = 0.059, with no single predictor significant.
  * Logit in sample: McFadden pseudo-R² = 0.035 (PCA, LR p = 0.016) and 0.044
    (kitchen-sink, LR p = 0.058).

In short, in-sample significance does not carry over to out-of-sample forecasts, in line
with Welch & Goyal (2008). The PCA model is less bad than kitchen-sink OLS and adds some
economic value for a mean-variance investor.

## Split and trimming comparison

```bash
python scripts/split_trim_grid.py    # writes outputs/tables/split_trim_grid.csv
                                    # and outputs/figures/split_trim_grid_oos_r2.png
```

Later train/test splits, all with forecasts to 2025Q4 and re-estimation every quarter:
A (train end 1999Q4, test from 2000Q1), B (2004Q4, from 2005Q1; default), C (2009Q4, from
2010Q1) and D (2014Q4, from 2015Q1). On B, C and D the training data is also trimmed from
the beginning: expanding windows starting in 1960Q1, 1970Q1 or 1980Q1, and rolling windows
of 20 or 30 years. The sample never starts before 1947Q1. The historical-mean benchmark
always uses the same training window as the model.

| Split | Variant | Train (first fc) | Test | k | OOS R² PCA | OOS R² kitchen | CW p PCA | CW p kitchen | PCA logit hit / AUC / Brier | Always-up hit | Sharpe gain PCA | CER gain PCA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Expanding, 1947 | 211 | 104 | 5 | −0.070 | −0.236 | 0.672 | 0.990 | 0.702 / 0.350 / 0.237 | 0.692 | +0.107 | +0.013 |
| B | Expanding, 1947 | 231 | 84 | 5 | −0.121 | −0.320 | 0.847 | 0.992 | 0.738 / 0.390 / 0.217 | 0.738 | +0.014 | −0.001 |
| B | Expanding, 1960 | 179 | 84 | 4 | −0.075 | −0.576 | 0.853 | 0.971 | 0.726 / 0.389 / 0.206 | 0.738 | +0.005 | −0.003 |
| B | Expanding, 1970 | 139 | 84 | 4 | −0.094 | −0.593 | 0.888 | 0.970 | 0.726 / 0.359 / 0.208 | 0.738 | −0.036 | −0.011 |
| B | Expanding, 1980 | 99 | 84 | 4 | −0.086 | −0.424 | 0.841 | 0.684 | 0.726 / 0.414 / 0.204 | 0.738 | −0.080 | −0.013 |
| B | Rolling 20y | 80 | 84 | 4 | −0.077 | −0.682 | 0.138 | 0.855 | 0.762 / 0.623 / 0.193 | 0.738 | +0.191 | +0.022 |
| B | Rolling 30y | 120 | 84 | 4 | −0.098 | −0.434 | 0.743 | 0.750 | 0.726 / 0.454 / 0.205 | 0.738 | −0.122 | −0.017 |
| C | Expanding, 1947 | 251 | 64 | 5 | +0.008 | −0.028 | 0.169 | 0.500 | 0.797 / 0.472 / 0.176 | 0.797 | +0.008 | +0.008 |
| C | Expanding, 1960 | 199 | 64 | 4 | −0.035 | −0.001 | 0.579 | 0.127 | 0.781 / 0.380 / 0.181 | 0.797 | −0.086 | −0.008 |
| C | Expanding, 1970 | 159 | 64 | 4 | −0.018 | −0.005 | 0.467 | 0.100 | 0.781 / 0.373 / 0.181 | 0.797 | −0.054 | −0.005 |
| C | Expanding, 1980 | 119 | 64 | 4 | −0.057 | −0.106 | 0.861 | 0.020 | 0.781 / 0.373 / 0.181 | 0.797 | −0.114 | −0.016 |
| C | Rolling 20y | 80 | 64 | 4 | −0.090 | −0.148 | 0.586 | 0.076 | 0.781 / 0.478 / 0.180 | 0.797 | −0.150 | −0.022 |
| C | Rolling 30y | 120 | 64 | 4 | −0.086 | −0.049 | 0.668 | 0.018 | 0.781 / 0.459 / 0.185 | 0.797 | −0.161 | −0.026 |
| D | Expanding, 1947 | 271 | 44 | 5 | +0.005 | −0.038 | 0.220 | 0.644 | 0.795 / 0.518 / 0.176 | 0.795 | −0.033 | −0.004 |
| D | Expanding, 1960 | 219 | 44 | 4 | −0.054 | −0.018 | 0.906 | 0.306 | 0.773 / 0.432 / 0.182 | 0.795 | −0.168 | −0.026 |
| D | Expanding, 1970 | 179 | 44 | 4 | −0.029 | −0.032 | 0.802 | 0.295 | 0.773 / 0.394 / 0.181 | 0.795 | −0.114 | −0.018 |
| D | Expanding, 1980 | 139 | 44 | 4 | −0.065 | −0.128 | 0.917 | 0.212 | 0.773 / 0.375 / 0.182 | 0.795 | −0.144 | −0.025 |
| D | Rolling 20y | 80 | 44 | 4 | −0.095 | −0.199 | 0.596 | 0.347 | 0.773 / 0.514 / 0.183 | 0.795 | −0.187 | −0.032 |
| D | Rolling 30y | 120 | 44 | 4.5 | −0.105 | −0.075 | 0.712 | 0.179 | 0.773 / 0.397 / 0.190 | 0.795 | −0.241 | −0.040 |

Sharpe and CER gains are for PCA-OLS against the historical-mean strategy (CER annualised).

**Takeaway.**

* **Trimming old data** does not help PCA-OLS in a consistent way. On B, dropping the
  pre-1960 data makes PCA-OLS less negative (−0.075 vs −0.121), but on C and D every
  trimmed variant is worse than the untrimmed expanding window. For kitchen-sink OLS,
  trimming helps on C and D but hurts a lot on B.
* **Best PCA-OLS setups.** Split C with the untrimmed expanding window has the highest
  PCA-OLS OOS R² (+0.008), followed by D untrimmed (+0.005). Neither is significant
  (CW p = 0.17 and 0.22). The best economic value for PCA-OLS is B with a 20-year rolling
  window (Sharpe gain +0.19, CER gain +2.2 percentage points per year, logit AUC 0.62),
  although its OOS R² is still negative (−0.077).
* **Splits.** A and B, whose test periods include the 2008–2009 crisis, are clearly
  negative. C and D, which start after the crisis, are close to zero for PCA-OLS.
* **Caveats.** Test sets are small: 104, 84, 64 and 44 quarters for A–D, so the estimates
  are noisy. The split and variant comparisons are descriptive and were not adjusted for
  testing many setups.

## Limitations / next steps

* Principal components are estimated regressors; OLS standard errors ignore this.
* Stambaugh bias from persistent predictors is discussed but not corrected.
* Possible extensions: subsample analysis (pre/post 1990 or 2000, recessions), single-predictor
  regressions, and restricted forecasts (e.g. Campbell–Thompson sign restrictions).

## Training-window comparison (earlier exercise)

> Superseded by the split and trimming comparison below. This earlier grid included sample
> starts before 1947Q1 (1871Q1 and 1927Q1), which are no longer used.

The sample start and the initial training end are configurable in `config.yaml`
(`data.start`, `sample.train_end`) and on the command line:

```bash
python run_mvp.py --start 1927Q1 --train-end 1979Q4     # forecasts start in 1980Q1
python scripts/training_window_grid.py                   # comparison grid
```

The grid uses the expanding window with sample starts 1871Q1, 1927Q1 and 1947Q1 and
initial training ends 1969Q4, 1979Q4 and 1989Q4. Each setup is evaluated over its own
forecast period (from the quarter after the training end to 2025Q4) and over a common
period, 1990Q1–2025Q4. Results: `outputs/tables/training_window_grid.csv` and
`outputs/figures/training_window_grid_oos_r2.png`.

**Predictor availability.** Not all predictors exist from 1871:

| Predictor | First available quarter |
|---|---|
| dp | 1871Q1 |
| ep (lagged one quarter) | 1871Q2 |
| svar | 1885Q1 |
| infl (lagged one quarter) | 1913Q3 |
| dfy | 1919Q1 |
| tbl, tms | 1920Q1 |
| bm | 1921Q1 |
| ntis | 1926Q4 |
| ik | 1947Q1 |

For each start the grid keeps the predictors that are complete from that start on:

* **1871Q1:** dp and ep only (2). svar is missing before 1885Q1.
* **1927Q1:** all except ik (9).
* **1947Q1:** all 10.

**Returns before 1926.** `CRSP_SPvw` starts in 1926Q1. For the 1871 start, earlier market
returns use an S&P Index total-return proxy, `(Index_t + D12_t/4) / Index_{t-1} - 1`, which
has a correlation above 0.999 with `CRSP_SPvw` after 1926.

**Results (expanding window).**

| Design | Start | Train end | Forecasts | Predictors | k (median) | OOS R² PCA-OLS | OOS R² kitchen | CW p PCA | PCA logit hit / AUC / Brier | Sharpe gain PCA | CER gain PCA (ann.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| own | 1871Q1 | 1969Q4 | 224 | 2 | 1 | −0.021 | −0.029 | 0.507 | 0.661 / 0.518 / 0.228 | −0.057 | −0.005 |
| own | 1871Q1 | 1979Q4 | 184 | 2 | 1 | −0.037 | −0.042 | 0.683 | 0.685 / 0.496 / 0.224 | −0.112 | −0.014 |
| own | 1871Q1 | 1989Q4 | 144 | 2 | 1 | −0.054 | −0.060 | 0.785 | 0.708 / 0.514 / 0.219 | −0.120 | −0.018 |
| own | 1927Q1 | 1969Q4 | 224 | 9 | 4 | −0.082 | −0.195 | 0.716 | 0.656 / 0.528 / 0.226 | −0.119 | −0.019 |
| own | 1927Q1 | 1979Q4 | 184 | 9 | 4 | −0.048 | −0.212 | 0.507 | 0.679 / 0.551 / 0.218 | −0.129 | −0.017 |
| own | 1927Q1 | 1989Q4 | 144 | 9 | 4 | −0.087 | −0.119 | 0.868 | 0.701 / 0.499 / 0.213 | −0.288 | −0.031 |
| own | 1947Q1 | 1969Q4 | 224 | 10 | 5 | −0.057 | −0.191 | 0.202 | 0.688 / 0.501 / 0.234 | +0.061 | +0.010 |
| own | 1947Q1 | 1979Q4 | 184 | 10 | 5 | −0.083 | −0.237 | 0.474 | 0.696 / 0.448 / 0.232 | −0.054 | −0.010 |
| own | 1947Q1 | 1989Q4 | 144 | 10 | 5 | −0.103 | −0.243 | 0.795 | 0.708 / 0.396 / 0.229 | −0.131 | −0.019 |
| common 1990–2025 | 1871Q1 | any | 144 | 2 | 1 | −0.054 | −0.060 | 0.785 | 0.708 / 0.514 / 0.219 | −0.120 | −0.018 |
| common 1990–2025 | 1927Q1 | any | 144 | 9 | 4 | −0.087 | −0.119 | 0.868 | 0.701 / 0.499 / 0.213 | −0.288 | −0.031 |
| common 1990–2025 | 1947Q1 | any | 144 | 10 | 5 | −0.103 | −0.243 | 0.795 | 0.708 / 0.396 / 0.229 | −0.131 | −0.019 |

**Takeaway.** In every setup the OOS R² is negative and no Clark–West p-value is below
0.20, so no setup beats the historical mean. With an expanding window, moving the initial
training end later only shortens the evaluation period: by 1990Q1 the training set already
contains every earlier observation. The common-period rows are therefore identical across
training ends. Starting earlier adds training observations, but the earlier starts also
lose predictors (ik from 1927; all but dp and ep from 1871), so the start date mixes two
effects. On the common period 1990–2025, the 1871 start (dp and ep only) has the least
negative PCA-OLS OOS R² (−0.054), ahead of 1927 (−0.087) and 1947 (−0.103). The PCA logit
AUC stays around 0.4–0.55. The only positive economic-value gain is the baseline setup
(1947 start, training end 1969, forecasts from 1970).

## References

* Welch, I. and Goyal, A. (2008). A comprehensive look at the empirical performance of equity
  premium prediction. *Review of Financial Studies*.
* Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample.
  *Review of Financial Studies*.
* Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive
  accuracy in nested models. *Journal of Econometrics*.
* Bai, J. and Ng, S. (2002). Determining the number of factors in approximate factor models.
  *Econometrica*.
* Stambaugh, R. F. (1999). Predictive regressions. *Journal of Financial Economics*.
