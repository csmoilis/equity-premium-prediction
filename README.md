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
* **Out-of-sample design.** Expanding window. The initial training sample contains targets
  up to 1969Q4; forecasts run from 1970Q1 to 2025Q4 (224 quarters). For a forecast of quarter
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

## Results (real Goyal data, expanding window, forecasts 1970Q1–2025Q4)

| Model | RMSE | MAE | OOS R² vs mean | Clark–West stat | CW p (one-sided) |
|---|---|---|---|---|---|
| Historical mean | 0.0834 | 0.0619 | 0 | – | – |
| PCA-OLS | 0.0858 | 0.0635 | −0.057 | 0.83 | 0.202 |
| Kitchen-sink OLS | 0.0910 | 0.0684 | −0.191 | 0.45 | 0.327 |

| Logit model | Hit rate | AUC | Brier |
|---|---|---|---|
| PCA logit | 0.688 | 0.501 | 0.234 |
| Kitchen-sink logit | 0.634 | 0.502 | 0.254 |
| Historical frequency | 0.661 | 0.472 | 0.226 |
| Always up | 0.661 | 0.500 | 0.339 |

* **k.** The 80% variance rule selects k = 4–5 across windows (median 5; 5 on the full
  sample). The first five components explain 84.7% of predictor variance.
* **Predictability.** Neither regression beats the historical mean out of sample, and
  Clark–West does not reject equal accuracy. PCA-OLS loses less than kitchen-sink OLS,
  which is consistent with kitchen-sink overfitting. The CSSED plot
  (`outputs/figures/cssed.png`) shows PCA-OLS ahead of the mean until the mid-1990s and
  falling behind afterwards, with large drops around 2008–2009.
* **Rolling window (80 quarters).** PCA-OLS OOS R² = −0.077 (CW p = 0.013), kitchen-sink
  −0.446. The significant CW statistic with a negative OOS R² reflects the MSPE adjustment
  for estimation noise.
* **Bai & Ng k.** IC1, IC2 and IC3 all select k = 10, i.e. all components, so PCA-OLS
  becomes identical to kitchen-sink OLS. The variance rule is kept as the default.
* **Logit.** AUC is about 0.50 for every model, so none ranks up and down quarters better
  than chance. The PCA logit has a slightly higher hit rate (0.688 vs 0.661) but a worse
  Brier score than the historical frequency (0.234 vs 0.226).
* **Economic value (annualised).** Sharpe: historical mean 0.330, PCA-OLS 0.392,
  kitchen-sink 0.369. CER: 5.76%, 6.77%, 6.44%. PCA-OLS gains about 1.0 percentage point of
  CER per year over the historical-mean strategy, mostly by holding a lower average weight
  (0.75 vs 0.94).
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

## Limitations / next steps

* Principal components are estimated regressors; OLS standard errors ignore this.
* Stambaugh bias from persistent predictors is discussed but not corrected.
* Possible extensions: subsample analysis (pre/post 1990 or 2000, recessions), single-predictor
  regressions, and restricted forecasts (e.g. Campbell–Thompson sign restrictions).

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
