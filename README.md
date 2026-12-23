# Equity premium prediction (market level)

Empirical study in Python testing whether market-wide financial, valuation, risk, and
macroeconomic variables from quarter *t* predict the US S&P 500 equity premium in quarter *t+1*,
aligned with [Methodology_Quantitative_Paper.docx](Methodology_Quantitative_Paper.docx).

## Research question

Do macroeconomic, valuation, interest-rate, credit, and risk indicators observed in quarter *t*
contain genuine out-of-sample predictive information for the subsequent quarter's S&P 500 log
excess return — and does compressing strongly co-moving predictors via Principal Component
Analysis (PCA) and Principal Component Regression (PCR) improve forecasting accuracy and
economic value relative to both an unrestricted multivariate OLS regression and unconditional
benchmarks?

## Data & setup

Amit Goyal's `PredictorData2025.xlsx`, **Quarterly** sheet (Goyal & Welch, 2008; Goyal, Welch,
& Zafirov, 2024: <https://sites.google.com/view/agoyal145>). The raw Excel file is **not**
committed to git.

```bash
python -m venv .venv
.venv\Scripts\activate                                  # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python pipeline/p01_download_data.py                    # saves files/PredictorData2025.xlsx
python pipeline/p05_correlation_matrix.py               # saves files/correlation_matrix.png
python pipeline/p06_preliminary_screening.py            # writes files/preliminary/
python pipeline/p09_pca_pcr.py                          # writes files/pca_pcr/
python -m pytest -q                                     # runs 19 alignment & no-look-ahead tests
```

If automatic download fails, download `PredictorData2025.xlsx` manually from Goyal's website and
save it as `files/PredictorData2025.xlsx`.

## Methodology & scripts

The pipeline follows the sequential econometric chain in
[Methodology_Quantitative_Paper.docx](Methodology_Quantitative_Paper.docx) (Sections 3.2–3.8).
Full HTML documentation for each module is available in [pipeline/README.html](pipeline/README.html).

### 1. Data, frequency alignment & variable selection (Section 3.2)
* **Scripts:** `pipeline/p01_download_data.py`, `pipeline/p02_data_loader.py`, `pipeline/p03_features.py`
* **Raw data:** Loads all **21 quarterly series** from `PredictorData2025.xlsx` (`Index`, `D12`, `E12`, `b/m`, `tbl`, `AAA`, `BAA`, `lty`, `cay`, `ntis`, `Rfree`, `infl`, `ltr`, `corpr`, `svar`, `csp`, `ik`, `CRSP_SPvw`, `CRSP_SPvwx`, `D3`, `E3`).
* **Stationary target:** Next-quarter S&P 500 log excess return `y = ln(1 + CRSP_SPvw_{t+1}) - ln(1 + Rfree_{t+1})`, aligned strictly so quarter-*t* predictors forecast quarter *t+1*. The final quarter (`2025Q4`) is dropped because its *t+1* return is unobserved.
* **Extended predictors (16 balanced):** `dp`, `ep`, `bm`, `tbl`, `tms` (`lty - tbl`), `dfy` (`BAA - AAA`), `ntis`, `svar`, `infl`, `ik`, `dy`, `de`, `lty`, `ltr`, `dfr` (`corpr - ltr`), and `cay`. `E12` (in `ep`), `de`, `infl`, and `cay` are lagged by `publication_lag: 1` quarter for real-time availability. The balanced extended panel covers **1952Q2–2025Q3** (*n* = 294, determined by `cay` starting in `1952Q1`). `csp` (ending `2002Q4`) is screened separately in preliminary checks.

### 2. Descriptive statistics, stationarity & preliminary screening (Section 3.3)
* **Scripts:** `pipeline/p04_diagnostics.py`, `pipeline/p05_correlation_matrix.py`, `pipeline/p06_preliminary_screening.py`
* Computes mean, median, std, min, quartiles, max, skewness, and excess kurtosis across raw `Index_level`, target `y`, the 16 extended predictors, and `csp`.
* Runs AR(1) persistence regressions, true contemporaneous Stambaugh (1999) innovation correlations `Corr(u_t, ε_t)`, Augmented Dickey–Fuller (ADF) unit-root tests, sample ACF (lags 1–12 with 95% bands), pairwise correlations (`|corr| > 0.6` flagged), and multi-panel time-series and ACF plots (`files/preliminary/`).

### 3. Multivariate OLS benchmark (Section 3.4)
* **Scripts:** `pipeline/p07_models.py`, `pipeline/p09_pca_pcr.py`
* Fits the joint unrestricted multivariate OLS benchmark on all 16 standardized predictors to evaluate in-sample explanatory power and document multicollinearity, parameter variance, and out-of-sample overfitting relative to PCA/PCR.

### 4. Diagnostic tests, assumptions & robust inference (Sections 3.5 & 3.8)
* **Scripts:** `pipeline/p04_diagnostics.py`, `pipeline/p09_pca_pcr.py`
* Audits classical assumptions via **VIF**, **Breusch–Pagan** and **White** heteroscedasticity tests, **Breusch–Godfrey LM** serial correlation test, **Jarque–Bera** normality test, **Ramsey RESET** (powers 2–3), **quadratic-term joint *F*-test**, and residual diagnostic plots.
* Pairs classical OLS errors with **White HC0**, **Newey–West HAC** standard errors, and **Stambaugh-preserving residual-resampling bootstrap *p*-values** under *H₀* of no predictability (`n_boot = 1,000`).

### 5. Dimensionality reduction via PCA & PCR (Section 3.6)
* **Scripts:** `pipeline/p07_models.py`, `pipeline/p09_pca_pcr.py`
* Standardizes all 16 predictors and decomposes the sample correlation matrix `Σ̂ = (1/(T-1)) Z'Z = V Λ V'` into orthogonal components `P = ZV` (`TrainOnlyPCA`).
* Selects *m* using the **80% cumulative variance threshold** (`config.yaml`), accompanied by eigenvalue scree plots and **Bai & Ng (2002)** `IC1/IC2/IC3` comparisons.
* Reports eigenvector loadings `V`, predictor-to-PC correlations `Corr(X_i, PC_j)`, auxiliary *R*² communalities, and implied original-predictor weights `β̂_implied = V_m γ̂_m`.
* In out-of-sample forecasting, standardization, PCA eigenvectors, *m*, and PCR slopes are all re-estimated strictly inside each training window.

### 6. Out-of-sample evaluation & economic significance (Section 3.7)
* **Scripts:** `pipeline/p08_evaluation.py`, `pipeline/p09_pca_pcr.py`
* **Recursive expanding window:** Default out-of-sample evaluation runs from **2005Q1 to 2025Q4** (*P* = 84 quarters), using only targets realized strictly before each forecast quarter *q*.
* **Accuracy metrics:** RMSE, MAE, Campbell & Thompson (2008) **out-of-sample *R*²** (both unrestricted and with non-negativity truncation `r̂^CT = max(0, r̂)`), **Clark & McCracken (2001) MSE-F** statistic, **Clark & West (2007)** MSPE-adjusted test, and **CSSED** curves.
* **Portfolio economic value:** Translates forecasts into quarterly mean-variance equity weights `w_t = clip(r̂ / (γ σ̂²), 0, 1.5)` (`γ = 3`, rolling 20-quarter variance) and compares annualized return, volatility, Sharpe ratio, and Certainty Equivalent Return (CER) against **both** the prevailing **historical-average** strategy and an **all-equity-all-the-time (`w = 1`)** benchmark.

## Pipeline script summary

| Script | Type | Paper Section | Role |
|---|---|---|---|
| `pipeline/p01_download_data.py` | CLI | 3.2 | Download `PredictorData2025.xlsx` into `files/` |
| `pipeline/p02_data_loader.py` | Library | 3.2 | Load and clean all 21 raw quarterly columns |
| `pipeline/p03_features.py` | Library | 3.2 | Build 16 balanced predictors (+ `csp`), target `y`, and *t → t+1* alignment |
| `pipeline/p04_diagnostics.py` | Library | 3.3, 3.5, 3.8 | Screening stats, OLS assumption tests, HAC SEs, Stambaugh bootstrap |
| `pipeline/p05_correlation_matrix.py` | CLI | 3.3 | Generate predictor correlation heatmap (`files/correlation_matrix.png`) |
| `pipeline/p06_preliminary_screening.py` | CLI | 3.3 | Export descriptive, AR(1)/Stambaugh, ADF, ACF tables & plots (`files/preliminary/`) |
| `pipeline/p07_models.py` | Library | 3.4, 3.6, 3.7 | `TrainOnlyPCA`, variance & Bai–Ng *k*-selection, OLS, recursive OOS loop |
| `pipeline/p08_evaluation.py` | Library | 3.7 | *R*²_OS, CT truncation, MSE-F, Clark–West, CSSED, portfolio CER |
| `pipeline/p09_pca_pcr.py` | CLI | 3.4–3.8 | End-to-end Multivariate OLS + PCA/PCR + diagnostics + OOS + portfolio CER (`files/pca_pcr/`) |

## Project structure

```text
config.yaml                         # sample start, OOS start, PCA threshold, gamma, output dir (files/outputs)
Methodology_Quantitative_Paper.docx # paper methodology chapter (Sections 3.1–3.9)
requirements.txt                    # Python dependencies
pipeline/                           # unified p01–p09 modules + README.html
insights/                           # walkthrough & findings notebooks + HTML reference docs
  05_pca_pcr.ipynb                  # step-by-step walkthrough of PCA & PCR
  project_findings_and_results.ipynb# pre-rendered report explaining all tables and plots
  methodology_compliance_plan.html  # section-by-section compliance tracker
  variables_reference.html          # guide to all 21 raw columns & 17 constructed predictors
tests/                              # 6 files / 19 unit & no-look-ahead tests + README.md
files/                              # local data and generated results (not committed)
  PredictorData2025.xlsx
  correlation_matrix.png
  preliminary/                      # p06 screening CSVs and PNGs
  pca_pcr/                          # p09 PCA/PCR, diagnostics, OOS, & portfolio CSVs/PNGs
  outputs/                          # archived earlier experiment outputs
```

## Latest results (`1952Q2–2025Q3`, *n* = 294; OOS `2005Q1–2025Q4`, *P* = 84)

* **PCA retention:** Full sample retains **6 components** (`80.54%` of predictor variance; recursive OOS range **5–6**, median **6**). Bai & Ng `IC1/IC2/IC3` all pick 16 on this modest-*N* panel.
* **In-sample fit & diagnostics (`files/pca_pcr/`):**
  * PCR (*m* = 6): *R*² = `0.0548`, Adj-*R*² = `0.0350`, AIC = `−657.6`, BIC = `−631.8`, Newey–West overall *F* *p* = `0.0290`, Ramsey RESET *p* = `0.5823`.
  * Multivariate OLS (*k* = 16): *R*² = `0.0960`, Adj-*R*² = `0.0472`, AIC = `−652.7`, BIC = `−593.8`, Newey–West overall *F* *p* = `0.0211`, Ramsey RESET *p* = `0.0001`.
  * Both models reject homoscedasticity (Breusch–Pagan *p* < `0.01`, White *p* < `0.03`) and normality (Jarque–Bera *p* < `0.0001`), confirming the need for Newey–West HAC and bootstrap inference.

| Model | CT `max(0, r̂)` | RMSE | MAE | OOS *R*² vs mean | MSE-F | CW *p* (1-sided) |
|---|---:|---:|---:|---:|---:|---:|
| Historical mean | No | 0.0795 | 0.0592 | 0.0000 | — | — |
| **Full PCA-PCR** | No | 0.0844 | 0.0620 | −0.1271 | −9.47 | 0.817 |
| **Full PCA-PCR (CT)** | Yes | **0.0840** | **0.0616** | **−0.1179** | **−8.86** | 0.804 |
| Multivariate OLS | No | 0.0981 | 0.0702 | −0.5252 | −28.92 | 0.902 |
| Multivariate OLS (CT) | Yes | 0.0889 | 0.0649 | −0.2517 | −16.89 | 0.876 |

| Portfolio strategy (annualized, γ = 3, w ∈ [0, 1.5]) | Avg weight | Mean return | Volatility | Sharpe | CER | CER gain vs mean | CER gain vs all-equity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical mean | 0.840 | 6.79% | 15.91% | 0.321 | 2.99% | 0.00% | −4.97% |
| Full PCA-PCR (raw & CT) | 0.818 | 6.71% | 17.47% | 0.286 | 2.13% | −0.86% | −5.83% |
| Multivariate OLS (raw & CT) | 0.613 | 4.40% | 11.65% | 0.235 | 2.36% | −0.63% | −5.60% |
| All-equity (`w = 1.0`) | 1.000 | 11.63% | 15.64% | 0.636 | 7.96% | +4.97% | 0.00% |

Full PCA-PCR cuts out-of-sample squared-error loss by more than **75%** relative to unrestricted
Multivariate OLS, and Campbell–Thompson non-negativity truncation improves every regression
specification, though neither beats the prevailing historical mean or buy-and-hold equity over
the 2008–2009 crisis-dominated window.

## References

* Bai, J., & Ng, S. (2002). Determining the number of factors in approximate factor models. *Econometrica*, 70(1), 191–221.
* Brandt, M. W., Goyal, A., Santa-Clara, P., & Stroud, J. R. (2005). A simulation approach to dynamic portfolio choice with an application to learning about return predictability. *Review of Financial Studies*, 18(3), 831–873.
* Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, 21(4), 1509–1531.
* Clark, T. E., & McCracken, M. W. (2001). Tests of equal forecast accuracy and encompassing for nested models. *Journal of Econometrics*, 105(1), 85–110.
* Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311.
* Goyal, A., & Santa-Clara, P. (2003). Idiosyncratic risk matters! *Journal of Finance*, 58(3), 975–1007.
* Goyal, A., & Saretto, A. (2025). Can equity option returns be explained by a factor model? IPCA says yes. *Review of Financial Studies*, 38(6), 1783–1821.
* Goyal, A., & Welch, I. (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 21(4), 1455–1508.
* Goyal, A., Welch, I., & Zafirov, A. (2024). A comprehensive 2022 look at the empirical performance of equity premium prediction. *Review of Financial Studies*, 37(11), 3490–3557.
* Kelly, B. T., Pruitt, S., & Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics*, 134(3), 501–524.
* Stambaugh, R. F. (1999). Predictive regressions. *Journal of Financial Economics*, 54(3), 375–421.
