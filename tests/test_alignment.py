import numpy as np
import pandas as pd

from pipeline.p02_data_loader import _to_numeric, yyyyq_to_period
from pipeline.p03_features import ALL_GWZ_PREDICTORS, EXTENDED_PREDICTORS, build_dataset, build_predictors, log_excess_return


def test_target_is_next_quarter_log_excess_return(raw):
    ds = build_dataset(raw, start="1947Q1")
    ler = log_excess_return(raw)
    for t in ds.index[::7]:
        assert ds.loc[t, "target_quarter"] == t + 1
        expected = np.log1p(raw.loc[t + 1, "CRSP_SPvw"]) - np.log1p(raw.loc[t + 1, "Rfree"])
        assert np.isclose(ds.loc[t, "y"], expected)
        assert np.isclose(ds.loc[t, "y"], ler.loc[t + 1])
        assert ds.loc[t, "y_up"] == int(expected > 0)


def test_publication_lag_for_infl_and_earnings(raw):
    x = build_predictors(raw, publication_lag=1)
    t = pd.Period("1950Q3", freq="Q")
    prev = t - 1
    assert np.isclose(x.loc[t, "infl"], raw.loc[prev, "infl"])
    assert np.isclose(x.loc[t, "ep"], np.log(raw.loc[prev, "E12"]) - np.log(raw.loc[t, "Index"]))
    # dp is not lagged
    assert np.isclose(x.loc[t, "dp"], np.log(raw.loc[t, "D12"]) - np.log(raw.loc[t, "Index"]))


def test_spreads(raw):
    x = build_predictors(raw)
    t = pd.Period("1955Q2", freq="Q")
    assert np.isclose(x.loc[t, "tms"], raw.loc[t, "lty"] - raw.loc[t, "tbl"])
    assert np.isclose(x.loc[t, "dfy"], raw.loc[t, "BAA"] - raw.loc[t, "AAA"])


def test_last_quarter_dropped(raw):
    ds = build_dataset(raw)
    assert ds.index.max() == raw.index.max() - 1
    assert ds["target_quarter"].max() == raw.index.max()


def test_index_with_commas_and_yyyyq():
    s = pd.Series(["1,234.50", "6845.50", "15.30"])
    assert np.allclose(_to_numeric(s), [1234.5, 6845.5, 15.3])
    p = yyyyq_to_period(pd.Series([19471, 20254]))
    assert list(p.astype(str)) == ["1947Q1", "2025Q4"]


def test_extended_and_all_gwz_predictors(raw):
    x_ext = build_predictors(raw, publication_lag=1, extended=True)
    assert list(x_ext.columns) == EXTENDED_PREDICTORS
    assert len(EXTENDED_PREDICTORS) == 16
    x_all = build_predictors(raw, publication_lag=1, extended=True, include_csp=True)
    assert list(x_all.columns) == ALL_GWZ_PREDICTORS
    assert len(ALL_GWZ_PREDICTORS) == 17
    t = pd.Period("1955Q2", freq="Q")
    assert np.isclose(x_ext.loc[t, "dfr"], raw.loc[t, "corpr"] - raw.loc[t, "ltr"])
    assert np.isclose(x_ext.loc[t, "dy"], np.log(raw.loc[t, "D12"]) - np.log(raw.loc[t - 1, "Index"]))
    assert np.isclose(x_ext.loc[t, "cay"], raw.loc[t - 1, "cay"])
