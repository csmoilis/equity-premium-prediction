import numpy as np
import pandas as pd

from pipeline.p03_features import PREDICTORS, build_dataset, log_excess_return
from pipeline.p07_models import TrainOnlyPCA, oos_forecasts
from pipeline.p08_evaluation import variance_forecast


def test_scaler_and_pca_fitted_on_training_only(raw):
    ds = build_dataset(raw)
    x = ds[PREDICTORS].to_numpy(float)
    train, test = x[:60], x[60:]
    tp = TrainOnlyPCA().fit(train)
    assert np.allclose(tp.scaler.mean_, train.mean(axis=0))
    assert not np.allclose(tp.scaler.mean_, x.mean(axis=0))
    # transforming test data must not change the fitted parameters
    before_mean = tp.scaler.mean_.copy()
    before_comp = tp.pca.components_.copy()
    tp.transform(test)
    assert np.array_equal(tp.scaler.mean_, before_mean)
    assert np.array_equal(tp.pca.components_, before_comp)
    # PCA loadings equal those from the training data alone
    z = (train - train.mean(0)) / train.std(0)
    _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    assert np.allclose(np.abs(tp.pca.components_), np.abs(vt), atol=1e-8)


def test_future_perturbation_does_not_change_past_forecasts(raw):
    """Changing data from a given target quarter onward must not change earlier forecasts."""
    ds = build_dataset(raw)
    fc1, _ = oos_forecasts(ds, PREDICTORS, oos_start="1960Q1")
    cut = pd.Period("1968Q1", freq="Q")
    ds2 = ds.copy()
    mask = ds2["target_quarter"] >= cut
    rng = np.random.default_rng(1)
    ds2.loc[mask, PREDICTORS] = ds2.loc[mask, PREDICTORS] + rng.normal(0, 5, (mask.sum(), len(PREDICTORS)))
    ds2.loc[mask, "y"] = ds2.loc[mask, "y"] * -3
    fc2, _ = oos_forecasts(ds2, PREDICTORS, oos_start="1960Q1")
    cols = ["yhat_pca_ols", "yhat_kitchen_ols", "yhat_hist_mean", "k"]
    pd.testing.assert_frame_equal(fc1.loc[fc1.index < cut, cols], fc2.loc[fc2.index < cut, cols])


def test_training_uses_only_realised_targets(raw):
    ds = build_dataset(raw)
    fc, _ = oos_forecasts(ds, PREDICTORS, oos_start="1960Q1")
    for q, row in fc.iterrows():
        assert row["n_train"] == int((ds["target_quarter"] < q).sum())
        assert row["predictor_quarter"] == q - 1
        past = ds.loc[ds["target_quarter"] < q, "y"]
        assert np.isclose(row["yhat_hist_mean"], past.mean())


def test_variance_forecast_uses_past_only(raw):
    ler = log_excess_return(raw)
    qs = pd.PeriodIndex([pd.Period("1960Q1", freq="Q")])
    v1 = variance_forecast(ler, qs, 20)
    ler2 = ler.copy()
    ler2[ler2.index >= qs[0]] = 99.0
    v2 = variance_forecast(ler2, qs, 20)
    assert np.isclose(v1.iloc[0], v2.iloc[0])
    assert np.isclose(v1.iloc[0], ler[ler.index < qs[0]].iloc[-20:].var(ddof=1))
