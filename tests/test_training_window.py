import numpy as np
import pandas as pd

from pipeline.p03_features import available_predictors, build_dataset_available
from pipeline.p07_models import oos_forecasts


def test_early_start_drops_predictors_missing_early(raw):
    # In the synthetic data all predictors exist from the first quarter.
    kept, dropped = available_predictors(raw, "1947Q1")
    assert len(kept) == 10 and dropped == []
    raw2 = raw.copy()
    raw2.loc[raw2.index < pd.Period("1950Q1", freq="Q"), "ik"] = np.nan
    kept, dropped = available_predictors(raw2, "1947Q1")
    assert "ik" in dropped and len(kept) == 9
    ds, preds, _ = build_dataset_available(raw2, "1947Q1")
    assert preds == kept and ds[preds].notna().all().all()
    assert ds.index.min() == pd.Period("1947Q1", freq="Q")  # ik dropped, other predictors available


def test_later_training_end_starts_forecasts_later(raw):
    ds, preds, _ = build_dataset_available(raw, "1947Q1")
    fc, _ = oos_forecasts(ds, preds, "1960Q1")
    assert fc.index.min() == pd.Period("1960Q1", freq="Q")
    # expanding window: first training set = all targets realised before 1980Q1
    assert fc["n_train"].iloc[0] == int((ds.reset_index()["target_quarter"] < pd.Period("1960Q1", freq="Q")).sum())
    fc2, _ = oos_forecasts(ds, preds, "1960Q1", oos_end="1970Q4")
    assert fc2.index.max() == pd.Period("1970Q4", freq="Q")
