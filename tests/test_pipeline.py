import numpy as np
import pandas as pd
import pytest

from ivf_predict.data import AGE_BAND_MIDPOINTS, HFEA_COLUMNS, load_hfea, make_synthetic_cohort
from ivf_predict.model import age_band_performance, evaluate, expected_calibration_error


@pytest.fixture(scope="module")
def cohort():
    return make_synthetic_cohort(4000, seed=1)


def test_cohort_is_transfer_cycles_with_plausible_rates(cohort):
    assert (cohort["embryos_transferred"] > 0).all()
    assert 0.2 < cohort["live_birth"].mean() < 0.45
    assert cohort.isna().sum().sum() == 0


def test_live_birth_declines_with_age(cohort):
    rates = cohort.groupby(pd.cut(cohort["age"], [0, 34, 39, 99]), observed=True)["live_birth"].mean()
    assert rates.is_monotonic_decreasing


def test_generator_is_reproducible():
    pd.testing.assert_frame_equal(make_synthetic_cohort(500, seed=7), make_synthetic_cohort(500, seed=7))


def test_models_beat_prevalence_baseline_and_are_calibrated(cohort):
    table, oof = evaluate(cohort, folds=3)
    base = table.loc["prevalence_baseline"]
    for model in ["logistic_spline", "gradient_boosting"]:
        assert table.loc[model, "roc_auc"] > 0.62
        assert table.loc[model, "brier"] < base["brier"]
        assert table.loc[model, "ece"] < 0.05
    bands = age_band_performance(cohort, oof["logistic_spline"])
    assert (bands["observed"] - bands["predicted"]).abs().max() < 0.06


def test_ece_is_zero_for_perfect_calibration():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01


def test_hfea_adapter(tmp_path):
    raw = pd.DataFrame({
        "Patient age at treatment": ["18-34", "40-42", "35-37"],
        "Total number of previous IVF cycles": [0, 2, 1],
        "Total number of previous live births - all": [0, 1, 0],
        "Fresh eggs collected": [10, 4, 7],
        "Embryos transferred": ["1", "2", "0"],
        "Frozen cycle": [0, 1, 0],
        "Live birth occurrence": [1, 0, 0],
    })
    path = tmp_path / "hfea.csv"
    raw.to_csv(path, index=False)
    df = load_hfea(path)
    assert set(df.columns) >= set(HFEA_COLUMNS.values()) - {"age_band"} | {"age"}
    assert df["age"].tolist() == [AGE_BAND_MIDPOINTS["18-34"], AGE_BAND_MIDPOINTS["40-42"], AGE_BAND_MIDPOINTS["35-37"]]


def test_hfea_adapter_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(path, index=False)
    with pytest.raises(KeyError, match="update HFEA_COLUMNS"):
        load_hfea(path)
