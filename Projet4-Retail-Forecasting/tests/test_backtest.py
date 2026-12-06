import pandas as pd
import pytest

from infra.sagemaker.backtest import aggregate, fold_ends, fold_summary


def test_fold_ends_are_spaced_and_end_on_last_date():
    ends = fold_ends("2017-08-14", 3, 56)
    assert ends == [pd.Timestamp("2017-04-24"), pd.Timestamp("2017-06-19"), pd.Timestamp("2017-08-14")]
    with pytest.raises(ValueError):
        fold_ends("2017-08-14", 0, 56)


def test_fold_summary_averages_horizons_and_counts_wins():
    metrics = {"1": {"test_wape": .1, "baseline_wape": .2, "test_coverage_80": .8,
                     "test_interval_width": 10., "test_bias": 1.},
               "2": {"test_wape": .3, "baseline_wape": .2, "test_coverage_80": .6,
                     "test_interval_width": 20., "test_bias": -1.}}
    summary = fold_summary(metrics)
    assert summary["test_wape"] == pytest.approx(.2) and summary["test_coverage_80"] == pytest.approx(.7)
    assert summary["horizons_won"] == 1 and summary["horizons"] == 2


def test_aggregate_reports_spread_and_worst_fold():
    folds = [{"test_wape": .1, "baseline_wape": .2}, {"test_wape": .25, "baseline_wape": .2}]
    out = aggregate(folds)
    assert out["folds_won"] == 1
    assert out["gain_vs_baseline_min"] == pytest.approx(-.25)
    assert out["gain_vs_baseline_max"] == pytest.approx(.5)
    assert out["test_wape_std"] > 0
