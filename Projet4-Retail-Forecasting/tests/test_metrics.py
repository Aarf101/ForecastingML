"""Tests des métriques (valeurs calculées à la main)."""

import math

import pytest

from retail_forecast.evaluate.metrics import (
    bias, conformal_margin, evaluate, mape, pinball_loss, rmse, wape, widen_interval,
)


def test_wape_hand_computed():
    # |10-12| + |20-18| = 4 ; sum(y) = 30
    assert wape([10, 20], [12, 18]) == pytest.approx(4 / 30)


def test_wape_zero_demand():
    assert wape([0, 0], [0, 0]) == 0.0
    assert math.isinf(wape([0, 0], [1, 2]))


def test_mape_ignores_zero_targets():
    # seule la ligne y=10 compte : |10-12| / 10 = 0.2
    assert mape([0, 10], [5, 12]) == pytest.approx(0.2)


def test_rmse():
    assert rmse([0, 0], [2, -2]) == pytest.approx(2.0)


def test_pinball_median_is_half_mae():
    assert pinball_loss([10, 20], [12, 18], 0.5) == pytest.approx(0.5 * 2.0)


def test_pinball_penalises_under_forecast_more_at_p90():
    under = pinball_loss([10], [8], 0.9)  # stock trop bas : rupture
    over = pinball_loss([10], [12], 0.9)  # sur-stock : moins grave
    assert under > over


def test_bias_sign_and_value():
    # surestimation : (12-10) + (18-20) = 0 -> biais nul malgré les erreurs
    assert bias([10, 20], [12, 18]) == pytest.approx(0.0)
    # sous-estimation systématique : (8-10) + (16-20) = -6 ; sum(y) = 30
    assert bias([10, 20], [8, 16]) == pytest.approx(-6 / 30)
    # surestimation systématique
    assert bias([10, 20], [12, 24]) == pytest.approx(6 / 30)


def test_bias_zero_demand():
    assert bias([0, 0], [0, 0]) == 0.0
    assert math.isinf(bias([0, 0], [1, 2]))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        wape([1, 2], [1])


def test_empty_raises():
    with pytest.raises(ValueError):
        wape([], [])


def test_evaluate_keys_and_prefix():
    res = evaluate([1, 2], [1.1, 2.1], prefix="valid_")
    assert set(res) == {"valid_wape", "valid_mape", "valid_rmse", "valid_rmsle", "valid_bias"}
    assert res["valid_wape"] == pytest.approx(0.2 / 3)
    assert res["valid_bias"] == pytest.approx(0.2 / 3)


def test_rmsle_zeros_and_known_log_error():
    from retail_forecast.evaluate.metrics import rmsle
    assert rmsle([0, 1], [0, 1]) == 0
    import math
    assert rmsle([0], [1]) == pytest.approx(math.log(2))


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_rmsle_rejects_invalid_quantities(value):
    from retail_forecast.evaluate.metrics import rmsle
    with pytest.raises(ValueError): rmsle([0], [value])


def test_conformal_margin_restores_target_coverage():
    # Intervalles bruts trop étroits : 2 points sur 5 dedans (40 %).
    y = [0, 5, 10, 15, 20]
    lower, upper = [4] * 5, [11] * 5
    margin = conformal_margin(y, lower, upper, level=0.8)
    lo, hi = widen_interval(lower, upper, margin)
    assert margin > 0
    assert sum(a <= v <= b for v, a, b in zip(y, lo, hi)) / len(y) >= 0.8


def test_conformal_margin_can_shrink_and_never_goes_negative():
    # Intervalles trop larges : marge négative, bornes toujours ordonnées et >= 0.
    lo, hi = widen_interval([0, 3], [100, 4], conformal_margin([50, 50], [0, 0], [100, 100]))
    assert (lo >= 0).all() and (hi >= lo).all()
    assert widen_interval([5], [3], 0.0)[0][0] == 3
