"""Unit checks for the log-scale squared-error secondary loss of variance forecasts.

Every input is a made-up small number chosen so the expected value can be worked out by hand;
none of it is financial data.
"""

from __future__ import annotations

import math

import pytest

from liq.metrics.forecast_scoring import qlike_scores, versus_baseline
from liq.metrics.variance_scoring import log_squared_error_scores


def _unavailable(value):
    return isinstance(value, dict) and value.get("available") is False and value.get("reason")


def test_log_squared_error_by_hand_drops_zero_outcomes():
    # (ln f − ln y)²: (1, e) → 1; (e, 1) → 1; (2, 0) dropped; (1, 1) → 0.
    # Kept groups a, b, b: a weighs 1/2, each b origin 1/4 → 0.5·1 + 0.25·1 + 0.25·0 = 0.75.
    panel = log_squared_error_scores(
        [1.0, math.e, 2.0, 1.0], [math.e, 1.0, 0.0, 1.0], ["a", "b", "c", "b"]
    )
    assert panel["score"] == "log_squared_error"
    assert panel["per_origin"] == pytest.approx([1.0, 1.0, 0.0])
    assert panel["groups"] == ["a", "b", "b"]
    assert panel["mean"] == pytest.approx(0.75)
    assert panel["n_zero_outcomes_excluded"] == 1


def test_log_squared_error_pairs_two_forecasts_on_the_same_origins():
    realized = [0.0, 2.0, 0.5]
    model = log_squared_error_scores([1.0, 2.0, 0.5], realized, ["a", "b", "c"])
    baseline = log_squared_error_scores([3.0, 1.0, 1.0], realized, ["a", "b", "c"])
    # baseline: (ln 1 − ln 2)² and (ln 1 − ln 0.5)², each ln² 2; the model is exact.
    result = versus_baseline(model, baseline)
    assert result["difference"] == pytest.approx(-(math.log(2) ** 2))
    assert result["skill"] == pytest.approx(1.0)


def test_qlike_keeps_the_zero_outcomes_the_log_loss_drops():
    # QLIKE ln h + σ²/h at σ² = 0 is ln h: the origin stays in the QLIKE panel.
    assert qlike_scores([math.e], [0.0], ["a"])["per_origin"] == pytest.approx([1.0])
    assert _unavailable(log_squared_error_scores([math.e], [0.0], ["a"]))


def test_log_squared_error_validates_and_reports_unavailable():
    with pytest.raises(ValueError, match="predicted variance"):
        log_squared_error_scores([0.0], [1.0], ["a"])
    with pytest.raises(ValueError, match="realized variance"):
        log_squared_error_scores([1.0], [-1.0], ["a"])
    with pytest.raises(ValueError, match="finite"):
        log_squared_error_scores([math.nan], [1.0], ["a"])
    with pytest.raises(ValueError, match="length"):
        log_squared_error_scores([1.0], [1.0, 2.0], ["a"])
    assert _unavailable(log_squared_error_scores([], [], []))
