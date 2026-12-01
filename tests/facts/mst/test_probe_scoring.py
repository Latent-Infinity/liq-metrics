"""Unit checks for the market-state tokenizer's forecast scoring formulas (M-10..M-16).

Every input below is a made-up small number chosen so the expected value can be
worked out by hand; the arithmetic sits in a comment next to each reference.
None of it is financial data, and none of it is a forecast of anything.
"""

from __future__ import annotations

import itertools
import json
import math

import pytest

from liq.metrics.forecast_scoring import (
    DirectionalOrigin,
    Ensemble,
    JointEnsemble,
    Normal,
    ScaledEmpirical,
    StudentT,
    WeightedEmpirical,
    ZeroInflated,
    bits_per_bar,
    bits_per_bar_difference,
    calibration,
    crps_scores,
    crps_scores_scaled_empirical,
    crps_scores_student_t,
    derived_disagreement,
    directional_skill,
    energy_scores,
    metric_applicability,
    qlike_scores,
    seed_mean_calibration,
    versus_baseline,
)

SQRT_PI = math.sqrt(math.pi)
# CRPS of N(0, 1) at its mean: 2φ(0) − 1/√π = (√2 − 1)/√π.
STD_NORMAL_CRPS_AT_ZERO = (math.sqrt(2) - 1) / SQRT_PI


def _unavailable(value):
    return isinstance(value, dict) and value.get("available") is False and value.get("reason")


def _crps_one(forecast, target, estimator="nrg"):
    return crps_scores([forecast], [target], ["g"], ensemble_estimator=estimator)["mean"]


# ------------------------------------------------------------------ predictive types


def test_ensemble_rejects_empty_and_non_finite_samples():
    with pytest.raises(ValueError, match="sample"):
        Ensemble(())
    with pytest.raises(ValueError, match="finite"):
        Ensemble((0.0, math.nan))


def test_normal_and_student_t_reject_bad_parameters():
    with pytest.raises(ValueError, match="sd"):
        Normal(0.0, 0.0)
    with pytest.raises(ValueError, match="scale"):
        StudentT(0.0, -1.0, 3.0)
    with pytest.raises(ValueError, match="df"):
        StudentT(0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        Normal(math.inf, 1.0)


def test_joint_ensemble_rejects_ragged_or_empty_vectors():
    with pytest.raises(ValueError, match="sample"):
        JointEnsemble(())
    with pytest.raises(ValueError, match="dimension"):
        JointEnsemble(((0.0, 1.0), (0.0,)))
    with pytest.raises(ValueError, match="dimension"):
        JointEnsemble(((),))
    with pytest.raises(ValueError, match="finite"):
        JointEnsemble(((0.0, math.inf),))


# ------------------------------------------------------------------ M-11 CRPS


def test_ensemble_crps_both_estimator_forms_by_hand():
    # samples (0, 1), y = 0: mean|x − y| = 0.5; Σ_i Σ_j |x_i − x_j| = 2.
    # nrg: 0.5 − 2 / (2·2²) = 0.25; fair: 0.5 − 2 / (2·2·1) = 0.
    assert _crps_one(Ensemble((0.0, 1.0)), 0.0, "nrg") == pytest.approx(0.25)
    assert _crps_one(Ensemble((0.0, 1.0)), 0.0, "fair") == pytest.approx(0.0)
    # samples (4, 1, 2), y = 3: mean|x − y| = (1 + 2 + 1)/3 = 4/3; ΣΣ|x_i − x_j| = 2·(1 + 3 + 2) = 12.
    # nrg: 4/3 − 12/18 = 2/3; fair: 4/3 − 12/12 = 1/3.
    assert _crps_one(Ensemble((4.0, 1.0, 2.0)), 3.0, "nrg") == pytest.approx(2 / 3)
    assert _crps_one(Ensemble((4.0, 1.0, 2.0)), 3.0, "fair") == pytest.approx(1 / 3)


def test_single_sample_crps_is_absolute_error_and_fair_form_refuses_it():
    assert _crps_one(Ensemble((2.0,)), 5.0, "nrg") == pytest.approx(3.0)
    with pytest.raises(ValueError, match="two samples"):
        _crps_one(Ensemble((2.0,)), 5.0, "fair")


def test_unknown_estimator_is_rejected():
    with pytest.raises(ValueError, match="estimator"):
        _crps_one(Ensemble((0.0, 1.0)), 0.0, "pwm")


def test_normal_crps_closed_form_and_scaling():
    assert _crps_one(Normal(0.0, 1.0), 0.0) == pytest.approx(STD_NORMAL_CRPS_AT_ZERO)
    # CRPS(N(μ, σ), y) = σ · CRPS(N(0, 1), (y − μ)/σ).
    assert _crps_one(Normal(1.0, 2.0), 1.0) == pytest.approx(2 * STD_NORMAL_CRPS_AT_ZERO)
    # At z = 1: 1·(2Φ(1) − 1) + 2φ(1) − 1/√π.
    phi1 = math.exp(-0.5) / math.sqrt(2 * math.pi)
    big_phi1 = 0.5 * (1 + math.erf(1 / math.sqrt(2)))
    expected = (2 * big_phi1 - 1) + 2 * phi1 - 1 / SQRT_PI
    assert _crps_one(Normal(0.0, 1.0), 1.0) == pytest.approx(expected)


def _t2_cdf(z):
    # Student-t with 2 degrees of freedom has the closed-form CDF ½ + z / (2√(2 + z²)).
    return 0.5 + z / (2 * math.sqrt(2 + z * z))


def _integrated_crps(cdf, y, lo, hi, n):
    # ∫ (F(x) − 1{x ≥ y})² dx by Simpson's rule on [lo, y] and [y, hi].
    def simpson(f, a, b):
        h = (b - a) / n
        total = f(a) + f(b)
        total += sum((4 if k % 2 else 2) * f(a + k * h) for k in range(1, n))
        return total * h / 3

    return simpson(lambda x: cdf(x) ** 2, lo, y) + simpson(lambda x: (1 - cdf(x)) ** 2, y, hi)


@pytest.mark.parametrize("z", [0.0, 0.7, -1.9])
def test_student_t_crps_matches_numerical_integration_of_its_closed_form_cdf(z):
    # Truncating at ±400 leaves a tail of about 2·∫_400^∞ 1/(4x⁴) dx ≈ 3e-9.
    reference = _integrated_crps(_t2_cdf, z, -400.0, 400.0, 400_000)
    assert _crps_one(StudentT(0.0, 1.0, 2.0), z) == pytest.approx(reference, abs=1e-6)


def test_student_t_crps_scales_with_scale_and_tends_to_normal():
    assert _crps_one(StudentT(1.0, 3.0, 2.0), 1.0 + 3.0 * 0.7) == pytest.approx(
        3.0 * _crps_one(StudentT(0.0, 1.0, 2.0), 0.7)
    )
    assert _crps_one(StudentT(0.0, 1.0, 1e5), 0.4) == pytest.approx(
        _crps_one(Normal(0.0, 1.0), 0.4), abs=1e-4
    )


def test_student_t_crps_needs_more_than_one_degree_of_freedom():
    with pytest.raises(ValueError, match="df > 1"):
        _crps_one(StudentT(0.0, 1.0, 1.0), 0.0)


def test_crps_panel_weights_each_symbol_day_equally():
    # Single-sample ensembles score |x − y|: 1, 3, 10. Groups d1, d1, d2.
    # d1 mean = 2, d2 mean = 10; symbol-day mean = (2 + 10)/2 = 6 (an origin mean would be 14/3).
    panel = crps_scores(
        [Ensemble((0.0,))] * 3, [1.0, 3.0, 10.0], ["d1", "d1", "d2"], ensemble_estimator="nrg"
    )
    assert panel["available"] is True
    assert panel["score"] == "crps"
    assert panel["n_origins"] == 3 and panel["n_groups"] == 2
    assert panel["per_origin"] == pytest.approx([1.0, 3.0, 10.0])
    assert panel["mean"] == pytest.approx(6.0)
    assert panel["ensemble_estimator"] == "nrg"
    json.dumps(panel)


def test_crps_panel_validates_inputs():
    with pytest.raises(ValueError, match="length"):
        crps_scores([Normal(0, 1)], [0.0, 1.0], ["g"], ensemble_estimator="nrg")
    with pytest.raises(ValueError, match="finite"):
        crps_scores([Normal(0, 1)], [math.nan], ["g"], ensemble_estimator="nrg")
    with pytest.raises(ValueError, match="predictive"):
        crps_scores([0.5], [0.0], ["g"], ensemble_estimator="nrg")
    assert _unavailable(crps_scores([], [], [], ensemble_estimator="nrg"))


# ------------------------------------------------------------------ M-11 skill / M-15 baseline


def _single_sample_panel(errors, groups):
    return crps_scores(
        [Ensemble((0.0,))] * len(errors), list(errors), list(groups), ensemble_estimator="nrg"
    )


def test_crps_skill_against_a_baseline():
    # model errors (1, 3), baseline (2, 6), groups a, b: means 2 and 4.
    # skill = 1 − 2/4 = 0.5; difference = −2; per-origin differences (−1, −3).
    result = versus_baseline(_single_sample_panel([1, 3], "ab"), _single_sample_panel([2, 6], "ab"))
    assert result["skill"] == pytest.approx(0.5)
    assert result["difference"] == pytest.approx(-2.0)
    assert result["per_origin_difference"] == pytest.approx([-1.0, -3.0])
    assert result["model_mean"] == pytest.approx(2.0)
    assert result["baseline_mean"] == pytest.approx(4.0)


def test_skill_is_unavailable_for_a_zero_baseline_score():
    result = versus_baseline(_single_sample_panel([1], "a"), _single_sample_panel([0], "a"))
    assert _unavailable(result["skill"])
    assert result["difference"] == pytest.approx(1.0)


def test_versus_baseline_refuses_mismatched_panels():
    with pytest.raises(ValueError, match="origins"):
        versus_baseline(_single_sample_panel([1, 2], "ab"), _single_sample_panel([1, 2], "aa"))
    with pytest.raises(ValueError, match="score"):
        versus_baseline(_single_sample_panel([1], "a"), qlike_scores([1.0], [1.0], ["a"]))
    with pytest.raises(ValueError, match="unavailable"):
        versus_baseline(_single_sample_panel([], ""), _single_sample_panel([], ""))


def test_qlike_by_hand():
    # L(σ², h) = ln h + σ²/h: (h=1, σ²=1) → 1; (h=2, σ²=1) → ln 2 + 0.5; (h=e, σ²=0) → 1.
    panel = qlike_scores([1.0, 2.0, math.e], [1.0, 1.0, 0.0], ["a", "b", "c"])
    assert panel["score"] == "qlike"
    assert panel["per_origin"] == pytest.approx([1.0, math.log(2) + 0.5, 1.0])
    assert panel["mean"] == pytest.approx((2.0 + math.log(2) + 0.5) / 3)


def test_qlike_against_an_ewma_baseline_reports_a_difference_not_a_ratio():
    model = qlike_scores([1.0], [1.0], ["a"])
    baseline = qlike_scores([2.0], [1.0], ["a"])
    result = versus_baseline(model, baseline)
    assert result["difference"] == pytest.approx(1.0 - (math.log(2) + 0.5))
    assert _unavailable(result["skill"])


def test_qlike_validates_variances():
    with pytest.raises(ValueError, match="predicted variance"):
        qlike_scores([0.0], [1.0], ["a"])
    with pytest.raises(ValueError, match="realized variance"):
        qlike_scores([1.0], [-1.0], ["a"])
    with pytest.raises(ValueError, match="length"):
        qlike_scores([1.0], [1.0, 2.0], ["a"])
    assert _unavailable(qlike_scores([], [], []))


# ------------------------------------------------------------------ M-12 calibration


def test_pit_of_parametric_marginals():
    # Through calibration's per-origin PIT. Cauchy (t with 1 df): F(1) = ½ + atan(1)/π = 0.75.
    # t with 2 df: F(1) = ½ + 1/(2√3). N(0, 1): Φ(0) = 0.5. Location-scale: (3 − 1)/2 = 1.
    forecasts = [
        StudentT(0.0, 1.0, 1.0),
        StudentT(0.0, 1.0, 1.0),
        StudentT(0.0, 1.0, 2.0),
        StudentT(1.0, 2.0, 1.0),
        Normal(0.0, 1.0),
        StudentT(0.0, 1.0, 7.0),
    ]
    targets = [1.0, -1.0, 1.0, 3.0, 0.0, 0.0]
    result = _calibration(forecasts, targets, list("abcdef"), "ecdf_mid")
    assert result["per_origin_pit"] == pytest.approx(
        [0.75, 0.25, 0.5 + 1 / (2 * math.sqrt(3)), 0.75, 0.5, 0.5]
    )


def test_student_t_cdf_far_in_the_tail():
    # Cauchy: F(−100) = ½ + atan(−100)/π.
    result = _calibration([StudentT(0.0, 1.0, 1.0)], [-100.0], ["a"], "ecdf_mid")
    assert result["per_origin_pit"][0] == pytest.approx(0.5 + math.atan(-100.0) / math.pi)


def test_incomplete_beta_refuses_rather_than_return_an_unconverged_value():
    # The Student-t CDF always calls it with b = ½, which converges; huge symmetric
    # arguments do not, and must raise instead of returning a partial fraction.
    from liq.metrics.forecast_scoring import _betacf

    with pytest.raises(ArithmeticError, match="converge"):
        _betacf(1e10, 1e10, 0.5)


@pytest.mark.parametrize("z", [1.5, -3.0])
def test_student_t_cdf_at_the_largest_accepted_df_matches_the_normal(z):
    # Both continued-fraction branches; t and normal differ by O(1/df) = 1e-10 here.
    t = _calibration([StudentT(0.0, 1.0, 1e10)], [z], ["a"], "ecdf_mid")["per_origin_pit"][0]
    normal = _calibration([Normal(0.0, 1.0)], [z], ["a"], "ecdf_mid")["per_origin_pit"][0]
    assert t == pytest.approx(normal, abs=1e-9)


def test_student_t_refuses_df_beyond_its_accurate_range():
    with pytest.raises(ValueError, match="Normal"):
        StudentT(0.0, 1.0, 1e11)


def test_calibration_refuses_a_non_marginal_forecast():
    with pytest.raises(ValueError, match="predictive"):
        _calibration([0.5], [0.0], ["a"], "ecdf_mid")


def test_ensemble_pit_rules_by_hand():
    # samples (1, 2, 2, 4). y = 2: #< = 1, #= = 2.
    #   ecdf_mid = (1 + ½·2)/4 = 0.5; rank_mid = (1 + ½·2 + ½)/5 = 0.5.
    # y = 0: ecdf_mid 0, rank_mid 0.5/5 = 0.1. y = 5: ecdf_mid 1, rank_mid 4.5/5 = 0.9.
    ens = Ensemble((1.0, 2.0, 2.0, 4.0))
    ecdf = _calibration([ens] * 3, [2.0, 0.0, 5.0], "abc", "ecdf_mid")
    rank = _calibration([ens] * 3, [2.0, 0.0, 5.0], "abc", "rank_mid")
    assert ecdf["per_origin_pit"] == pytest.approx([0.5, 0.0, 1.0])
    assert rank["per_origin_pit"] == pytest.approx([0.5, 0.1, 0.9])


def _calibration(forecasts, targets, groups, rule, n_bins=2):
    return calibration(
        forecasts,
        list(targets),
        list(groups),
        ensemble_pit=rule,
        n_bins=n_bins,
        central_levels=(0.5, 0.9),
        tail_probability=0.01,
    )


def test_calibration_panel_by_hand_with_symbol_day_weights():
    # Ensemble (1, 2, 3, 4), ecdf_mid; targets 2.5, 2.5, 4.5, 0.5 → PIT 0.5, 0.5, 1.0, 0.0.
    # Groups a, a, a, b → weights 1/6, 1/6, 1/6, 1/2.
    # Two bins [0, ½) and [½, 1]: bin 0 holds PIT 0.0 (½), bin 1 the rest (½) → deviation 0.
    # 50% interval [0.25, 0.75] and 90% interval [0.05, 0.95] cover the two 0.5s: 1/3.
    # Lower 1% tail (PIT < 0.01): ½. Upper 1% tail (PIT > 0.99): 1/6.
    result = _calibration(
        [Ensemble((1.0, 2.0, 3.0, 4.0))] * 4, [2.5, 2.5, 4.5, 0.5], "aaab", "ecdf_mid"
    )
    assert result["available"] is True
    assert result["histogram"] == pytest.approx([0.5, 0.5])
    assert result["total_variation_from_uniform"] == pytest.approx(0.0)
    assert result["max_abs_deviation_from_uniform"] == pytest.approx(0.0)
    assert result["central_coverage"] == {"0.5": pytest.approx(1 / 3), "0.9": pytest.approx(1 / 3)}
    assert result["lower_tail_share"] == pytest.approx(0.5)
    assert result["upper_tail_share"] == pytest.approx(1 / 6)
    assert result["tail_probability"] == 0.01
    assert result["n_bins"] == 2
    json.dumps(result)


def test_calibration_histogram_deviation_by_hand():
    # Equal weights; PIT 0.5, 0.5, 1.0, 0.0 in 2 bins → shares ¼, ¾.
    # Total variation = ½(|¼ − ½| + |¾ − ½|) = ¼; max abs deviation = ¼.
    # Four bins: [0, ¼) gets 0.0, [½, ¾) gets both 0.5s, [¾, 1] gets 1.0 → ¼, 0, ½, ¼.
    forecasts = [Ensemble((1.0, 2.0, 3.0, 4.0))] * 4
    targets = [2.5, 2.5, 4.5, 0.5]
    two = _calibration(forecasts, targets, "abcd", "ecdf_mid")
    four = _calibration(forecasts, targets, "abcd", "ecdf_mid", n_bins=4)
    assert two["histogram"] == pytest.approx([0.25, 0.75])
    assert two["total_variation_from_uniform"] == pytest.approx(0.25)
    assert two["max_abs_deviation_from_uniform"] == pytest.approx(0.25)
    assert four["histogram"] == pytest.approx([0.25, 0.0, 0.5, 0.25])
    assert four["total_variation_from_uniform"] == pytest.approx(0.25)


def test_calibration_validates_settings():
    args = ([Normal(0, 1)], [0.0], ["a"])
    good = {
        "ensemble_pit": "ecdf_mid",
        "n_bins": 2,
        "central_levels": (0.5,),
        "tail_probability": 0.01,
    }
    for bad, match in [
        ({"ensemble_pit": "randomized"}, "ensemble_pit"),
        ({"n_bins": 0}, "n_bins"),
        ({"central_levels": (1.0,)}, "central"),
        ({"central_levels": ()}, "central"),
        ({"tail_probability": 0.5}, "tail_probability"),
    ]:
        with pytest.raises(ValueError, match=match):
            calibration(*args, **{**good, **bad})
    assert _unavailable(calibration([], [], [], **good))


# ------------------------------------------------------------------ M-16 energy score


def _energy(forecasts, targets, groups, *, exponent=1.0, estimator="nrg", labels=("h1", "h6")):
    return energy_scores(
        forecasts,
        targets,
        groups,
        target_vector=labels,
        output_method="shared_bar_rollouts",
        exponent=exponent,
        ensemble_estimator=estimator,
    )


def test_energy_score_by_hand():
    # samples (0, 0) and (3, 4), y = (0, 0): norms 0 and 5; pairwise ΣΣ‖x_i − x_j‖ = 10.
    # β = 1, nrg: 2.5 − 10/8 = 1.25; fair: 2.5 − 10/4 = 0.
    # β = ½, nrg: √5/2 − 2√5/8 = √5/4.
    forecast = [JointEnsemble(((0.0, 0.0), (3.0, 4.0)))]
    assert _energy(forecast, [(0.0, 0.0)], ["a"])["mean"] == pytest.approx(1.25)
    assert _energy(forecast, [(0.0, 0.0)], ["a"], estimator="fair")["mean"] == pytest.approx(0.0)
    half = _energy(forecast, [(0.0, 0.0)], ["a"], exponent=0.5)
    assert half["mean"] == pytest.approx(math.sqrt(5) / 4)
    assert half["score"] == "energy"
    assert half["output_method"] == "shared_bar_rollouts"
    assert half["target_vector"] == ["h1", "h6"]
    assert half["exponent"] == 0.5
    json.dumps(half)


def test_one_dimensional_energy_score_equals_crps():
    forecast = [JointEnsemble(((4.0,), (1.0,), (2.0,)))]
    assert _energy(forecast, [(3.0,)], ["a"], labels=("h1",))["mean"] == pytest.approx(2 / 3)


def test_energy_score_refuses_independent_marginals():
    marginals = [(Normal(0, 1), Normal(0, 1))]
    with pytest.raises(ValueError, match="independent marginals"):
        _energy(marginals, [(0.0, 0.0)], ["a"])
    with pytest.raises(ValueError, match="independent marginals"):
        _energy([Ensemble((0.0, 1.0))], [(0.0, 0.0)], ["a"])
    with pytest.raises(ValueError, match="output_method"):
        energy_scores(
            [JointEnsemble(((0.0, 0.0),))],
            [(0.0, 0.0)],
            ["a"],
            target_vector=("h1", "h6"),
            output_method="independent_marginals",
            exponent=1.0,
            ensemble_estimator="nrg",
        )


def test_energy_score_validates_shapes_and_exponent():
    forecast = [JointEnsemble(((0.0, 0.0), (3.0, 4.0)))]
    with pytest.raises(ValueError, match="dimension"):
        _energy(forecast, [(0.0,)], ["a"])
    with pytest.raises(ValueError, match="target_vector"):
        _energy(forecast, [(0.0, 0.0)], ["a"], labels=("h1",))
    with pytest.raises(ValueError, match="finite"):
        _energy(forecast, [(0.0, math.nan)], ["a"])
    for exponent in (0.0, 2.0):
        with pytest.raises(ValueError, match="exponent"):
            _energy(forecast, [(0.0, 0.0)], ["a"], exponent=exponent)
    with pytest.raises(ValueError, match="two samples"):
        _energy([JointEnsemble(((0.0, 0.0),))], [(0.0, 0.0)], ["a"], estimator="fair")
    assert _unavailable(_energy([], [], []))


# ------------------------------------------------------------------ M-14 directional skill


def _o(prediction, target, cross_section, group):
    return DirectionalOrigin(prediction, target, cross_section, group)


# Cross-section t1: predictions rank (1, 2, 3), targets rank (3, 1, 2): Σd² = 6, ρ = 1 − 36/24 = −0.5.
# Cross-section t2: both rank (1, 2): ρ = 1. Mean rank IC = (−0.5 + 1)/2 = 0.25.
# Cross-section t3 has one origin and t4 constant predictions: both excluded and counted.
PANEL = [
    _o(0.1, 0.3, "t1", "a"),
    _o(0.2, 0.1, "t1", "b"),
    _o(0.3, 0.2, "t1", "c"),
    _o(1.0, -1.0, "t2", "a"),
    _o(2.0, 5.0, "t2", "b"),
    _o(1.0, 1.0, "t3", "a"),
    _o(0.5, 1.0, "t4", "b"),
    _o(0.5, 2.0, "t4", "c"),
]


def _directional(panel, placebos=(), ties="average", zero_sign="exclude"):
    return directional_skill(panel, list(placebos), ties=ties, zero_sign=zero_sign)


def test_rank_ic_by_hand_with_excluded_cross_sections():
    result = _directional(PANEL)
    ic = result["rank_ic"]
    assert ic["mean"] == pytest.approx(0.25)
    assert ic["per_cross_section"] == {"t1": pytest.approx(-0.5), "t2": pytest.approx(1.0)}
    assert ic["n_cross_sections"] == 2
    assert ic["n_excluded_cross_sections"] == 2
    assert result["ties"] == "average"
    json.dumps(result)


def test_rank_ic_tie_rules_by_hand():
    # Predictions (1, 1, 2, 3) against targets ranked (1, 2, 3, 4).
    # average ranks (1.5, 1.5, 3, 4): cov 4.5, var 4.5 and 5 → ρ = 4.5/√22.5.
    # min ranks (1, 1, 3, 4): cov 5.5, var 6.75 and 5 → ρ = 5.5/√33.75.
    # dense ranks (1, 1, 2, 3): cov 3.5, var 2.75 and 5 → ρ = 3.5/√13.75.
    # max ranks (2, 2, 3, 4) are dense + 1, so ρ is the same 3.5/√13.75.
    # ordinal ranks keep input order among ties: (1, 2, 3, 4) → ρ = 1.
    panel = [_o(p, t, "t", g) for p, t, g in zip((1, 1, 2, 3), (1, 2, 3, 4), "abcd", strict=True)]
    expected = {
        "average": 4.5 / math.sqrt(22.5),
        "min": 5.5 / math.sqrt(33.75),
        "dense": 3.5 / math.sqrt(13.75),
        "max": 3.5 / math.sqrt(13.75),
        "ordinal": 1.0,
    }
    for ties, value in expected.items():
        assert _directional(panel, ties=ties)["rank_ic"]["mean"] == pytest.approx(value)
    with pytest.raises(ValueError, match="ties"):
        _directional(panel, ties="random")


HIT_PANEL = [
    _o(1.0, 2.0, "t", "a"),  # hit
    _o(-1.0, 1.0, "t", "a"),  # miss
    _o(2.0, 0.5, "u", "b"),  # hit
    _o(0.0, 3.0, "u", "b"),  # zero prediction
]


def test_sign_hit_rate_zero_rules_by_hand():
    # exclude: keep three origins; groups a, a, b → weights ¼, ¼, ½ → hits ¼ + ½ = 0.75.
    # miss: weights ¼ each; hits at origins 1 and 3 → 0.5.  half: 0.5 + ¼·½ = 0.625.
    exclude = _directional(HIT_PANEL, zero_sign="exclude")["hit_rate"]
    assert exclude["value"] == pytest.approx(0.75)
    assert exclude["n_zero_sign"] == 1
    assert _directional(HIT_PANEL, zero_sign="miss")["hit_rate"]["value"] == pytest.approx(0.5)
    assert _directional(HIT_PANEL, zero_sign="half")["hit_rate"]["value"] == pytest.approx(0.625)
    with pytest.raises(ValueError, match="zero_sign"):
        _directional(HIT_PANEL, zero_sign="coin")


def test_hit_rate_unavailable_when_every_origin_has_a_zero_sign():
    result = _directional([_o(0.0, 1.0, "t", "a"), _o(1.0, 0.0, "t", "b")])
    assert _unavailable(result["hit_rate"]["value"])


def test_rank_ic_unavailable_when_no_cross_section_qualifies():
    result = _directional([_o(1.0, 1.0, "t", "a")])
    assert _unavailable(result["rank_ic"]["mean"])
    assert _unavailable(result["placebo"]["rank_ic_n_at_or_above"])


def test_directional_skill_against_placebo_panels():
    # Placebo 1 re-pairs t2 so its IC is −1: mean (−0.5 − 1)/2 = −0.75 < 0.25.
    # Placebo 2 equals the real panel: 0.25, counted as at or above.
    # Placebo hit rates: the real panel's is checked against the same count.
    placebo_low = [*PANEL[:3], _o(1.0, 5.0, "t2", "a"), _o(2.0, -1.0, "t2", "b")]
    result = _directional(PANEL, [placebo_low, PANEL])
    placebo = result["placebo"]
    assert placebo["n_panels"] == 2
    assert placebo["rank_ic"] == pytest.approx([-0.75, 0.25])
    assert placebo["rank_ic_n_at_or_above"] == 1
    real_hit = result["hit_rate"]["value"]
    assert placebo["hit_rate"][1] == pytest.approx(real_hit)
    assert placebo["hit_rate_n_at_or_above"] == sum(v >= real_hit for v in placebo["hit_rate"])


def test_directional_skill_validates_and_handles_empty_panels():
    with pytest.raises(ValueError, match="finite"):
        DirectionalOrigin(math.nan, 0.0, "t", "a")
    result = _directional([])
    assert _unavailable(result)


# ------------------------------------------------------------------ M-10 bits per bar


def test_bits_per_bar_by_hand():
    # Per-token NLL ln 2 nats = 1 bit. Bars of 2 and 1 tokens → 2 and 1 bits; mean 1.5.
    ln2 = math.log(2)
    result = bits_per_bar([[ln2, ln2], [ln2]], comparability_key="fields-x/quant-y")
    assert result["per_bar_bits"] == pytest.approx([2.0, 1.0])
    assert result["mean_bits_per_bar"] == pytest.approx(1.5)
    assert result["comparability_key"] == "fields-x/quant-y"
    assert result["n_bars"] == 2
    json.dumps(result)


def test_bits_per_bar_validates_inputs():
    with pytest.raises(ValueError, match="token"):
        bits_per_bar([[]], comparability_key="k")
    with pytest.raises(ValueError, match="negative log-likelihood"):
        bits_per_bar([[-0.1]], comparability_key="k")
    with pytest.raises(ValueError, match="negative log-likelihood"):
        bits_per_bar([[math.inf]], comparability_key="k")
    with pytest.raises(ValueError, match="comparability_key"):
        bits_per_bar([[0.1]], comparability_key="")
    assert _unavailable(bits_per_bar([], comparability_key="k"))


def test_bits_per_bar_difference_refuses_different_field_sets_or_quantizations():
    ln2 = math.log(2)
    a = bits_per_bar([[ln2, ln2], [ln2]], comparability_key="k1")
    b = bits_per_bar([[ln2], [ln2]], comparability_key="k1")
    other = bits_per_bar([[ln2], [ln2]], comparability_key="k2")
    same = bits_per_bar_difference(a, b)
    assert same["difference"] == pytest.approx(0.5)
    assert same["per_bar_difference"] == pytest.approx([1.0, 0.0])
    refused = bits_per_bar_difference(a, other)
    assert _unavailable(refused)
    assert "k1" in refused["reason"] and "k2" in refused["reason"]
    with pytest.raises(ValueError, match="bars"):
        bits_per_bar_difference(a, bits_per_bar([[ln2]], comparability_key="k1"))
    assert _unavailable(bits_per_bar_difference(bits_per_bar([], comparability_key="k1"), b))


# ------------------------------------------------------------------ M-13(a) disagreement


def test_before_repair_disagreement_share_by_hand():
    # Bars with disagreeing derived atoms before repair: 2 of 4.
    result = derived_disagreement(before_repair=[0, 2, 0, 1], after_repair=[0, 0, 0, 0])
    assert result["before_repair_share"] == pytest.approx(0.5)
    assert result["n_bars"] == 4
    assert result["after_repair_checked_zero"] is True


def test_after_repair_disagreement_is_checked_not_scored():
    with pytest.raises(ValueError, match="after repair"):
        derived_disagreement(before_repair=[1], after_repair=[1])
    with pytest.raises(ValueError, match="non-negative"):
        derived_disagreement(before_repair=[-1], after_repair=[0])
    assert _unavailable(derived_disagreement(before_repair=[], after_repair=[]))


# ------------------------------------------------------------------ applicability


def test_token_arms_have_every_forecast_metric():
    table = metric_applicability("A", variance_target_registered=False)
    assert set(table) == {f"M-{n}" for n in range(10, 17)}
    assert all(cell == {"applicable": True} for cell in table.values())


def test_rollout_arm_lacks_m10_with_a_reason():
    table = metric_applicability("D", variance_target_registered=False)
    assert table["M-10"]["applicable"] is False and table["M-10"]["reason"]
    assert all(table[f"M-{n}"] == {"applicable": True} for n in range(11, 17))


def test_direct_head_arm_applicability():
    table = metric_applicability("E", variance_target_registered=False)
    for metric in ("M-10", "M-13", "M-15"):
        assert table[metric]["applicable"] is False and table[metric]["reason"]
    for metric in ("M-11", "M-12", "M-14", "M-16"):
        assert table[metric] == {"applicable": True}
    registered = metric_applicability("E", variance_target_registered=True)
    assert registered["M-15"] == {"applicable": True}
    json.dumps(table)


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="arm"):
        metric_applicability("F", variance_target_registered=False)


# ------------------------------------------------------------------ distributions with atoms


def _t3_cdf(z):
    # Student-t with 3 degrees of freedom: ½ + (1/π)(z/(√3(1 + z²/3)) + atan(z/√3)).
    return 0.5 + (z / (math.sqrt(3) * (1 + z * z / 3)) + math.atan(z / math.sqrt(3))) / math.pi


def _integrated_crps_with_jumps(cdf, y, breaks, lo, hi, n):
    # ∫ (F(x) − 1{x ≥ y})² dx by Simpson's rule on each piece between the sorted
    # breakpoints (the target and every jump of F), so no piece straddles a jump.
    edges = sorted({lo, hi, y, *breaks})

    def simpson(f, a, b):
        h = (b - a) / n
        total = f(a) + f(b)
        total += sum((4 if k % 2 else 2) * f(a + k * h) for k in range(1, n))
        return total * h / 3

    total = 0.0
    for a, b in itertools.pairwise(edges):
        mid = (a + b) / 2
        step = 1.0 if mid >= y else 0.0
        # Evaluate F from inside the piece so the value at a jump is the one-sided limit.
        inner_lo, inner_hi = a + (b - a) * 1e-12, b - (b - a) * 1e-12
        total += simpson(
            lambda x, lo=inner_lo, hi=inner_hi, s=step: (cdf(min(max(x, lo), hi)) - s) ** 2, a, b
        )
    return total


def _zero_inflated_cdf(pi, base_cdf, loc=0.0, scale=1.0):
    return lambda x: pi * (x >= 0) + (1 - pi) * base_cdf((x - loc) / scale)


@pytest.mark.parametrize(
    ("pi", "df_cdf", "df", "loc", "scale", "y"),
    [
        (0.465, _t2_cdf, 2.0, 0.0, 1.0, 0.0),
        (0.465, _t2_cdf, 2.0, 0.0, 1.0, 1.3),
        (0.3, _t3_cdf, 3.0, 0.2, 0.7, -0.9),
        (0.3, _t3_cdf, 3.0, 0.2, 0.7, 0.0),
        (0.9, _t3_cdf, 3.0, -0.5, 2.0, 2.5),
    ],
)
def test_zero_inflated_student_t_crps_matches_numerical_integration(pi, df_cdf, df, loc, scale, y):
    # Truncation at ±400 leaves under 1e-8 for 2 df (tails ~ (1−π)²/(16x⁴)·scale⁴), far less for 3.
    cdf = _zero_inflated_cdf(pi, df_cdf, loc, scale)
    reference = _integrated_crps_with_jumps(cdf, y, [0.0], -400.0, 400.0, 200_000)
    forecast = ZeroInflated(pi, StudentT(loc, scale, df))
    assert _crps_one(forecast, y) == pytest.approx(reference, abs=1e-7)


def test_zero_inflated_crps_at_its_limits():
    t = StudentT(0.1, 1.5, 4.0)
    assert _crps_one(ZeroInflated(0.0, t), 0.8) == pytest.approx(_crps_one(t, 0.8), abs=1e-15)
    # A point mass at 0 scores |y|.
    assert _crps_one(ZeroInflated(1.0, t), -0.8) == pytest.approx(0.8)
    assert _crps_one(ZeroInflated(1.0, t), 0.0) == 0.0


def test_zero_inflated_formula_by_hand_with_an_empirical_base():
    # π = ½ on 0, base G = atoms (−1, 1) at ½ each; y = 1.
    # A(1) = ½·2 + ½·0 = 1; A(0) = 1; B = E|X − X′| = ½·2 = 1.
    # CRPS = ½·1 + ½·1 − ¼·1 − ½·¼·1 = 0.625.
    # The same law as atoms (−1, 0, 1) with probabilities (¼, ½, ¼):
    # Σw|x − 1| = ¼·2 + ½·1 = 1; ½ΣΣ = ¼·½·1 + ¼·¼·2 + ½·¼·1 = 3/8; 1 − 3/8 = 0.625.
    base = WeightedEmpirical((-1.0, 1.0), (1.0, 1.0))
    merged = WeightedEmpirical((-1.0, 0.0, 1.0), (0.25, 0.5, 0.25))
    assert _crps_one(ZeroInflated(0.5, base), 1.0) == pytest.approx(0.625)
    assert _crps_one(merged, 1.0) == pytest.approx(0.625)
    for y in (-2.0, -1.0, -0.3, 0.0, 0.4, 3.0):
        assert _crps_one(ZeroInflated(0.5, base), y) == pytest.approx(_crps_one(merged, y))


def test_weighted_empirical_crps_by_hand_and_against_a_replicated_ensemble():
    # Atoms (0, 1, 3), weights (1, 2, 1) → (¼, ½, ¼); y = 2.
    # Σw|x − y| = ¼·2 + ½·1 + ¼·1 = 1.25.
    # ½ΣΣ = ¼·½·1 + ¼·¼·3 + ½·¼·2 = 9/16; CRPS = 1.25 − 0.5625 = 0.6875.
    forecast = WeightedEmpirical((3.0, 0.0, 1.0), (1.0, 1.0, 2.0))
    assert _crps_one(forecast, 2.0) == pytest.approx(0.6875)
    ensemble = Ensemble((0.0, 1.0, 1.0, 3.0))
    for y in (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 7.0):
        assert _crps_one(forecast, y) == pytest.approx(_crps_one(ensemble, y, "nrg"))


def _step_cdf_crps(atoms, probs, y):
    # Exact ∫(F(x) − 1{x ≥ y})² dx for a step CDF: F is constant between sorted
    # breakpoints, so each piece is its length times a constant square.
    edges = sorted({*atoms, y})
    total = 0.0
    for a, b in itertools.pairwise(edges):
        f = sum(p for x, p in zip(atoms, probs, strict=True) if x <= a)
        total += (b - a) * (f - (1.0 if a >= y else 0.0)) ** 2
    return total


@pytest.mark.parametrize("y", [-3.0, -0.25, 0.0, 0.6, 1.1, 2.0, 9.0])
def test_weighted_empirical_crps_matches_integration_of_its_step_cdf(y):
    atoms = (0.0, -1.5, 0.6, 2.0, 0.0, 0.6)  # ties and a zero atom included
    weights = (3.0, 1.0, 0.5, 2.5, 1.0, 2.0)
    probs = [w / sum(weights) for w in weights]
    forecast = WeightedEmpirical(atoms, weights)
    assert _crps_one(forecast, y) == pytest.approx(_step_cdf_crps(atoms, probs, y), abs=1e-14)


def test_scaled_empirical_equals_the_empirical_of_scaled_atoms():
    innovations = WeightedEmpirical((0.0, -1.5, 0.6, 2.0), (3.0, 1.0, 0.5, 2.5))
    scaled_atoms = WeightedEmpirical((0.0, -3.75, 1.5, 5.0), (3.0, 1.0, 0.5, 2.5))
    scaled = ScaledEmpirical(innovations, 2.5)
    for y in (-4.0, 0.0, 1.5, 6.0):
        assert _crps_one(scaled, y) == pytest.approx(_crps_one(scaled_atoms, y))
        assert (
            _calibration([scaled], [y], "a", "nonrandomized")["per_origin_pit_interval"]
            == (_calibration([scaled_atoms], [y], "a", "nonrandomized")["per_origin_pit_interval"])
        )
    zero_inflated = ZeroInflated(0.4, scaled)
    assert _crps_one(zero_inflated, 1.0) == pytest.approx(
        _crps_one(ZeroInflated(0.4, scaled_atoms), 1.0)
    )


def test_atomic_types_reject_bad_parameters():
    with pytest.raises(ValueError, match="atom"):
        WeightedEmpirical((), ())
    with pytest.raises(ValueError, match="length"):
        WeightedEmpirical((0.0, 1.0), (1.0,))
    with pytest.raises(ValueError, match="> 0"):
        WeightedEmpirical((0.0, 1.0), (1.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        WeightedEmpirical((0.0, math.nan), (1.0, 1.0))
    innovations = WeightedEmpirical((0.0,), (1.0,))
    with pytest.raises(ValueError, match="scale"):
        ScaledEmpirical(innovations, 0.0)
    with pytest.raises(ValueError, match="finite"):
        ScaledEmpirical(innovations, math.inf)
    with pytest.raises(ValueError, match="WeightedEmpirical"):
        ScaledEmpirical(Ensemble((0.0,)), 1.0)
    with pytest.raises(ValueError, match="zero_mass"):
        ZeroInflated(1.5, StudentT(0.0, 1.0, 3.0))
    with pytest.raises(ValueError, match="finite"):
        ZeroInflated(math.nan, StudentT(0.0, 1.0, 3.0))
    with pytest.raises(ValueError, match="base"):
        ZeroInflated(0.5, Normal(0.0, 1.0))
    with pytest.raises(ValueError, match="df > 1"):
        _crps_one(ZeroInflated(0.5, StudentT(0.0, 1.0, 1.0)), 0.0)


# ------------------------------------------------------------------ non-randomized PIT


def test_nonrandomized_pit_spreads_a_zero_atom_over_its_jump():
    # π = 0.4 at 0 on a t centred at 0: F(0−) = 0.6·½ = 0.3, F(0) = 0.4 + 0.3 = 0.7.
    # Four bins: [0.3, 0.7] puts (0.5 − 0.3)/0.4 = ½ in bin [0.25, 0.5) and
    # (0.7 − 0.5)/0.4 = ½ in bin [0.5, 0.75).
    # 50% interval [0.25, 0.75] holds all of it; 90% too; tails hold nothing.
    result = _calibration(
        [ZeroInflated(0.4, StudentT(0.0, 1.0, 3.0))], [0.0], "a", "nonrandomized", 4
    )
    assert result["per_origin_pit_interval"] == [pytest.approx([0.3, 0.7])]
    assert result["histogram"] == pytest.approx([0.0, 0.5, 0.5, 0.0])
    assert result["central_coverage"] == {"0.5": pytest.approx(1.0), "0.9": pytest.approx(1.0)}
    assert result["lower_tail_share"] == 0.0 and result["upper_tail_share"] == 0.0
    assert "per_origin_pit" not in result
    json.dumps(result)


def test_nonrandomized_pit_on_twenty_bins_and_off_the_atom():
    # Same forecast, 20 bins: [0.3, 0.7] covers bins 6..13, each 0.05/0.4 = ⅛.
    forecast = ZeroInflated(0.4, StudentT(0.0, 1.0, 3.0))
    result = _calibration([forecast], [0.0], "a", "nonrandomized", 20)
    assert result["histogram"] == pytest.approx([0.0] * 6 + [0.125] * 8 + [0.0] * 6)
    # Off the atom F is continuous: y = 1 → 0.4 + 0.6·F_t3(1), a point.
    point = 0.4 + 0.6 * _t3_cdf(1.0)
    off = _calibration([forecast], [1.0], "a", "nonrandomized", 20)
    assert off["per_origin_pit_interval"] == [pytest.approx([point, point])]
    assert off["histogram"][int(point * 20)] == pytest.approx(1.0)


def test_nonrandomized_histogram_of_a_calibrated_discrete_forecast_is_flat():
    # Atoms (0, 1) at (¼, ¾); outcomes 0 once and 1 three times, as the forecast says.
    # PIT intervals [0, ¼] and [¼, 1]: four bins of ¼ each, total variation 0.
    # A mid-PIT rule would put the three 1s at the point ⅝ and spike bin 2.
    forecast = WeightedEmpirical((0.0, 1.0), (1.0, 3.0))
    result = _calibration([forecast] * 4, [0.0, 1.0, 1.0, 1.0], "abcd", "nonrandomized", 4)
    assert result["histogram"] == pytest.approx([0.25] * 4)
    assert result["total_variation_from_uniform"] == pytest.approx(0.0, abs=1e-15)
    # 50% interval: ¼·overlap([0, ¼], [¼, ¾]) = 0, ¾·(½/¾) = ½. Tails: lower ¼·(0.01/¼) = 0.01.
    assert result["central_coverage"]["0.5"] == pytest.approx(0.5)
    assert result["lower_tail_share"] == pytest.approx(0.01)
    assert result["upper_tail_share"] == pytest.approx(0.01)


def test_nonrandomized_pit_of_points_outside_the_support_and_of_ensembles():
    # Empirical atoms (1, 2): y = 0 → F(0−) = F(0) = 0, the point 0 in bin 0 and the
    # lower tail; y = 5 → the point 1, in the last (closed) bin and the upper tail.
    forecast = WeightedEmpirical((1.0, 2.0), (1.0, 1.0))
    result = _calibration([forecast] * 2, [0.0, 5.0], "ab", "nonrandomized", 4)
    assert result["per_origin_pit_interval"] == [[0.0, 0.0], [1.0, 1.0]]
    assert result["histogram"] == pytest.approx([0.5, 0.0, 0.0, 0.5])
    assert result["lower_tail_share"] == pytest.approx(0.5)
    assert result["upper_tail_share"] == pytest.approx(0.5)
    # Ensemble (1, 2, 2, 4) at y = 2: [F(2−), F(2)] = [¼, ¾].
    ens = _calibration([Ensemble((1.0, 2.0, 2.0, 4.0))], [2.0], "a", "nonrandomized")
    assert ens["per_origin_pit_interval"] == [[0.25, 0.75]]


def test_nonrandomized_pit_equals_the_point_pit_for_continuous_forecasts():
    forecasts = [Normal(0.0, 1.0), StudentT(1.0, 2.0, 1.0), StudentT(0.0, 1.0, 7.0)]
    targets = [0.3, 3.0, -1.2]
    mid = _calibration(forecasts, targets, "abc", "ecdf_mid", 20)
    exact = _calibration(forecasts, targets, "abc", "nonrandomized", 20)
    assert [lo for lo, _ in exact["per_origin_pit_interval"]] == mid["per_origin_pit"]
    for key in ("histogram", "central_coverage", "lower_tail_share", "upper_tail_share"):
        assert exact[key] == mid[key]
    # No seed: identical inputs give identical outputs.
    assert exact == _calibration(forecasts, targets, "abc", "nonrandomized", 20)


def test_mid_pit_rules_refuse_forecasts_with_atoms():
    atomic = [
        WeightedEmpirical((0.0,), (1.0,)),
        ScaledEmpirical(WeightedEmpirical((0.0,), (1.0,)), 1.0),
        ZeroInflated(0.5, StudentT(0.0, 1.0, 3.0)),
    ]
    for forecast in atomic:
        for rule in ("ecdf_mid", "rank_mid"):
            with pytest.raises(ValueError, match="nonrandomized"):
                _calibration([forecast], [0.0], "a", rule)


def test_point_pit_edge_conventions():
    # Off an atom the non-randomized PIT is the point F(y). Atoms (0, 1) with
    # weights (a, b), y = ½: F(½) = a/(a + b), exactly 0.25, 0.01, 0.99 or 0.05 here.
    def point(a, b, n_bins=20):
        return _calibration(
            [WeightedEmpirical((0.0, 1.0), (a, b))], [0.5], "a", "nonrandomized", n_bins
        )

    # Central coverage is closed: PIT 0.25 lies in [0.25, 0.75].
    assert point(1.0, 3.0)["central_coverage"]["0.5"] == 1.0
    # Tails are strict: PIT 0.01 is not below 0.01, PIT 0.99 is not above 0.99.
    assert point(1.0, 99.0)["lower_tail_share"] == 0.0
    assert point(99.0, 1.0)["upper_tail_share"] == 0.0
    # Bins are [a, b): PIT 0.05 falls in [0.05, 0.10), the second of 20.
    assert point(1.0, 19.0)["histogram"][1] == 1.0


# ------------------------------------------------------------------ batch CRPS


def _batch_inputs(n):
    # Deterministic arithmetic sequences, including targets on atoms, at 0 and far out.
    targets = [((i * 37) % 201 - 100) / 40 for i in range(n)] + [0.0, 1e6, -1e6]
    scales = [0.5 + (i % 13) / 10 for i in range(len(targets))]
    locs = [((i * 11) % 7 - 3) / 8 for i in range(len(targets))]
    groups = [(i // 5, i % 3) for i in range(len(targets))]
    return targets, scales, locs, groups


@pytest.mark.parametrize("df", [1.5, 2.0, 4.0, 30.0, 1e10])
def test_student_t_batch_is_bit_identical_to_the_per_origin_path(df):
    targets, scales, locs, groups = _batch_inputs(400)
    per_origin = crps_scores(
        [StudentT(m, s, df) for m, s in zip(locs, scales, strict=True)],
        targets,
        groups,
        ensemble_estimator="nrg",
    )
    batch = crps_scores_student_t(locs=locs, scales=scales, df=df, targets=targets, groups=groups)
    assert batch["per_origin"] == per_origin["per_origin"]  # exact float equality
    assert batch["mean"] == per_origin["mean"]
    assert {k: v for k, v in per_origin.items() if k != "ensemble_estimator"} == batch
    json.dumps(batch)


def test_scaled_empirical_batch_is_bit_identical_to_the_per_origin_path():
    targets, scales, _, groups = _batch_inputs(400)
    atoms = tuple(((j * 53) % 41 - 20) / 8 for j in range(300)) + (0.0, 0.0)
    innovations = WeightedEmpirical(atoms, tuple(1.0 + (j % 5) for j in range(len(atoms))))
    targets += [a * s for a, s in zip(atoms[:50], scales, strict=False)]  # exactly on atoms
    scales = scales + scales[:50]
    groups = groups + groups[:50]
    per_origin = crps_scores(
        [ScaledEmpirical(innovations, s) for s in scales], targets, groups, ensemble_estimator="nrg"
    )
    batch = crps_scores_scaled_empirical(
        innovations=innovations, scales=scales, targets=targets, groups=groups
    )
    assert batch["per_origin"] == per_origin["per_origin"]
    assert batch["mean"] == per_origin["mean"]
    assert {k: v for k, v in per_origin.items() if k != "ensemble_estimator"} == batch


def test_batch_crps_validates_like_the_per_origin_types():
    one = {"targets": [0.0], "groups": ["g"]}
    for bad, match in [
        ({"scales": [0.0]}, "scale"),
        ({"scales": [math.inf]}, "finite"),
        ({"locs": [math.nan]}, "finite"),
        ({"df": 1.0}, "df > 1"),
        ({"df": 1e11}, "Normal"),
        ({"df": math.nan}, "finite"),
        ({"locs": [0.0, 0.0]}, "length"),
        ({"targets": [math.nan]}, "finite"),
    ]:
        with pytest.raises(ValueError, match=match):
            crps_scores_student_t(**{"locs": [0.0], "scales": [1.0], "df": 3.0, **one, **bad})
    innovations = WeightedEmpirical((0.0, 1.0), (1.0, 1.0))
    for bad, match in [
        ({"scales": [-1.0]}, "scale"),
        ({"scales": [1.0, 1.0]}, "length"),
        ({"innovations": Ensemble((0.0,))}, "WeightedEmpirical"),
    ]:
        with pytest.raises(ValueError, match=match):
            crps_scores_scaled_empirical(
                **{"innovations": innovations, "scales": [1.0], **one, **bad}
            )
    empty = {"targets": [], "groups": []}
    assert _unavailable(crps_scores_student_t(locs=[], scales=[], df=3.0, **empty))
    assert _unavailable(crps_scores_scaled_empirical(innovations=innovations, scales=[], **empty))


# ------------------------------------------------------------------ M-12 cell value over seeds


def _seed_calibrations():
    # Atoms (0, 1) with weights (a, b), y = ½ → point PIT a/(a + b); atoms (1, 2) → PIT 0.
    # Two origins (groups a, b, weight ½ each), four bins.
    # Seed 1: PIT ¼, ¾ → bins [0, ½, 0, ½]: TV ½, max ¼; central 50% and 90% hold both: 1, 1.
    # Seed 2: PIT ½, ½ → [0, 0, 1, 0]: TV ¾, max ¾; central 1, 1.
    # Seed 3: PIT 0, ½ → [½, 0, ½, 0]: TV ½, max ¼; central ½, ½; lower tail ½.
    def w(a, b):
        return WeightedEmpirical((0.0, 1.0), (a, b))

    seeds = [
        [w(1.0, 3.0), w(3.0, 1.0)],
        [w(1.0, 1.0), w(1.0, 1.0)],
        [WeightedEmpirical((1.0, 2.0), (1.0, 1.0)), w(1.0, 1.0)],
    ]
    return [_calibration(f, [0.5, 0.5], "ab", "nonrandomized", 4) for f in seeds]


def test_seed_mean_calibration_by_hand():
    # Means: TV (½ + ¾ + ½)/3 = 7/12; max (¼ + ¾ + ¼)/3 = 5/12; central (1 + 1 + ½)/3 = 5/6
    # at both levels; lower tail (0 + 0 + ½)/3 = 1/6; upper tail 0.
    cell = seed_mean_calibration(_seed_calibrations())
    assert cell["available"] is True and cell["n_seeds"] == 3
    mean = cell["mean"]
    assert mean["total_variation_from_uniform"] == pytest.approx(7 / 12)
    assert mean["max_abs_deviation_from_uniform"] == pytest.approx(5 / 12)
    assert mean["central_coverage"] == {"0.5": pytest.approx(5 / 6), "0.9": pytest.approx(5 / 6)}
    assert mean["lower_tail_share"] == pytest.approx(1 / 6)
    assert mean["upper_tail_share"] == 0.0
    assert "histogram" not in mean
    # The seed values sit beside the mean, histograms per seed only.
    assert [s["histogram"] for s in cell["per_seed"]] == [
        pytest.approx([0.0, 0.5, 0.0, 0.5]),
        pytest.approx([0.0, 0.0, 1.0, 0.0]),
        pytest.approx([0.5, 0.0, 0.5, 0.0]),
    ]
    assert [s["total_variation_from_uniform"] for s in cell["per_seed"]] == pytest.approx(
        [0.5, 0.75, 0.5]
    )
    assert all("per_origin_pit_interval" not in s for s in cell["per_seed"])
    for key in ("ensemble_pit", "n_bins", "tail_probability", "n_origins", "n_groups"):
        assert cell[key] == _seed_calibrations()[0][key]
    json.dumps(cell)


def test_seed_mean_calibration_refuses_other_seed_counts_and_mixed_settings():
    seeds = _seed_calibrations()
    for count in (2, 4):
        with pytest.raises(ValueError, match="3 seeds"):
            seed_mean_calibration((seeds * 2)[:count])
    other_bins = _calibration([Normal(0.0, 1.0)] * 2, [0.5, 0.5], "ab", "nonrandomized", 2)
    with pytest.raises(ValueError, match="settings"):
        seed_mean_calibration([*seeds[:2], other_bins])
    other_origins = _calibration([Normal(0.0, 1.0)], [0.5], "a", "nonrandomized", 4)
    with pytest.raises(ValueError, match="settings"):
        seed_mean_calibration([*seeds[:2], other_origins])
    empty = calibration(
        [],
        [],
        [],
        ensemble_pit="nonrandomized",
        n_bins=4,
        central_levels=(0.5,),
        tail_probability=0.01,
    )
    assert _unavailable(seed_mean_calibration([empty] * 3))
    with pytest.raises(ValueError, match="unavailable"):
        seed_mean_calibration([*seeds[:2], empty])
