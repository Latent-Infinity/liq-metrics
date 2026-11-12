"""Unit checks for the market-state tokenizer's target-free intrinsic metrics.

Every input below is a made-up small integer or float chosen so the expected
value can be worked out by hand; the arithmetic sits in a comment next to each
reference. None of it is financial data.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from liq.metrics.tokenizer_intrinsic import (
    BarRecord,
    FieldFlip,
    FieldUse,
    FlipRecord,
    ReconstructionRecord,
    cost_profile,
    escape_rates,
    fertility,
    flip_rate,
    reconstruction_fidelity,
    temporal_drift,
    tier_coverage,
    vocabulary_health,
)


def _bar(tier, tokens, fields=(), stratum=None):
    return BarRecord(
        tier=tier,
        token_ids=tuple(tokens),
        fields=tuple(FieldUse(field_id, escaped) for field_id, escaped in fields),
        vol_stratum=stratum,
    )


# Token counts per bar: 3, 3, 5, 7.
BARS = (
    _bar(1, (0, 5, 9), [("ret", False)], "high"),
    _bar(1, (0, 6, 9), [("ret", True), ("vol", False)], "low"),
    _bar(2, (0, 5, 7, 8, 9), [("ret", False), ("vol", True)], "high"),
    _bar(3, (0, 1, 2, 3, 4, 5, 9), [("ret", False)], None),
)


def _unavailable(value):
    return isinstance(value, dict) and value.get("available") is False and value.get("reason")


# ---------------------------------------------------------------- record validation


def test_bar_record_rejects_tier_outside_one_to_three():
    with pytest.raises(ValueError, match="tier"):
        _bar(4, (0,))


def test_bar_record_rejects_a_bar_without_tokens():
    with pytest.raises(ValueError, match="token"):
        _bar(1, ())


def test_bar_record_rejects_a_repeated_field_slot():
    with pytest.raises(ValueError, match="ret"):
        _bar(1, (0,), [("ret", False), ("ret", True)])


def test_flip_record_rejects_a_repeated_field():
    with pytest.raises(ValueError, match="ret"):
        FlipRecord((0,), (0,), (FieldFlip("ret", 1, 1), FieldFlip("ret", 2, 2)))


# ------------------------------------------------------------------ tier coverage


def test_tier_coverage_shares():
    # tiers 1,1,2,3 -> 2/4, 1/4, 1/4
    assert tier_coverage(BARS) == {
        "available": True,
        "n_bars": 4,
        "tier_1_share": 0.5,
        "tier_2_share": 0.25,
        "tier_3_share": 0.25,
    }


def test_tier_coverage_empty_is_unavailable():
    assert _unavailable(tier_coverage([]))


# ---------------------------------------------------------------------- fertility


def test_fertility_mean_quantiles_and_disparity():
    result = fertility(BARS, top_stratum="high", bottom_stratum="low")
    assert result["available"] is True
    assert result["n_bars"] == 4
    # mean = (3+3+5+7)/4 = 18/4
    assert result["mean"] == pytest.approx(4.5)
    # inclusive (type 7) on sorted [3,3,5,7], position h = (n-1)p = 3p (0-based):
    # p50: h=1.50 -> 3 + 0.50*(5-3) = 4.0
    # p95: h=2.85 -> 5 + 0.85*(7-5) = 6.7
    # p99: h=2.97 -> 5 + 0.97*(7-5) = 6.94
    assert result["p50"] == pytest.approx(4.0)
    assert result["p95"] == pytest.approx(6.7)
    assert result["p99"] == pytest.approx(6.94)
    assert "inclusive" in result["quantile_method"]
    # high bars: 3 and 5 tokens -> mean 4; low bars: 3 tokens -> mean 3; 4/3
    assert result["disparity"] == pytest.approx(4 / 3)
    assert result["n_top_stratum_bars"] == 2
    assert result["n_bottom_stratum_bars"] == 1
    assert result["n_unlabelled_bars"] == 1
    assert result["top_stratum"] == "high"
    assert result["bottom_stratum"] == "low"


def test_fertility_single_bar_quantiles_equal_the_value():
    result = fertility(BARS[:1], top_stratum="high", bottom_stratum="low")
    assert (result["mean"], result["p50"], result["p95"], result["p99"]) == (3.0, 3.0, 3.0, 3.0)


def test_fertility_disparity_unavailable_when_a_stratum_is_empty():
    result = fertility(BARS, top_stratum="extreme", bottom_stratum="low")
    assert _unavailable(result["disparity"])
    assert "extreme" in result["disparity"]["reason"]
    assert result["n_top_stratum_bars"] == 0


def test_fertility_disparity_unavailable_when_no_bar_is_labelled():
    result = fertility(BARS[3:], top_stratum="high", bottom_stratum="low")
    assert _unavailable(result["disparity"])
    assert result["mean"] == pytest.approx(7.0)


def test_fertility_empty_is_unavailable_and_strata_must_differ():
    assert _unavailable(fertility([], top_stratum="high", bottom_stratum="low"))
    with pytest.raises(ValueError, match="differ"):
        fertility(BARS, top_stratum="high", bottom_stratum="high")


# ------------------------------------------------------------------- escape rates


def test_escape_rates_per_bar_and_per_field():
    fit = {"ret": (1, 2), "vol": (0, 3), "spread": (4, 0)}
    result = escape_rates(BARS, fit_escape_counts=fit)
    assert result["available"] is True
    assert result["n_bars"] == 4
    # bars 2 and 3 have an escaped field -> 2/4
    assert result["bar_escape_share"] == pytest.approx(0.5)
    ret, vol, spread = (result["fields"][k] for k in ("ret", "vol", "spread"))
    # ret present in 4 bars, escaped once -> 1/4
    assert ret == {
        "n_values": 4,
        "escape_rate": 0.25,
        "fit_escape_counts": {"below": 1, "above": 2},
    }
    # vol present in 2 bars, escaped once -> 1/2
    assert vol == {"n_values": 2, "escape_rate": 0.5, "fit_escape_counts": {"below": 0, "above": 3}}
    assert spread["n_values"] == 0
    assert _unavailable(spread["escape_rate"])
    assert spread["fit_escape_counts"] == {"below": 4, "above": 0}


def test_escape_rates_field_missing_from_fit_counts_is_unavailable_there():
    result = escape_rates(BARS, fit_escape_counts={"ret": (1, 2)})
    assert _unavailable(result["fields"]["vol"]["fit_escape_counts"])
    assert result["fields"]["vol"]["escape_rate"] == pytest.approx(0.5)


def test_escape_rates_without_bars_keeps_fit_counts():
    result = escape_rates([], fit_escape_counts={"ret": (1, 2)})
    assert _unavailable(result["bar_escape_share"])
    assert result["fields"]["ret"]["fit_escape_counts"] == {"below": 1, "above": 2}


@pytest.mark.parametrize("counts", [(-1, 0), (1, 2, 3), (1,)])
def test_escape_rates_rejects_bad_fit_counts(counts):
    with pytest.raises(ValueError):
        escape_rates(BARS, fit_escape_counts={"ret": counts})


# --------------------------------------------------------------- vocabulary health

FIT_COUNTS = {0: 10, 1: 1, 2: 0, 3: 5, 4: 2}
# Held-out tokens: 0 x2, 3 x3, 1 x1 (6 tokens) -> p = (1/3, 1/2, 1/6).
HELD_OUT = (_bar(1, (0, 3)), _bar(2, (0, 3, 3, 1)))


def _health(bars, **overrides):
    settings = {
        "fit_counts": FIT_COUNTS,
        "vocabulary_size": 5,
        "starved_below": 2,
        "renyi_order": 1.0,
    }
    return vocabulary_health(bars, **(settings | overrides))


def test_vocabulary_health_shannon():
    result = _health(HELD_OUT)
    assert result["available"] is True
    # ids 0,1,3 used out of 5 -> 0.6
    assert result["used_share"] == pytest.approx(0.6)
    # fit counts < 2: id 1 (1) and id 2 (0) -> 2/5
    assert result["starved_share"] == pytest.approx(0.4)
    # H1 = (1/3)ln3 + (1/2)ln2 + (1/6)ln6 ~= 1.011404; / ln5 ~= 0.628420
    shannon = (math.log(3) / 3 + math.log(2) / 2 + math.log(6) / 6) / math.log(5)
    assert result["renyi_efficiency"] == pytest.approx(shannon)
    assert result["renyi_efficiency"] == pytest.approx(0.628420, abs=1e-6)


def test_vocabulary_health_renyi_order_two():
    # sum p^2 = 1/9 + 1/4 + 1/36 = 14/36 = 7/18; H2 = ln(18/7); / ln5 ~= 0.586827
    result = _health(HELD_OUT, renyi_order=2.0)
    assert result["renyi_efficiency"] == pytest.approx(math.log(18 / 7) / math.log(5))
    assert result["renyi_order"] == 2.0


def test_vocabulary_health_uniform_use_is_fully_efficient():
    result = _health([_bar(3, (0, 1, 2, 3, 4))], renyi_order=2.5)
    assert result["renyi_efficiency"] == pytest.approx(1.0)
    assert result["used_share"] == pytest.approx(1.0)


def test_vocabulary_health_without_bars():
    result = _health([])
    assert _unavailable(result["used_share"])
    assert _unavailable(result["renyi_efficiency"])
    assert result["starved_share"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    "overrides",
    [
        {"renyi_order": 0.0},
        {"renyi_order": -1.0},
        {"renyi_order": math.nan},
        {"vocabulary_size": 1, "fit_counts": {0: 1}},
        {"vocabulary_size": 6},
        {"fit_counts": {0: 1, 1: -1, 2: 0, 3: 0, 4: 0}},
        {"starved_below": -1},
    ],
)
def test_vocabulary_health_rejects_bad_settings(overrides):
    with pytest.raises(ValueError):
        _health(HELD_OUT, **overrides)


def test_vocabulary_health_rejects_token_outside_vocabulary():
    with pytest.raises(ValueError, match="7"):
        _health([_bar(1, (0, 7))])


# --------------------------------------------------------- reconstruction fidelity


def _rec(src, rebuilt, state, vol=None, rebuilt_vol=None, rebuilt_state=None, exact=None):
    return ReconstructionRecord(
        source_log_ohlc=src,
        reconstructed_log_ohlc=rebuilt,
        volume_state=state,
        source_log_volume=vol,
        reconstructed_log_volume=rebuilt_vol,
        reconstructed_volume_state=rebuilt_state,
        exact=exact,
    )


FLAT = (0.0, 0.0, 0.0, 0.0)
RECORDS = (
    _rec((1.0, 2.0, 0.5, 1.5), (1.1, 2.0, 0.4, 1.5), "positive", 3.0, 3.5, "positive"),
    _rec((2.0, 3.0, 1.0, 2.5), (2.0, 3.3, 1.0, 2.2), "zero", rebuilt_state="zero"),
    _rec((1.0, 1.0, 1.0, 1.0), None, "positive", 2.0),
    _rec((0.0, 0.5, -0.5, 0.25), (0.0, 0.5, -0.5, 0.25), "unavailable"),
    _rec((1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0), "positive", 1.0, 2.0, "positive"),
    _rec(FLAT, FLAT, "zero", rebuilt_vol=0.5, rebuilt_state="positive"),
)


def test_reconstruction_fidelity_mae_without_residual():
    result = reconstruction_fidelity(RECORDS, residual_layer=False)
    assert result["available"] is True
    assert result["residual_layer"] is False
    assert result["n_records"] == 6
    # record 3 has no reconstruction -> 5 records enter the price MAE
    assert result["n_unreconstructed"] == 1
    # open |1.0-1.1| = 0.1 -> 0.1/5; high |3.0-3.3| = 0.3 -> 0.3/5
    # low |0.5-0.4| = 0.1 -> 0.1/5; close |2.5-2.2| = 0.3 -> 0.3/5
    assert result["mae_log_ohlc"] == pytest.approx(
        {"open": 0.02, "high": 0.06, "low": 0.02, "close": 0.06}
    )
    # positive & reconstructed: |3.0-3.5| = 0.5 and |1.0-2.0| = 1.0 -> 0.75
    assert result["mae_log_volume"] == pytest.approx(0.75)
    assert result["n_volume_positive"] == 3
    assert result["n_volume_mae"] == 2
    assert result["n_volume_positive_reconstructed_not_positive"] == 0
    assert result["n_volume_zero"] == 2
    assert result["n_volume_zero_reconstructed_zero"] == 1
    assert result["n_volume_unavailable"] == 1


def test_reconstruction_fidelity_positive_volume_rebuilt_as_zero():
    record = _rec(FLAT, FLAT, "positive", 1.5, rebuilt_state="zero")
    result = reconstruction_fidelity([record], residual_layer=False)
    assert _unavailable(result["mae_log_volume"])
    assert result["n_volume_positive_reconstructed_not_positive"] == 1
    assert result["mae_log_ohlc"] == {"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0}


def test_reconstruction_fidelity_nothing_reconstructed():
    result = reconstruction_fidelity(RECORDS[2:3], residual_layer=False)
    assert result["n_unreconstructed"] == 1
    assert _unavailable(result["mae_log_ohlc"])
    assert _unavailable(result["mae_log_volume"])


def test_reconstruction_fidelity_exact_round_trip_rate():
    flags = (True, True, False)
    records = [replace(r, exact=f) for r, f in zip(RECORDS[:3], flags, strict=True)]
    result = reconstruction_fidelity(records, residual_layer=True)
    # 2 of 3 exact
    assert result["exact_round_trip_rate"] == pytest.approx(2 / 3)
    assert result["residual_layer"] is True
    assert result["n_records"] == 3
    assert result["n_unreconstructed"] == 1


def test_reconstruction_fidelity_residual_requires_exact_flags():
    with pytest.raises(ValueError, match="exact"):
        reconstruction_fidelity(RECORDS[:1], residual_layer=True)


@pytest.mark.parametrize("residual", [False, True])
def test_reconstruction_fidelity_empty_is_unavailable(residual):
    assert _unavailable(reconstruction_fidelity([], residual_layer=residual))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"src": (1.0, 2.0, 3.0), "rebuilt": None, "state": "zero"},
        {"src": FLAT, "rebuilt": (1.0,), "state": "zero"},
        {"src": FLAT, "rebuilt": None, "state": "missing"},
        {"src": FLAT, "rebuilt": None, "state": "positive"},
        {"src": FLAT, "rebuilt": None, "state": "zero", "vol": 1.0},
        {"src": FLAT, "rebuilt": FLAT, "state": "zero", "rebuilt_state": "huge"},
        {
            "src": FLAT,
            "rebuilt": FLAT,
            "state": "zero",
            "rebuilt_vol": 1.0,
            "rebuilt_state": "zero",
        },
        {"src": (math.nan, 0.0, 0.0, 0.0), "rebuilt": None, "state": "zero"},
        {"src": FLAT, "rebuilt": FLAT, "state": "positive", "vol": math.inf},
    ],
)
def test_reconstruction_record_rejects_inconsistent_inputs(kwargs):
    with pytest.raises(ValueError):
        _rec(**kwargs)


# ----------------------------------------------------------------- temporal drift

DRIFT_SETTINGS = {
    "fit_counts": {0: 2, 1: 1, 2: 1, 3: 1, 4: 0},
    "vocabulary_size": 5,
    "starved_below": 1,
    "renyi_order": 2.0,
    "top_stratum": "high",
    "bottom_stratum": "low",
}
# Fit tokens 0 x2, 1, 2, 3 -> P = (0.4, 0.2, 0.2, 0.2, 0)
DRIFT_FIT = (_bar(1, (0, 1)), _bar(2, (0, 2, 3)))
# Later tokens 0, 1 x2, 4 -> Q = (0.25, 0.5, 0, 0, 0.25)
DRIFT_LATER = (_bar(3, (0, 1, 1, 4)),)


def test_temporal_drift_deltas_and_jensen_shannon():
    result = temporal_drift(DRIFT_FIT, {"w1": DRIFT_LATER, "w2": ()}, **DRIFT_SETTINGS)
    assert result["available"] is True
    w1 = result["windows"]["w1"]
    assert w1["available"] is True
    assert w1["n_bars"] == 1
    # tier shares fit (1/2, 1/2, 0) -> later (0, 0, 1)
    assert w1["delta_tier_1_share"] == pytest.approx(-0.5)
    assert w1["delta_tier_2_share"] == pytest.approx(-0.5)
    assert w1["delta_tier_3_share"] == pytest.approx(1.0)
    # fertility 5/2 -> 4
    assert w1["delta_mean_fertility"] == pytest.approx(1.5)
    # used share 4/5 -> 3/5
    assert w1["delta_used_share"] == pytest.approx(-0.2)
    # fit: sum P^2 = 0.16 + 3*0.04 = 0.28 -> H2 = ln(25/7)
    # later: sum Q^2 = 0.0625 + 0.25 + 0.0625 = 3/8 -> H2 = ln(8/3)
    # delta = (ln(8/3) - ln(25/7)) / ln5 = ln(56/75) / ln5
    assert w1["delta_renyi_efficiency"] == pytest.approx(math.log(56 / 75) / math.log(5))
    # M = (0.325, 0.35, 0.1, 0.1, 0.125)
    # KL(P||M) = 0.4 log2(16/13) + 0.2 log2(4/7) + 2 * 0.2 log2(2)    ~= 0.358353
    # KL(Q||M) = 0.25 log2(10/13) + 0.5 log2(10/7) + 0.25 log2(2)     ~= 0.412658
    kl_p = 0.4 * math.log2(16 / 13) + 0.2 * math.log2(4 / 7) + 0.4
    kl_q = 0.25 * math.log2(10 / 13) + 0.5 * math.log2(10 / 7) + 0.25
    assert w1["jensen_shannon_divergence"] == pytest.approx((kl_p + kl_q) / 2)
    assert w1["jensen_shannon_divergence"] == pytest.approx(0.385506, abs=1e-6)
    assert _unavailable(result["windows"]["w2"])


def test_temporal_drift_divergence_bounds():
    same = temporal_drift(DRIFT_FIT, {"same": DRIFT_FIT}, **DRIFT_SETTINGS)["windows"]["same"]
    assert same["jensen_shannon_divergence"] == pytest.approx(0.0)
    assert same["delta_mean_fertility"] == pytest.approx(0.0)
    disjoint_fit = (_bar(1, (0, 1)),)
    disjoint_later = (_bar(1, (2, 3)),)
    result = temporal_drift(disjoint_fit, {"d": disjoint_later}, **DRIFT_SETTINGS)
    assert result["windows"]["d"]["jensen_shannon_divergence"] == pytest.approx(1.0)


def test_temporal_drift_without_fit_bars_is_unavailable():
    assert _unavailable(temporal_drift((), {"w1": DRIFT_LATER}, **DRIFT_SETTINGS))


@pytest.mark.parametrize(
    "overrides", [{"renyi_order": 0.0}, {"bottom_stratum": "high"}, {"vocabulary_size": 4}]
)
def test_temporal_drift_validates_settings_even_without_bars(overrides):
    with pytest.raises(ValueError):
        temporal_drift((), {}, **(DRIFT_SETTINGS | overrides))


# ---------------------------------------------------------------------- flip rate


def test_flip_rate_token_and_field_shares():
    records = (
        FlipRecord((0, 5, 9), (0, 5, 9), (FieldFlip("ret", 3, 3), FieldFlip("vol", 4, 4))),
        FlipRecord((0, 5, 9), (0, 6, 9), (FieldFlip("ret", 3, 4), FieldFlip("vol", 4, 4))),
        FlipRecord((0, 7, 9), (0, 7, 8, 9), (FieldFlip("ret", (1, 2), (1, 3)),)),
    )
    result = flip_rate(records, perturbation="+1 tick on close")
    assert result["available"] is True
    assert result["perturbation"] == "+1 tick on close"
    assert result["n_bars"] == 3
    # token strings differ in records 2 and 3 -> 2/3
    assert result["token_string_change_share"] == pytest.approx(2 / 3)
    # ret: 3 values, changed in records 2 and 3 -> 2/3; vol: 2 values, none changed
    assert result["fields"]["ret"] == {"n_values": 3, "change_rate": pytest.approx(2 / 3)}
    assert result["fields"]["vol"] == {"n_values": 2, "change_rate": 0.0}


def test_flip_rate_empty_is_unavailable_and_needs_a_description():
    assert _unavailable(flip_rate([], perturbation="shift"))
    with pytest.raises(ValueError, match="perturbation"):
        flip_rate([], perturbation="")


# ------------------------------------------------------------------- cost profile


def test_cost_profile_throughput():
    # 1000 bars / 2.5 s = 400 bars/s
    assert cost_profile(bars_encoded=1000, encode_seconds=2.5, artifact_bytes=4096) == {
        "available": True,
        "bars_encoded": 1000,
        "encode_seconds": 2.5,
        "bars_per_second": 400.0,
        "artifact_bytes": 4096,
    }


def test_cost_profile_zero_time_is_unavailable():
    result = cost_profile(bars_encoded=10, encode_seconds=0.0, artifact_bytes=1)
    assert _unavailable(result["bars_per_second"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bars_encoded": -1, "encode_seconds": 1.0, "artifact_bytes": 0},
        {"bars_encoded": 1, "encode_seconds": -1.0, "artifact_bytes": 0},
        {"bars_encoded": 1, "encode_seconds": math.inf, "artifact_bytes": 0},
        {"bars_encoded": 1, "encode_seconds": 1.0, "artifact_bytes": -5},
    ],
)
def test_cost_profile_rejects_bad_inputs(kwargs):
    with pytest.raises(ValueError):
        cost_profile(**kwargs)


# ---------------------------------------------------------------- serialisability


def test_every_output_is_json_serialisable():
    flips = (FlipRecord((0,), (1,), (FieldFlip("ret", (1, 2), 3),)),)
    outputs = [
        tier_coverage(BARS),
        fertility(BARS, top_stratum="high", bottom_stratum="low"),
        escape_rates(BARS, fit_escape_counts={"ret": (1, 2)}),
        _health(HELD_OUT),
        reconstruction_fidelity(RECORDS, residual_layer=False),
        temporal_drift(DRIFT_FIT, {"w1": DRIFT_LATER, "w2": ()}, **DRIFT_SETTINGS),
        flip_rate(flips, perturbation="shift"),
        cost_profile(bars_encoded=1, encode_seconds=0.0, artifact_bytes=1),
    ]
    for output in outputs:
        assert json.loads(json.dumps(output)) == output
