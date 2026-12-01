"""Forecast scoring formulas for the market-state tokenizer's probe (M-10..M-16).

Every function is pure and scores supplied predictions against supplied targets;
building targets, reference scales, floors, baselines and placebo pairings is the
caller's job. Results are JSON-serialisable ``dict`` objects. A metric that cannot
be computed is ``{"available": False, "reason": ...}``, never 0.

Origin weighting follows the M-11 target rule: each symbol-day (the ``groups``
label) carries equal weight, and origins carry equal weight within a symbol-day.

Every setting is a required argument with no default. Invalid inputs raise
``ValueError``; non-finite values are refused, never imputed. Standard library only.

Predictive marginals a forecaster may emit (``Marginal``):

- ``Ensemble(samples)``: equal-weight samples, scored with a chosen estimator.
- ``Normal(mean, sd)`` and ``StudentT(loc, scale, df)``: continuous, closed forms.
- ``WeightedEmpirical(values, weights)``: a discrete distribution with atoms
  ``values[i]`` of probability ``weights[i] / Σ weights``. Atoms at exactly 0
  carry a zero point mass with no further type.
- ``ScaledEmpirical(innovations, scale)``: the atoms of a ``WeightedEmpirical``
  multiplied by ``scale`` > 0. Build the ``WeightedEmpirical`` once per cell and
  rescale it per origin; its sort and prefix sums are then reused.
- ``ZeroInflated(zero_mass, base)``: probability ``zero_mass`` at exactly 0 and
  ``1 − zero_mass`` on ``base`` (a ``StudentT`` with df > 1, a
  ``WeightedEmpirical`` or a ``ScaledEmpirical``).

Every CRPS here is exact: a closed form, or the exact CRPS of a discrete
distribution. Floating-point error only: for the empirical types the prefix
sums add at most about 2·n·2⁻⁵³·(|y| + E|X|) to E|X − y| for n atoms.

Not built here: M-13(b) stylized-fact distances, whose statistics, lag set and
distance are not yet defined, and M-10's conversion to a continuous NLL, which
needs the registered decode density rule.
"""

from __future__ import annotations

import bisect
import itertools
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

_ESTIMATORS = ("nrg", "fair")
_ENSEMBLE_PIT_RULES = ("ecdf_mid", "rank_mid", "nonrandomized")
_TIE_RULES = ("average", "min", "max", "dense", "ordinal")
_ZERO_SIGN_RULES = ("exclude", "miss", "half")
_JOINT_OUTPUT_METHODS = ("shared_bar_rollouts", "joint_target_head")
_FORECAST_METRICS = tuple(f"M-{n}" for n in range(10, 17))
_CF_MAX_ITERATIONS = 10_000
_MAX_T_DF = 1e10


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def _require_finite(name: str, *values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must be finite")


def _require_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


def _require_lengths(*sequences: Sequence[Any]) -> None:
    if len({len(s) for s in sequences}) > 1:
        raise ValueError(f"inputs differ in length: {[len(s) for s in sequences]}")


def _symbol_day_weights(groups: Sequence[Hashable]) -> list[float]:
    sizes = Counter(groups)
    return [1.0 / (len(sizes) * sizes[g]) for g in groups]


def _weighted_mean(values: Sequence[float], groups: Sequence[Hashable]) -> float:
    return math.fsum(w * v for w, v in zip(_symbol_day_weights(groups), values, strict=True))


# ----------------------------------------------------------------- predictive types


@dataclass(frozen=True, slots=True)
class Ensemble:
    """A sample predictive distribution of one scalar target."""

    samples: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("an ensemble needs at least one sample")
        _require_finite("ensemble samples", *self.samples)


@dataclass(frozen=True, slots=True)
class Normal:
    mean: float
    sd: float

    def __post_init__(self) -> None:
        _require_finite("normal parameters", self.mean, self.sd)
        if self.sd <= 0:
            raise ValueError(f"sd must be > 0, got {self.sd}")


@dataclass(frozen=True, slots=True)
class StudentT:
    """Location-scale Student-t with ``df`` degrees of freedom."""

    loc: float
    scale: float
    df: float

    def __post_init__(self) -> None:
        _require_finite("student-t parameters", self.loc, self.scale, self.df)
        if self.scale <= 0:
            raise ValueError(f"scale must be > 0, got {self.scale}")
        if self.df <= 0:
            raise ValueError(f"df must be > 0, got {self.df}")
        if self.df > _MAX_T_DF:
            # Beyond this the continued fraction drifts (about 1e-5 at df = 1e15).
            raise ValueError(f"df above {_MAX_T_DF:g} is not supported; use Normal")


@dataclass(frozen=True, slots=True)
class JointEnsemble:
    """Joint samples of the whole target-horizon vector, one vector per sample."""

    samples: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("a joint ensemble needs at least one sample")
        dims = {len(vector) for vector in self.samples}
        if len(dims) != 1 or 0 in dims:
            raise ValueError("joint samples must share one non-zero dimension")
        _require_finite("joint samples", *(v for vector in self.samples for v in vector))


@dataclass(frozen=True, slots=True)
class WeightedEmpirical:
    """Atoms ``values[i]`` with probability ``weights[i] / Σ weights`` (weights > 0)."""

    values: tuple[float, ...]
    weights: tuple[float, ...]
    _atoms: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _cum_w: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _cum_wx: tuple[float, ...] = field(init=False, repr=False, compare=False)
    _half_spread: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("an empirical distribution needs at least one atom")
        _require_lengths(self.values, self.weights)
        _require_finite("empirical values and weights", *self.values, *self.weights)
        if any(w <= 0 for w in self.weights):
            raise ValueError("empirical weights must be > 0")
        total = math.fsum(self.weights)
        pairs = sorted(zip(self.values, (w / total for w in self.weights), strict=True))
        atoms = tuple(x for x, _ in pairs)
        probs = [p for _, p in pairs]
        cum_w = [0.0, *itertools.accumulate(probs)]
        cum_w[-1] = 1.0
        cum_wx = (0.0, *itertools.accumulate(p * x for x, p in pairs))
        # ½ΣΣ wᵢwⱼ|xᵢ − xⱼ| = Σᵢ wᵢxᵢ(W₍<ᵢ₎ − W₍>ᵢ₎) over sorted atoms; ties add nothing.
        half = math.fsum(p * x * (2 * cum_w[i] + p - 1) for i, (x, p) in enumerate(pairs))
        object.__setattr__(self, "_atoms", atoms)
        object.__setattr__(self, "_cum_w", tuple(cum_w))
        object.__setattr__(self, "_cum_wx", cum_wx)
        object.__setattr__(self, "_half_spread", half)


@dataclass(frozen=True, slots=True)
class ScaledEmpirical:
    """The atoms of ``innovations`` multiplied by ``scale`` > 0, same probabilities."""

    innovations: WeightedEmpirical
    scale: float

    def __post_init__(self) -> None:
        if not isinstance(self.innovations, WeightedEmpirical):
            raise ValueError("innovations must be a WeightedEmpirical")
        _require_finite("empirical scale", self.scale)
        if self.scale <= 0:
            raise ValueError(f"scale must be > 0, got {self.scale}")


@dataclass(frozen=True, slots=True)
class ZeroInflated:
    """Probability ``zero_mass`` at exactly 0, and ``1 − zero_mass`` on ``base``."""

    zero_mass: float
    base: StudentT | WeightedEmpirical | ScaledEmpirical

    def __post_init__(self) -> None:
        _require_finite("zero mass", self.zero_mass)
        if not (0 <= self.zero_mass <= 1):
            raise ValueError(f"zero_mass must lie in [0, 1], got {self.zero_mass}")
        if not isinstance(self.base, StudentT | WeightedEmpirical | ScaledEmpirical):
            raise ValueError("base must be a StudentT, WeightedEmpirical or ScaledEmpirical")


Marginal = Ensemble | Normal | StudentT | WeightedEmpirical | ScaledEmpirical | ZeroInflated
_ATOMIC = (WeightedEmpirical, ScaledEmpirical, ZeroInflated)


# ------------------------------------------------------------------ distributions


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, _CF_MAX_ITERATIONS + 1):
        for aa in (
            m * (b - m) * x / ((a - 1.0 + 2 * m) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1.0 + 2 * m)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _log_beta(a: float, b: float) -> float:
    small, big = sorted((a, b))
    if big < 1e5 or small > 1:
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    # lgamma(big + s) − lgamma(big) cancels catastrophically for large big; use
    # s ln big + s(s − 1)/(2 big), whose error is O(big⁻²).
    return math.lgamma(small) - small * math.log(big) - small * (small - 1) / (2 * big)


def _t_cdf(z: float, df: float, log_beta: float | None = None) -> float:
    """Student-t CDF via I_x(df/2, ½) with x = df/(df + z²), its logs taken through log1p.

    ``log_beta`` is ln B(df/2, ½) when the caller has it already; the value is the same.
    """
    u = z * z / df
    if u == 0.0:
        return 0.5
    a, b = df / 2.0, 0.5
    lb = _log_beta(a, b) if log_beta is None else log_beta
    x, y = 1.0 / (1.0 + u), u / (1.0 + u)
    front = math.exp(-a * math.log1p(u) + b * (math.log(u) - math.log1p(u)) - lb)
    if x < (a + 1.0) / (a + b + 2.0):
        tail = 0.5 * front * _betacf(a, b, x) / a
    else:
        tail = 0.5 * (1.0 - front * _betacf(b, a, y) / b)
    return 1.0 - tail if z > 0 else tail


def _t_pdf(z: float, df: float, log_beta: float | None = None) -> float:
    lb = _log_beta(df / 2, 0.5) if log_beta is None else log_beta
    return math.exp(-(df + 1) / 2 * math.log1p(z * z / df) - lb - 0.5 * math.log(df))


def _t_half_spread(nu: float) -> float:
    """½E|X − X′| of the standard Student-t with ``nu`` > 1 degrees of freedom."""
    if nu <= 1:
        raise ValueError(f"Student-t CRPS needs df > 1 (finite mean), got {nu}")
    return math.exp(
        math.log(2 * math.sqrt(nu)) + _log_beta(0.5, nu - 0.5) - 2 * _log_beta(0.5, nu / 2)
    ) / (nu - 1)


def _t_mean_abs(z: float, nu: float, log_beta: float | None = None) -> float:
    """E|Z − z| of the standard Student-t."""
    return z * (2 * _t_cdf(z, nu, log_beta) - 1) + 2 * _t_pdf(z, nu, log_beta) * (nu + z * z) / (
        nu - 1
    )


# ------------------------------------------------------------------ M-11 CRPS


def _sorted_pair_sum(values: Sequence[float]) -> float:
    """Σ_i Σ_j |v_i − v_j| over ordered pairs, from the sorted values in O(m log m)."""
    ordered = sorted(values)
    m = len(ordered)
    return 2.0 * math.fsum((2 * i - m + 1) * v for i, v in enumerate(ordered))


def _pair_denominator(m: int, estimator: str) -> int:
    if estimator == "nrg":
        return 2 * m * m
    if m < 2:
        raise ValueError("the fair estimator needs at least two samples")
    return 2 * m * (m - 1)


def _abs_moments(
    g: StudentT | WeightedEmpirical | ScaledEmpirical, y: float
) -> tuple[float, float]:
    """(E|X − y|, ½E|X − X′|) for X, X′ independent draws from ``g``."""
    if isinstance(g, StudentT):
        half = _t_half_spread(g.df)
        z = (y - g.loc) / g.scale
        return g.scale * _t_mean_abs(z, g.df), g.scale * half
    if isinstance(g, ScaledEmpirical):
        mean_abs, half = _abs_moments(g.innovations, y / g.scale)
        return g.scale * mean_abs, g.scale * half
    # Σwᵢ|xᵢ − y| = y(2W₍≤y₎ − 1) − (2S₍≤y₎ − S), with S the weighted sum of atoms.
    k = bisect.bisect_right(g._atoms, y)
    mean_abs = y * (2 * g._cum_w[k] - 1) - (2 * g._cum_wx[k] - g._cum_wx[-1])
    return mean_abs, g._half_spread


def _crps(forecast: Marginal, y: float, estimator: str) -> float:
    if isinstance(forecast, Ensemble):
        xs = forecast.samples
        m = len(xs)
        spread = _sorted_pair_sum(xs) / _pair_denominator(m, estimator)
        return math.fsum(abs(x - y) for x in xs) / m - spread
    if isinstance(forecast, Normal):
        z = (y - forecast.mean) / forecast.sd
        unit = statistics.NormalDist()
        return forecast.sd * (z * (2 * unit.cdf(z) - 1) + 2 * unit.pdf(z) - 1 / math.sqrt(math.pi))
    if isinstance(forecast, ZeroInflated):
        # π|y| + (1−π)A(y) − π(1−π)A(0) − ½(1−π)²B, with A(y) = E|X − y| and B = E|X − X′|.
        p, q = forecast.zero_mass, 1.0 - forecast.zero_mass
        mean_abs, half = _abs_moments(forecast.base, y)
        mean_abs_zero, _ = _abs_moments(forecast.base, 0.0)
        return p * abs(y) + q * mean_abs - p * q * mean_abs_zero - q * q * half
    if isinstance(forecast, StudentT | WeightedEmpirical | ScaledEmpirical):
        mean_abs, half = _abs_moments(forecast, y)
        return mean_abs - half
    raise ValueError(f"not a predictive marginal: {forecast!r}")


def _panel(score: str, per_origin: list[float], groups: Sequence[Hashable], **settings: Any):
    return {
        "available": True,
        "score": score,
        **settings,
        "n_origins": len(per_origin),
        "n_groups": len(set(groups)),
        "mean": _weighted_mean(per_origin, groups),
        "per_origin": per_origin,
        "groups": list(groups),
    }


def crps_scores(
    forecasts: Sequence[Marginal],
    targets: Sequence[float],
    groups: Sequence[Hashable],
    *,
    ensemble_estimator: str,
) -> dict[str, Any]:
    """M-11: CRPS of each origin's predictive marginal, and the symbol-day mean.

    Ensembles of m samples x_i use the energy form
    CRPS = (1/m) Σ|x_i − y| − ΣΣ|x_i − x_j| / D, with D = 2m² for ``"nrg"``
    and D = 2m(m − 1) for the unbiased ``"fair"`` form. ``Normal`` and
    ``StudentT`` (df > 1) use their exact closed forms; the Student-t form is
    Jordan, Krüger and Lerch (2019). ``WeightedEmpirical`` uses its exact CRPS
    Σwᵢ|xᵢ − y| − ½ΣΣwᵢwⱼ|xᵢ − xⱼ| (Σw = 1; the weighted ``"nrg"`` form), and
    ``ScaledEmpirical`` is s·CRPS(innovations, y/s). ``ZeroInflated`` is
    π|y| + (1−π)A(y) − π(1−π)A(0) − ½(1−π)²B with A(y) = E|X − y| and
    B = E|X − X′| of its base. ``ensemble_estimator`` applies to ``Ensemble``
    only. Lower is better.
    """
    _require_choice("ensemble_estimator", ensemble_estimator, _ESTIMATORS)
    _require_lengths(forecasts, targets, groups)
    _require_finite("targets", *targets)
    if not targets:
        return _unavailable("no origins")
    per_origin = [_crps(f, y, ensemble_estimator) for f, y in zip(forecasts, targets, strict=True)]
    return _panel("crps", per_origin, groups, ensemble_estimator=ensemble_estimator)


def crps_scores_student_t(
    *,
    locs: Sequence[float],
    scales: Sequence[float],
    df: float,
    targets: Sequence[float],
    groups: Sequence[Hashable],
) -> dict[str, Any]:
    """``crps_scores`` of ``StudentT(locs[i], scales[i], df)`` forecasts sharing one ``df``.

    The same arithmetic as the per-origin path, so every value is bit-identical,
    with the df-only constants computed once. The result is ``crps_scores``'
    panel without its ``ensemble_estimator`` key.
    """
    _require_lengths(locs, scales, targets, groups)
    _require_finite("student-t parameters", df, *locs, *scales)
    _require_finite("targets", *targets)
    if any(s <= 0 for s in scales):
        raise ValueError("scale must be > 0")
    if df > _MAX_T_DF:
        raise ValueError(f"df above {_MAX_T_DF:g} is not supported; use Normal")
    half = _t_half_spread(df)
    if not targets:
        return _unavailable("no origins")
    log_beta = _log_beta(df / 2.0, 0.5)
    per_origin = [
        s * _t_mean_abs((y - m) / s, df, log_beta) - s * half
        for m, s, y in zip(locs, scales, targets, strict=True)
    ]
    return _panel("crps", per_origin, groups)


def crps_scores_scaled_empirical(
    *,
    innovations: WeightedEmpirical,
    scales: Sequence[float],
    targets: Sequence[float],
    groups: Sequence[Hashable],
) -> dict[str, Any]:
    """``crps_scores`` of ``ScaledEmpirical(innovations, scales[i])`` forecasts.

    The same arithmetic as the per-origin path, so every value is bit-identical,
    without building one forecast object per origin. The result is
    ``crps_scores``' panel without its ``ensemble_estimator`` key.
    """
    if not isinstance(innovations, WeightedEmpirical):
        raise ValueError("innovations must be a WeightedEmpirical")
    _require_lengths(scales, targets, groups)
    _require_finite("empirical scale", *scales)
    _require_finite("targets", *targets)
    if any(s <= 0 for s in scales):
        raise ValueError("scale must be > 0")
    if not targets:
        return _unavailable("no origins")
    atoms, cum_w, cum_wx = innovations._atoms, innovations._cum_w, innovations._cum_wx
    total, half = cum_wx[-1], innovations._half_spread
    right = bisect.bisect_right
    per_origin = []
    for s, y in zip(scales, targets, strict=True):
        u = y / s
        k = right(atoms, u)
        mean_abs = u * (2 * cum_w[k] - 1) - (2 * cum_wx[k] - total)
        per_origin.append(s * mean_abs - s * half)
    return _panel("crps", per_origin, groups)


# ------------------------------------------------------------------ M-15 QLIKE


def qlike_scores(
    predicted_variance: Sequence[float],
    realized_variance: Sequence[float],
    groups: Sequence[Hashable],
) -> dict[str, Any]:
    """M-15: QLIKE loss ln h + σ²/h of predicted variance h against realized σ².

    This form accepts a realized variance of zero. It differs from the normalized
    form σ²/h − ln(σ²/h) − 1 only by a term free of h, so differences between
    forecasts of the same targets are identical. Lower is better.
    """
    _require_lengths(predicted_variance, realized_variance, groups)
    _require_finite("variances", *predicted_variance, *realized_variance)
    if any(h <= 0 for h in predicted_variance):
        raise ValueError("predicted variance must be > 0")
    if any(rv < 0 for rv in realized_variance):
        raise ValueError("realized variance must be >= 0")
    if not groups:
        return _unavailable("no origins")
    per_origin = [
        math.log(h) + rv / h for h, rv in zip(predicted_variance, realized_variance, strict=True)
    ]
    return _panel("qlike", per_origin, groups)


# ------------------------------------------------------------------ M-16 energy score


def _norm(u: Sequence[float], v: Sequence[float], exponent: float) -> float:
    return math.dist(u, v) ** exponent


def _energy(forecast: JointEnsemble, y: Sequence[float], exponent: float, estimator: str) -> float:
    xs = forecast.samples
    m = len(xs)
    pair_sum = math.fsum(_norm(a, b, exponent) for i, a in enumerate(xs) for b in xs[i + 1 :])
    spread = 2.0 * pair_sum / _pair_denominator(m, estimator)
    return math.fsum(_norm(x, y, exponent) for x in xs) / m - spread


def energy_scores(
    forecasts: Sequence[JointEnsemble],
    targets: Sequence[Sequence[float]],
    groups: Sequence[Hashable],
    *,
    target_vector: Sequence[str],
    output_method: str,
    exponent: float,
    ensemble_estimator: str,
) -> dict[str, Any]:
    """M-16: energy score of joint samples of the target-horizon vector.

    ES = (1/m) Σ‖X_i − y‖^β − ΣΣ‖X_i − X_j‖^β / D, Euclidean norm, with D as in
    ``crps_scores``; 0 < β < 2 keeps it strictly proper. Only joint samples are
    accepted: independent marginals carry no dependence and are refused.
    ``output_method`` labels where the joint samples came from. Lower is better.
    """
    _require_choice("output_method", output_method, _JOINT_OUTPUT_METHODS)
    _require_choice("ensemble_estimator", ensemble_estimator, _ESTIMATORS)
    if not (0 < exponent < 2):
        raise ValueError(f"exponent must lie in (0, 2), got {exponent}")
    _require_lengths(forecasts, targets, groups)
    dim = len(target_vector)
    for forecast, y in zip(forecasts, targets, strict=True):
        if not isinstance(forecast, JointEnsemble):
            raise ValueError(
                "energy score needs JointEnsemble forecasts; independent marginals are not a "
                f"substitute (got {type(forecast).__name__})"
            )
        if len(y) != len(forecast.samples[0]):
            raise ValueError("target and forecast dimension differ")
        if len(y) != dim:
            raise ValueError(f"target_vector names {dim} targets, but the targets hold {len(y)}")
        _require_finite("targets", *y)
    if not groups:
        return _unavailable("no origins")
    per_origin = [
        _energy(f, y, exponent, ensemble_estimator) for f, y in zip(forecasts, targets, strict=True)
    ]
    return _panel(
        "energy",
        per_origin,
        groups,
        target_vector=list(target_vector),
        output_method=output_method,
        exponent=exponent,
        ensemble_estimator=ensemble_estimator,
    )


# ------------------------------------------------------------------ baselines


def versus_baseline(model: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """A score panel against a baseline panel on the same origins.

    ``difference`` is model mean − baseline mean (negative favours the model), with
    its per-origin values for paired uncertainty. ``skill`` is 1 − model/baseline,
    reported only for non-negative scores (CRPS, energy) and a positive baseline;
    QLIKE can be negative, so its comparison is the difference alone.
    """
    if not (model.get("available") and baseline.get("available")):
        raise ValueError("cannot compare an unavailable panel")
    if model["score"] != baseline["score"]:
        raise ValueError(f"score kinds differ: {model['score']} vs {baseline['score']}")
    if model["groups"] != baseline["groups"]:
        raise ValueError("model and baseline panels cover different origins")
    m, b = model["mean"], baseline["mean"]
    if model["score"] == "qlike":
        skill: float | dict[str, Any] = _unavailable("QLIKE can be negative; use the difference")
    elif b <= 0:
        skill = _unavailable("baseline score is zero")
    else:
        skill = 1.0 - m / b
    return {
        "available": True,
        "score": model["score"],
        "model_mean": m,
        "baseline_mean": b,
        "difference": m - b,
        "skill": skill,
        "per_origin_difference": [
            x - y for x, y in zip(model["per_origin"], baseline["per_origin"], strict=True)
        ],
    }


# ------------------------------------------------------------------ M-12 calibration


def _cdf_interval(forecast: Marginal, y: float) -> tuple[float, float]:
    """(F(y−), F(y)): equal where F is continuous at y."""
    if isinstance(forecast, Ensemble):
        m = len(forecast.samples)
        below = sum(x < y for x in forecast.samples)
        return below / m, (below + sum(x == y for x in forecast.samples)) / m
    if isinstance(forecast, WeightedEmpirical):
        atoms, cum_w = forecast._atoms, forecast._cum_w
        return cum_w[bisect.bisect_left(atoms, y)], cum_w[bisect.bisect_right(atoms, y)]
    if isinstance(forecast, ScaledEmpirical):
        return _cdf_interval(forecast.innovations, y / forecast.scale)
    if isinstance(forecast, ZeroInflated):
        p, q = forecast.zero_mass, 1.0 - forecast.zero_mass
        lo, hi = _cdf_interval(forecast.base, y)
        return min(1.0, p * (y > 0) + q * lo), min(1.0, p * (y >= 0) + q * hi)
    u = _pit(forecast, y, "ecdf_mid")
    return u, u


def _overlap(lo: float, hi: float, a: float, b: float) -> float:
    """Share of the uniform law on [lo, hi] (lo < hi) that falls in [a, b]."""
    return max(0.0, min(hi, b) - max(lo, a)) / (hi - lo)


def _pit(forecast: Marginal, y: float, rule: str) -> float:
    if isinstance(forecast, _ATOMIC):
        raise ValueError(
            f"{rule} misplaces the mass of an atom; score {type(forecast).__name__} "
            "forecasts with ensemble_pit='nonrandomized'"
        )
    if isinstance(forecast, Ensemble):
        m = len(forecast.samples)
        below = sum(x < y for x in forecast.samples)
        ties = sum(x == y for x in forecast.samples)
        if rule == "ecdf_mid":
            return (below + 0.5 * ties) / m
        return (below + 0.5 * ties + 0.5) / (m + 1)
    if isinstance(forecast, Normal):
        return statistics.NormalDist(forecast.mean, forecast.sd).cdf(y)
    if isinstance(forecast, StudentT):
        return _t_cdf((y - forecast.loc) / forecast.scale, forecast.df)
    raise ValueError(f"not a predictive marginal: {forecast!r}")


def calibration(
    forecasts: Sequence[Marginal],
    targets: Sequence[float],
    groups: Sequence[Hashable],
    *,
    ensemble_pit: str,
    n_bins: int,
    central_levels: Sequence[float],
    tail_probability: float,
) -> dict[str, Any]:
    """M-12: PIT histogram deviation from uniform, central and tail coverage.

    PIT is F(y). For ensembles with ``k`` samples below y and ``t`` equal to it,
    ``"ecdf_mid"`` is (k + t/2)/m and ``"rank_mid"`` is (k + t/2 + 1/2)/(m + 1);
    both refuse forecasts with atoms (``WeightedEmpirical``, ``ScaledEmpirical``,
    ``ZeroInflated``). ``"nonrandomized"`` is the rule of Czado, Gneiting and
    Held (2009) for every forecast type: each origin spreads unit mass uniformly
    over [F(y−), F(y)], a single point where F is continuous at y; it needs no seed.
    The histogram has ``n_bins`` equal-width bins on [0, 1], the last one closed;
    a point PIT falls in the bin [j/B, (j + 1)/B) holding it, and an interval
    PIT is split by length. Deviation is reported as total variation
    ½Σ|p_b − 1/B| and as max |p_b − 1/B|. A level-α central interval holds the
    PIT mass in [(1 − α)/2, (1 + α)/2]. The lower and upper tail shares are the
    PIT mass below p and above 1 − p, each nominally p (for a point PIT, PIT < p
    and PIT > 1 − p). All shares use symbol-day weights. ``per_origin_pit`` is
    reported for the mid rules, ``per_origin_pit_interval`` for ``"nonrandomized"``.
    """
    _require_choice("ensemble_pit", ensemble_pit, _ENSEMBLE_PIT_RULES)
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if not central_levels or not all(0 < level < 1 for level in central_levels):
        raise ValueError("central_levels must be non-empty, each in (0, 1)")
    if not (0 < tail_probability < 0.5):
        raise ValueError(f"tail_probability must lie in (0, 0.5), got {tail_probability}")
    _require_lengths(forecasts, targets, groups)
    _require_finite("targets", *targets)
    if not targets:
        return _unavailable("no origins")
    if ensemble_pit == "nonrandomized":
        intervals = [_cdf_interval(f, y) for f, y in zip(forecasts, targets, strict=True)]
        per_origin: dict[str, Any] = {"per_origin_pit_interval": [list(i) for i in intervals]}
    else:
        pits = [_pit(f, y, ensemble_pit) for f, y in zip(forecasts, targets, strict=True)]
        intervals = [(u, u) for u in pits]
        per_origin = {"per_origin_pit": pits}
    weights = _symbol_day_weights(groups)
    histogram = [0.0] * n_bins
    for w, (lo, hi) in zip(weights, intervals, strict=True):
        first, last = (min(int(u * n_bins), n_bins - 1) for u in (lo, hi))
        if hi == lo:
            histogram[first] += w
            continue
        for j in range(first, last + 1):
            histogram[j] += w * _overlap(lo, hi, j / n_bins, (j + 1) / n_bins)
    deviations = [abs(share - 1.0 / n_bins) for share in histogram]

    def share(a: float, b: float, point_in: Any) -> float:
        return math.fsum(
            w * (_overlap(lo, hi, a, b) if hi > lo else float(point_in(lo)))
            for w, (lo, hi) in zip(weights, intervals, strict=True)
        )

    def central(level: float) -> float:
        a, b = (1 - level) / 2, (1 + level) / 2
        return share(a, b, lambda u: a <= u <= b)

    tail = tail_probability
    return {
        "available": True,
        "ensemble_pit": ensemble_pit,
        "n_bins": n_bins,
        "tail_probability": tail_probability,
        "n_origins": len(intervals),
        "n_groups": len(set(groups)),
        "histogram": histogram,
        "total_variation_from_uniform": 0.5 * math.fsum(deviations),
        "max_abs_deviation_from_uniform": max(deviations),
        "central_coverage": {str(level): central(level) for level in central_levels},
        "lower_tail_share": share(0.0, tail, lambda u: u < tail),
        "upper_tail_share": share(1 - tail, 1.0, lambda u: u > 1 - tail),
        **per_origin,
    }


CALIBRATION_CELL_SEEDS = 3
_CALIBRATION_SETTINGS = ("ensemble_pit", "n_bins", "tail_probability", "n_origins", "n_groups")
_CALIBRATION_SCALARS = (
    "total_variation_from_uniform",
    "max_abs_deviation_from_uniform",
    "lower_tail_share",
    "upper_tail_share",
)


def seed_mean_calibration(per_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """M-12 of one cell: the mean over its three seeds of each scalar statistic.

    ``per_seed`` holds one ``calibration`` result per seed, computed on that
    seed's forecasts over the same origins with the same settings; forecasts
    are never pooled. ``mean`` averages the two PIT deviations, each central
    coverage level and both tail shares; ``per_seed`` reports those values and
    each seed's histogram beside it. Histograms are not averaged.
    """
    if len(per_seed) != CALIBRATION_CELL_SEEDS:
        raise ValueError(
            f"a cell's calibration needs {CALIBRATION_CELL_SEEDS} seeds, got {len(per_seed)}"
        )
    available = [bool(r.get("available")) for r in per_seed]
    if not any(available):
        return _unavailable("no seed's calibration is available")
    if not all(available):
        raise ValueError(
            "some seeds' calibration is unavailable: the seeds cover different origins"
        )
    first = per_seed[0]
    keys = (*_CALIBRATION_SETTINGS, "central_coverage")
    if any(
        [r[k] for k in _CALIBRATION_SETTINGS] != [first[k] for k in _CALIBRATION_SETTINGS]
        or r["central_coverage"].keys() != first["central_coverage"].keys()
        for r in per_seed
    ):
        raise ValueError(f"seeds differ in their calibration settings: {keys}")

    def mean(values: list[float]) -> float:
        return math.fsum(values) / len(values)

    seeds: list[dict[str, Any]] = [
        {
            **{k: r[k] for k in _CALIBRATION_SCALARS},
            "central_coverage": dict(r["central_coverage"]),
            "histogram": list(r["histogram"]),
        }
        for r in per_seed
    ]
    return {
        "available": True,
        "n_seeds": len(seeds),
        **{k: first[k] for k in _CALIBRATION_SETTINGS},
        "mean": {
            **{k: mean([s[k] for s in seeds]) for k in _CALIBRATION_SCALARS},
            "central_coverage": {
                level: mean([s["central_coverage"][level] for s in seeds])
                for level in first["central_coverage"]
            },
        },
        "per_seed": seeds,
    }


# ------------------------------------------------------------------ M-14 direction


@dataclass(frozen=True, slots=True)
class DirectionalOrigin:
    """Predicted mean forward return and realised target at one origin.

    ``cross_section`` groups origins whose rank IC is taken together (for example
    one origin time across symbols); ``group`` is the symbol-day weight label.
    """

    prediction: float
    target: float
    cross_section: Hashable
    group: Hashable

    def __post_init__(self) -> None:
        _require_finite("prediction and target", self.prediction, self.target)


def _ranks(values: Sequence[float], ties: str) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = dense = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        dense += 1
        tied = {"average": (start + end) / 2 + 1, "min": start + 1, "max": end + 1, "dense": dense}
        for position in range(start, end + 1):
            ranks[order[position]] = tied.get(ties, position + 1)
        start = end + 1
    return ranks


def _rank_ic(panel: Sequence[DirectionalOrigin], ties: str) -> dict[str, Any]:
    sections: defaultdict[Hashable, list[DirectionalOrigin]] = defaultdict(list)
    for origin in panel:
        sections[origin.cross_section].append(origin)
    per_section: dict[str, float] = {}
    for label, members in sections.items():
        predictions = [o.prediction for o in members]
        targets = [o.target for o in members]
        if len(set(predictions)) < 2 or len(set(targets)) < 2:
            continue  # fewer than two distinct values: rank correlation undefined
        per_section[str(label)] = statistics.correlation(
            _ranks(predictions, ties), _ranks(targets, ties)
        )
    return {
        "mean": statistics.fmean(per_section.values())
        if per_section
        else _unavailable("no cross-section with two or more distinct ranks"),
        "n_cross_sections": len(per_section),
        "n_excluded_cross_sections": len(sections) - len(per_section),
        "per_cross_section": per_section,
    }


def _hit_rate(panel: Sequence[DirectionalOrigin], zero_sign: str) -> dict[str, Any]:
    zero = [o.prediction == 0 or o.target == 0 for o in panel]
    kept = [o for o, z in zip(panel, zero, strict=True) if not (z and zero_sign == "exclude")]
    hits = [
        0.5
        if (o.prediction == 0 or o.target == 0) and zero_sign == "half"
        else float(o.prediction * o.target > 0)
        for o in kept
    ]
    return {
        "value": _weighted_mean(hits, [o.group for o in kept])
        if kept
        else _unavailable("every origin has a zero prediction or target"),
        "n_origins": len(kept),
        "n_zero_sign": sum(zero),
    }


def _at_or_above(real: Any, placebo: list[Any]) -> int | dict[str, Any]:
    if isinstance(real, dict):
        return _unavailable("the real panel's value is unavailable")
    return sum(not isinstance(v, dict) and v >= real for v in placebo)


def directional_skill(
    panel: Sequence[DirectionalOrigin],
    placebo_panels: Sequence[Sequence[DirectionalOrigin]],
    *,
    ties: str,
    zero_sign: str,
) -> dict[str, Any]:
    """M-14: rank IC and sign hit rate of predicted mean return, with placebos.

    Rank IC is the Pearson correlation of ranks (``ties`` as in
    ``scipy.stats.rankdata``) within each cross-section, averaged with equal
    weight over cross-sections; a cross-section with fewer than two distinct
    predictions or targets is excluded and counted. The hit rate is the
    symbol-day-weighted share of origins where prediction and target have the
    same sign; ``zero_sign`` excludes, misses or half-counts a zero on either
    side. Each placebo panel (supplied pairing, for example day-shifted targets)
    is scored identically; the counts of placebo values at or above the real one
    are reported, not converted to a p-value.
    """
    _require_choice("ties", ties, _TIE_RULES)
    _require_choice("zero_sign", zero_sign, _ZERO_SIGN_RULES)
    if not panel:
        return _unavailable("no origins")
    rank_ic = _rank_ic(panel, ties)
    hit_rate = _hit_rate(panel, zero_sign)
    placebo_ic = [_rank_ic(p, ties)["mean"] for p in placebo_panels]
    placebo_hit = [_hit_rate(p, zero_sign)["value"] for p in placebo_panels]
    return {
        "available": True,
        "ties": ties,
        "zero_sign": zero_sign,
        "rank_ic": rank_ic,
        "hit_rate": hit_rate,
        "placebo": {
            "n_panels": len(placebo_panels),
            "rank_ic": placebo_ic,
            "hit_rate": placebo_hit,
            "rank_ic_n_at_or_above": _at_or_above(rank_ic["mean"], placebo_ic),
            "hit_rate_n_at_or_above": _at_or_above(hit_rate["value"], placebo_hit),
        },
    }


# ------------------------------------------------------------------ M-10 bits per bar


def bits_per_bar(
    token_nll_nats: Sequence[Sequence[float]], *, comparability_key: str
) -> dict[str, Any]:
    """M-10: each held-out bar's canonical-string NLL summed over its tokens, in bits.

    Input is per-token negative log-likelihood in nats; a bar's bits are its sum
    divided by ln 2. ``comparability_key`` identifies the field set and
    quantization; only results with equal keys may be compared.
    """
    if not comparability_key:
        raise ValueError("comparability_key must be non-empty")
    for bar in token_nll_nats:
        if not bar:
            raise ValueError("a bar has at least one token")
        if not all(math.isfinite(v) and v >= 0 for v in bar):
            raise ValueError("per-token negative log-likelihood must be finite and >= 0")
    if not token_nll_nats:
        return _unavailable("no bars")
    per_bar = [math.fsum(bar) / math.log(2) for bar in token_nll_nats]
    return {
        "available": True,
        "comparability_key": comparability_key,
        "n_bars": len(per_bar),
        "mean_bits_per_bar": statistics.fmean(per_bar),
        "per_bar_bits": per_bar,
    }


def bits_per_bar_difference(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Paired M-10 difference a − b on the same held-out bars.

    Refused (unavailable, with the reason) when the field set or quantization
    differ, as given by the comparability keys.
    """
    if not (a.get("available") and b.get("available")):
        return _unavailable("a bits-per-bar result is unavailable")
    if a["comparability_key"] != b["comparability_key"]:
        return _unavailable(
            "M-10 compares only identical field sets and quantizations: "
            f"{a['comparability_key']!r} vs {b['comparability_key']!r}"
        )
    if a["n_bars"] != b["n_bars"]:
        raise ValueError(f"paired comparison needs the same bars: {a['n_bars']} vs {b['n_bars']}")
    return {
        "available": True,
        "comparability_key": a["comparability_key"],
        "difference": a["mean_bits_per_bar"] - b["mean_bits_per_bar"],
        "per_bar_difference": [
            x - y for x, y in zip(a["per_bar_bits"], b["per_bar_bits"], strict=True)
        ],
    }


# ------------------------------------------------------------------ M-13(a)


def derived_disagreement(
    *, before_repair: Sequence[int], after_repair: Sequence[int]
) -> dict[str, Any]:
    """M-13(a): share of rollout bars whose sampled derived atoms disagree with recomputation.

    Inputs are per-bar disagreement counts. After repair the count is zero by
    construction: it is checked, not scored, and any non-zero count is an error.
    """
    if any(count < 0 for count in (*before_repair, *after_repair)):
        raise ValueError("disagreement counts must be non-negative")
    if any(after_repair):
        raise ValueError("derived atoms disagree after repair; recomputation is broken")
    if not before_repair:
        return _unavailable("no rollout bars")
    return {
        "available": True,
        "n_bars": len(before_repair),
        "before_repair_share": sum(count > 0 for count in before_repair) / len(before_repair),
        "after_repair_checked_zero": True,
    }


# ------------------------------------------------------------------ applicability

_NOT_APPLICABLE = {
    ("D", "M-10"): "M-10 is a tokenizer metric; arm D's head is not a tokenizer",
    ("E", "M-10"): "M-10 is a tokenizer metric; arm E has no token string",
    ("E", "M-13"): "arm E is a direct head and generates no bar paths",
}
_E_VARIANCE = (
    "arm E has no registered path or variance-target contract; no return-variance proxy "
    "replaces realized-variance QLIKE"
)


def metric_applicability(arm: str, *, variance_target_registered: bool) -> dict[str, Any]:
    """Which of M-10..M-16 apply to an arm (A, B, C, D or E), with reasons when not.

    ``variance_target_registered`` matters only for arm E's M-15.
    """
    if arm not in ("A", "B", "C", "D", "E"):
        raise ValueError(f"unknown arm {arm!r}")
    table: dict[str, Any] = {}
    for metric in _FORECAST_METRICS:
        reason = _NOT_APPLICABLE.get((arm, metric))
        if arm == "E" and metric == "M-15" and not variance_target_registered:
            reason = _E_VARIANCE
        table[metric] = {"applicable": False, "reason": reason} if reason else {"applicable": True}
    return table
