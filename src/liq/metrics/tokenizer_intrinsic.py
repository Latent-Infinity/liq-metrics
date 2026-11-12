"""Target-free intrinsic metrics for the market-state tokenizer.

Every function is pure and returns a JSON-serialisable ``dict``. A metric that
cannot be computed is reported as ``{"available": False, "reason": ...}`` in place
of its value, never as 0; a result that is computed carries ``"available": True``.
Rates are normalized per bar or per field value, never per token; only the
distribution metrics (Rényi efficiency, Jensen-Shannon divergence) look at token
frequencies, and they treat them as distributions.

Every setting is a required argument. Invalid inputs raise ``ValueError``.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_TIERS = (1, 2, 3)
_VOLUME_STATES = frozenset({"positive", "zero", "unavailable"})
_OHLC = ("open", "high", "low", "close")
QUANTILE_METHOD = (
    "statistics.quantiles(n=100, method='inclusive'): linear interpolation between "
    "order statistics (Hyndman-Fan type 7); a single bar's value is every quantile"
)


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def _require_count(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _require_unique_fields(field_ids: Iterable[str]) -> None:
    seen: set[str] = set()
    for field_id in field_ids:
        if field_id in seen:
            raise ValueError(f"field {field_id!r} appears more than once in one bar")
        seen.add(field_id)


@dataclass(frozen=True, slots=True)
class FieldUse:
    field_id: str
    escaped: bool


@dataclass(frozen=True, slots=True)
class BarRecord:
    """One encoded bar: tier 1 = one whole-state token, 2 = partial-state, 3 = atoms only."""

    tier: int
    token_ids: tuple[int, ...]
    fields: tuple[FieldUse, ...]
    vol_stratum: str | None

    def __post_init__(self) -> None:
        if self.tier not in _TIERS:
            raise ValueError(f"tier must be 1, 2 or 3, got {self.tier!r}")
        if not self.token_ids:
            raise ValueError("a bar encodes to at least one token (its end-of-bar token)")
        _require_unique_fields(use.field_id for use in self.fields)


@dataclass(frozen=True, slots=True)
class ReconstructionRecord:
    """One bar's source and decoded log values with typed volume states."""

    source_log_ohlc: tuple[float, float, float, float]
    reconstructed_log_ohlc: tuple[float, float, float, float] | None
    volume_state: str
    source_log_volume: float | None
    reconstructed_log_volume: float | None
    reconstructed_volume_state: str | None
    exact: bool | None

    def __post_init__(self) -> None:
        rebuilt = self.reconstructed_log_ohlc
        if len(self.source_log_ohlc) != 4 or (rebuilt is not None and len(rebuilt) != 4):
            raise ValueError("log OHLC tuples must hold exactly four values")
        if self.volume_state not in _VOLUME_STATES:
            raise ValueError(f"unknown volume_state {self.volume_state!r}")
        if self.reconstructed_volume_state not in _VOLUME_STATES | {None}:
            raise ValueError(
                f"unknown reconstructed_volume_state {self.reconstructed_volume_state!r}"
            )
        if (self.source_log_volume is not None) != (self.volume_state == "positive"):
            raise ValueError("source_log_volume is set iff volume_state is 'positive'")
        if (self.reconstructed_log_volume is not None) != (
            self.reconstructed_volume_state == "positive"
        ):
            raise ValueError(
                "reconstructed_log_volume is set iff reconstructed_volume_state is 'positive'"
            )
        values = [*self.source_log_ohlc, *(rebuilt or ())]
        values += [
            v for v in (self.source_log_volume, self.reconstructed_log_volume) if v is not None
        ]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("log values must be finite")


@dataclass(frozen=True, slots=True)
class FieldFlip:
    field_id: str
    original: int | tuple[int, ...]
    perturbed: int | tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FlipRecord:
    original_token_ids: tuple[int, ...]
    perturbed_token_ids: tuple[int, ...]
    fields: tuple[FieldFlip, ...]

    def __post_init__(self) -> None:
        _require_unique_fields(flip.field_id for flip in self.fields)


def _field_tallies(flags: Iterable[tuple[str, bool]]) -> tuple[Counter[str], Counter[str]]:
    """Per field id: number of values seen, and number whose flag is set."""
    seen: Counter[str] = Counter()
    hit: Counter[str] = Counter()
    for field_id, flag in flags:
        seen[field_id] += 1
        hit[field_id] += int(flag)
    return seen, hit


def _token_counts(bars: Sequence[BarRecord]) -> Counter[int]:
    return Counter(token for bar in bars for token in bar.token_ids)


def tier_coverage(bars: Sequence[BarRecord]) -> dict[str, Any]:
    """Share of bars encoded at tier 1, 2 and 3."""
    if not bars:
        return _unavailable("no bars")
    tiers = Counter(bar.tier for bar in bars)
    shares = {f"tier_{tier}_share": tiers[tier] / len(bars) for tier in _TIERS}
    return {"available": True, "n_bars": len(bars), **shares}


def _validate_strata(top_stratum: str, bottom_stratum: str) -> None:
    if top_stratum == bottom_stratum:
        raise ValueError("top_stratum and bottom_stratum must differ")


def _percentiles(values: list[int]) -> tuple[float, float, float]:
    if len(values) == 1:
        only = float(values[0])
        return only, only, only
    cuts = statistics.quantiles(values, n=100, method="inclusive")
    return cuts[49], cuts[94], cuts[98]


def fertility(
    bars: Sequence[BarRecord], *, top_stratum: str, bottom_stratum: str
) -> dict[str, Any]:
    """Tokens per bar: mean, p50, p95, p99, and the volatility disparity.

    Quantiles follow ``QUANTILE_METHOD``. ``disparity`` is the mean fertility of
    bars labelled ``top_stratum`` divided by that of bars labelled
    ``bottom_stratum``; it is unavailable when either stratum has no bars.
    """
    _validate_strata(top_stratum, bottom_stratum)
    if not bars:
        return _unavailable("no bars")
    lengths = [len(bar.token_ids) for bar in bars]
    top = [len(bar.token_ids) for bar in bars if bar.vol_stratum == top_stratum]
    bottom = [len(bar.token_ids) for bar in bars if bar.vol_stratum == bottom_stratum]
    n_unlabelled = sum(bar.vol_stratum is None for bar in bars)
    if n_unlabelled == len(bars):
        disparity: float | dict[str, Any] = _unavailable("no bar carries a volatility stratum")
    elif not top or not bottom:
        disparity = _unavailable(
            f"no bars in stratum {top_stratum if not top else bottom_stratum!r}"
        )
    else:
        disparity = statistics.fmean(top) / statistics.fmean(bottom)
    p50, p95, p99 = _percentiles(lengths)
    return {
        "available": True,
        "n_bars": len(bars),
        "quantile_method": QUANTILE_METHOD,
        "mean": statistics.fmean(lengths),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "top_stratum": top_stratum,
        "bottom_stratum": bottom_stratum,
        "n_top_stratum_bars": len(top),
        "n_bottom_stratum_bars": len(bottom),
        "n_unlabelled_bars": n_unlabelled,
        "disparity": disparity,
    }


def escape_rates(
    bars: Sequence[BarRecord], *, fit_escape_counts: Mapping[str, tuple[int, int]]
) -> dict[str, Any]:
    """Share of bars with any escaped field, and per-field held-out escape rates.

    A field's rate is over the bars where that field is present. The fit-window
    escape counts ``(below, above)`` are passed through per field.
    """
    for field_id, counts in fit_escape_counts.items():
        if len(counts) != 2:
            raise ValueError(f"fit escape counts for {field_id!r} must be (below, above)")
        for count in counts:
            _require_count(f"fit escape count for {field_id!r}", count)
    seen, escaped = _field_tallies(
        (use.field_id, use.escaped) for bar in bars for use in bar.fields
    )
    fields = {}
    for field_id in sorted(seen.keys() | fit_escape_counts.keys()):
        fit = fit_escape_counts.get(field_id)
        fields[field_id] = {
            "n_values": seen[field_id],
            "escape_rate": escaped[field_id] / seen[field_id]
            if seen[field_id]
            else _unavailable("field never present in the held-out bars"),
            "fit_escape_counts": {"below": fit[0], "above": fit[1]}
            if fit is not None
            else _unavailable("field absent from the fit-window escape counts"),
        }
    return {
        "available": True,
        "n_bars": len(bars),
        "bar_escape_share": sum(any(use.escaped for use in bar.fields) for bar in bars) / len(bars)
        if bars
        else _unavailable("no bars"),
        "fields": fields,
    }


def _validate_vocabulary(
    fit_counts: Mapping[int, int], vocabulary_size: int, starved_below: int, renyi_order: float
) -> None:
    if vocabulary_size < 2:
        raise ValueError(f"vocabulary_size must be at least 2, got {vocabulary_size}")
    if len(fit_counts) != vocabulary_size:
        raise ValueError(
            f"fit_counts has {len(fit_counts)} entries but vocabulary_size is {vocabulary_size}"
        )
    for token_id, count in fit_counts.items():
        _require_count(f"fit count of token {token_id}", count)
    _require_count("starved_below", starved_below)
    if not (renyi_order > 0 and math.isfinite(renyi_order)):
        raise ValueError(f"renyi_order must be a finite value > 0, got {renyi_order}")


def _renyi_entropy(counts: Counter[int], order: float) -> float:
    total = sum(counts.values())
    probabilities = [count / total for count in counts.values()]
    if order == 1:
        return -sum(p * math.log(p) for p in probabilities)
    return math.log(sum(p**order for p in probabilities)) / (1 - order)


def vocabulary_health(
    bars: Sequence[BarRecord],
    *,
    fit_counts: Mapping[int, int],
    vocabulary_size: int,
    starved_below: int,
    renyi_order: float,
) -> dict[str, Any]:
    """Used share, starved share and Rényi efficiency of the vocabulary.

    ``fit_counts`` maps every vocabulary token id to its fit-window count, so it
    must hold ``vocabulary_size`` entries and every held-out token must be in it.

    - used share = |{v in V : v occurs in any held-out bar}| / |V|
    - starved share = |{v in V : fit_counts[v] < starved_below}| / |V|
    - Rényi efficiency (Zouhar et al. 2023) = H_α(p) / log|V|, where p is the
      unigram distribution of all held-out token ids,
      H_α(p) = log(Σ p_i^α) / (1 − α) for α ≠ 1 and H_1(p) = −Σ p_i log p_i
      (Shannon). The log base cancels, so the ratio lies in [0, 1].
    """
    _validate_vocabulary(fit_counts, vocabulary_size, starved_below, renyi_order)
    tokens = _token_counts(bars)
    outside = tokens.keys() - fit_counts.keys()
    if outside:
        raise ValueError(f"held-out token ids outside the vocabulary: {sorted(outside)}")
    starved = sum(count < starved_below for count in fit_counts.values()) / vocabulary_size
    if bars:
        used: float | dict[str, Any] = len(tokens) / vocabulary_size
        efficiency: float | dict[str, Any] = _renyi_entropy(tokens, renyi_order) / math.log(
            vocabulary_size
        )
    else:
        used = efficiency = _unavailable("no held-out bars")
    return {
        "available": True,
        "n_bars": len(bars),
        "vocabulary_size": vocabulary_size,
        "starved_below": starved_below,
        "renyi_order": renyi_order,
        "used_share": used,
        "starved_share": starved,
        "renyi_efficiency": efficiency,
    }


def reconstruction_fidelity(
    records: Sequence[ReconstructionRecord], *, residual_layer: bool
) -> dict[str, Any]:
    """Decode fidelity of the tokenizer.

    Residual layer off: mean absolute error of log open, high, low and close over
    reconstructed records, and of log volume over reconstructed records whose
    source and reconstructed volume are both positive. Zero and unavailable
    volumes are counted, never log-offset into the MAE. Records that could not be
    reconstructed are counted as ``n_unreconstructed`` and excluded from every MAE.

    Residual layer on: share of records whose whole bar round-trips exactly.
    """
    if residual_layer and any(record.exact is None for record in records):
        raise ValueError("residual layer on requires every record's exact flag")
    if not records:
        return _unavailable("no records")
    pairs = [
        (record, record.reconstructed_log_ohlc)
        for record in records
        if record.reconstructed_log_ohlc is not None
    ]
    result: dict[str, Any] = {
        "available": True,
        "residual_layer": residual_layer,
        "n_records": len(records),
        "n_unreconstructed": len(records) - len(pairs),
    }
    if residual_layer:
        exact = sum(record.exact is True for record in records)
        return result | {"exact_round_trip_rate": exact / len(records)}

    if pairs:
        mae_ohlc: dict[str, Any] = {
            name: statistics.fmean(abs(rec.source_log_ohlc[i] - ohlc[i]) for rec, ohlc in pairs)
            for i, name in enumerate(_OHLC)
        }
    else:
        mae_ohlc = _unavailable("no record could be reconstructed")
    positive = [rec for rec, _ in pairs if rec.volume_state == "positive"]
    volume_errors = [
        abs(rec.source_log_volume - rec.reconstructed_log_volume)
        for rec in positive
        if rec.source_log_volume is not None and rec.reconstructed_log_volume is not None
    ]
    zero = [rec for rec in records if rec.volume_state == "zero"]
    return result | {
        "mae_log_ohlc": mae_ohlc,
        "mae_log_volume": statistics.fmean(volume_errors)
        if volume_errors
        else _unavailable("no reconstructed bar with positive source and reconstructed volume"),
        "n_volume_positive": sum(rec.volume_state == "positive" for rec in records),
        "n_volume_mae": len(volume_errors),
        "n_volume_positive_reconstructed_not_positive": len(positive) - len(volume_errors),
        "n_volume_zero": len(zero),
        "n_volume_zero_reconstructed_zero": sum(
            rec.reconstructed_volume_state == "zero" for rec in zero
        ),
        "n_volume_unavailable": sum(rec.volume_state == "unavailable" for rec in records),
    }


def _jensen_shannon(p_counts: Counter[int], q_counts: Counter[int]) -> float:
    """Jensen-Shannon divergence in bits (base 2), so it lies in [0, 1]."""
    p_total, q_total = sum(p_counts.values()), sum(q_counts.values())
    divergence = 0.0
    for token in sorted(p_counts.keys() | q_counts.keys()):
        p, q = p_counts[token] / p_total, q_counts[token] / q_total
        m = (p + q) / 2
        divergence += sum(x * math.log2(x / m) for x in (p, q) if x > 0) / 2
    return divergence


def temporal_drift(
    fit: Sequence[BarRecord],
    later: Mapping[str, Sequence[BarRecord]],
    *,
    fit_counts: Mapping[int, int],
    vocabulary_size: int,
    starved_below: int,
    renyi_order: float,
    top_stratum: str,
    bottom_stratum: str,
) -> dict[str, Any]:
    """Change (later − fit) of the tier shares, mean fertility, used share and
    Rényi efficiency for each later window, plus the base-2 Jensen-Shannon
    divergence between the fit and later token unigram distributions."""
    _validate_vocabulary(fit_counts, vocabulary_size, starved_below, renyi_order)
    _validate_strata(top_stratum, bottom_stratum)
    if not fit:
        return _unavailable("no fit-window bars")

    def point(bars: Sequence[BarRecord]) -> dict[str, float]:
        tiers = tier_coverage(bars)
        vocab = vocabulary_health(
            bars,
            fit_counts=fit_counts,
            vocabulary_size=vocabulary_size,
            starved_below=starved_below,
            renyi_order=renyi_order,
        )
        return {
            **{f"tier_{tier}_share": tiers[f"tier_{tier}_share"] for tier in _TIERS},
            "mean_fertility": fertility(
                bars, top_stratum=top_stratum, bottom_stratum=bottom_stratum
            )["mean"],
            "used_share": vocab["used_share"],
            "renyi_efficiency": vocab["renyi_efficiency"],
        }

    base, base_tokens = point(fit), _token_counts(fit)
    windows: dict[str, Any] = {}
    for label, bars in later.items():
        if not bars:
            windows[label] = _unavailable("no bars in this window")
            continue
        current = point(bars)
        windows[label] = {
            "available": True,
            "n_bars": len(bars),
            **{f"delta_{key}": current[key] - base[key] for key in base},
            "jensen_shannon_divergence": _jensen_shannon(base_tokens, _token_counts(bars)),
        }
    return {"available": True, "windows": windows}


def flip_rate(records: Sequence[FlipRecord], *, perturbation: str) -> dict[str, Any]:
    """Share of bars whose token string changed under ``perturbation``, and per
    field the share of that field's values whose atom (or escape code) changed."""
    if not perturbation:
        raise ValueError("perturbation must describe the perturbation applied")
    if not records:
        return _unavailable("no records")
    seen, changed = _field_tallies(
        (flip.field_id, flip.original != flip.perturbed) for rec in records for flip in rec.fields
    )
    flipped = sum(rec.original_token_ids != rec.perturbed_token_ids for rec in records)
    return {
        "available": True,
        "perturbation": perturbation,
        "n_bars": len(records),
        "token_string_change_share": flipped / len(records),
        "fields": {
            field_id: {"n_values": n, "change_rate": changed[field_id] / n}
            for field_id, n in sorted(seen.items())
        },
    }


def cost_profile(
    *, bars_encoded: int, encode_seconds: float, artifact_bytes: int
) -> dict[str, Any]:
    """Encode throughput (bars per second) and tokenizer artifact size."""
    _require_count("bars_encoded", bars_encoded)
    _require_count("artifact_bytes", artifact_bytes)
    if not (encode_seconds >= 0 and math.isfinite(encode_seconds)):
        raise ValueError(f"encode_seconds must be finite and non-negative, got {encode_seconds}")
    return {
        "available": True,
        "bars_encoded": bars_encoded,
        "encode_seconds": encode_seconds,
        "bars_per_second": bars_encoded / encode_seconds
        if encode_seconds > 0
        else _unavailable("encode time is zero"),
        "artifact_bytes": artifact_bytes,
    }
