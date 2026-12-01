"""Secondary scoring of variance forecasts, beside ``forecast_scoring.qlike_scores``.

Same conventions as ``forecast_scoring``: pure functions, JSON-serialisable panels, M-11
origin weighting by symbol-day (``groups``), non-finite values refused, an unavailable
metric reported as ``{"available": False, "reason": ...}``. Kept in its own module so the
released ``forecast_scoring`` source stays byte-identical. Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from typing import Any

from liq.metrics.forecast_scoring import (
    _panel,
    _require_finite,
    _require_lengths,
    _unavailable,
)


def log_squared_error_scores(
    predicted_variance: Sequence[float],
    realized_variance: Sequence[float],
    groups: Sequence[Hashable],
) -> dict[str, Any]:
    """Log-scale squared error (ln h − ln σ²)², on origins with realized σ² > 0 only.

    Origins with σ² = 0 are dropped and counted in ``n_zero_outcomes_excluded``; the
    remaining origins keep the M-11 weighting among themselves. The kept set depends only
    on the outcomes, so two forecasts of the same targets are scored on the same origins
    and ``forecast_scoring.versus_baseline`` can pair them. Not robust to proxy noise,
    unlike QLIKE. Lower is better.
    """
    _require_lengths(predicted_variance, realized_variance, groups)
    _require_finite("variances", *predicted_variance, *realized_variance)
    if any(h <= 0 for h in predicted_variance):
        raise ValueError("predicted variance must be > 0")
    if any(rv < 0 for rv in realized_variance):
        raise ValueError("realized variance must be >= 0")
    kept = [
        (math.log(h) - math.log(rv)) ** 2
        for h, rv in zip(predicted_variance, realized_variance, strict=True)
        if rv > 0
    ]
    if not kept:
        return _unavailable("no origin with a positive realized variance")
    kept_groups = [g for g, rv in zip(groups, realized_variance, strict=True) if rv > 0]
    return _panel(
        "log_squared_error",
        kept,
        kept_groups,
        n_zero_outcomes_excluded=len(groups) - len(kept),
    )
