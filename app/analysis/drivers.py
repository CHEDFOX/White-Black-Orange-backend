"""What a market moves with, how strongly, and how sure that is.

Weekly changes of the instrument are regressed on weekly changes of the things
it may depend on: the wider market, interest rates, the dollar, oil, gold, fear.
Weekly, because the closes behind a daily figure happen hours apart (Frankfurt
fixes currencies while New York is still open) and daily numbers would blame the
clock. The weeks do not overlap, so each is separate evidence.

Four safeguards against finding what is not there:

* errors that stay valid when volatility changes (HC3);
* a correction for testing several drivers at once (Benjamini-Hochberg);
* the same sign required in both halves of the history;
* each driver's share of the movement by Shapley value, the only split that does
  not depend on the order the drivers are listed in.

Moving together is not leading. Whether a driver's last week says anything about
the instrument's next one is tested separately, and the answer is usually no.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

from app.analysis.registry import MethodInput, MethodSpec, register_method
from app.core.errors import InsufficientDataError

WEEK = 5
MIN_WEEKS = 104
MAX_DRIVERS = 8
FALSE_DISCOVERY = 0.05
# Rates move in points, prices in percent: 0.1 points is an ordinary week.
RATE_STEP = 0.1


def hc3(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares with an intercept: coefficients, HC3 errors, residuals."""
    x = np.column_stack([np.ones(len(x)), x])
    inverse = np.linalg.pinv(x.T @ x)
    beta = inverse @ x.T @ y
    residual = y - x @ beta
    leverage = np.einsum("ij,jk,ik->i", x, inverse, x)
    meat = x * (residual / np.maximum(1 - leverage, 1e-6))[:, None]
    error = np.sqrt(np.diag(inverse @ (meat.T @ meat) @ inverse))
    return beta[1:], error[1:], residual


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    if x.shape[1] == 0:
        return 0.0
    *_, residual = hc3(x, y)
    total = ((y - y.mean()) ** 2).sum()
    return float(1 - (residual**2).sum() / total) if total > 0 else 0.0


def shapley_shares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Split of R-squared between columns: each one's average gain over every order."""
    k = x.shape[1]
    fit = {
        subset: r_squared(x[:, list(subset)], y)
        for size in range(k + 1)
        for subset in combinations(range(k), size)
    }
    out = np.zeros(k)
    for subset, base in fit.items():
        # How many of the k! orders have exactly this set in front of the newcomer.
        orders = math.factorial(len(subset)) * math.factorial(max(k - len(subset) - 1, 0))
        for i in set(range(k)) - set(subset):
            out[i] += orders * (fit[tuple(sorted((*subset, i)))] - base)
    return out / math.factorial(k)


def false_discovery(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    order = np.argsort(p)
    scaled = p[order] * len(p) / (np.arange(len(p)) + 1)
    out = np.empty(len(p))
    out[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return out


def _p(beta: np.ndarray, error: np.ndarray, df: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(error > 0, beta / error, 0.0)
    return 2 * stats.t.sf(np.abs(t), df)


@register_method(
    MethodSpec(
        key="market_drivers",
        version="1.0.0",
        family="dependence",
        display_name="What it depends on",
        description=(
            "Which outside markets and rates this instrument moves with, by how much, how "
            "much of its movement they explain, and whether any of them leads it."
        ),
        purpose="Separate movement that comes from outside from movement of its own.",
        required_inputs=("close", "series"),
        min_observations=MIN_WEEKS * WEEK + 1,
        output_schema={
            "weeks": "number", "explained": "number", "own": "number", "drivers": "list",
            "last_month": "object", "leading": "list",
        },
        missing_data_policy=(
            "Weeks where any driver is unknown are dropped. A driver known for less than half "
            "of the window is left out and named."
        ),
        limitations=(
            "Moving together is not cause, and a sensitivity is an average that can change.",
            "Two drivers that move alike share credit; neither figure is then precise.",
        ),
        references=(
            "MacKinnon and White (1985), HC3 errors",
            "Lipovetsky and Conklin (2001), Shapley value regression",
            "Benjamini and Hochberg (1995), false discovery rate",
        ),
        cost_class="moderate",
        params_schema={"defaults": {"rates": []}},
    )
)
def _market_drivers(data: MethodInput, params: dict[str, Any]) -> dict[str, Any]:
    rates = set(params.get("rates", ()))
    price = np.asarray(data.close, dtype=float)
    # Count back from today, so the last week is a whole one.
    at = np.arange(len(price) - 1, -1, -WEEK)[::-1]
    y = 100 * np.diff(np.log(price[at]))
    names, columns, left_out = [], [], []
    for name, values in data.series.items():
        level = np.asarray(values, dtype=float)[at]
        with np.errstate(invalid="ignore", divide="ignore"):
            change = (
                np.diff(level) / RATE_STEP if name in rates else 100 * np.diff(np.log(level))
            )
        change[~np.isfinite(change)] = np.nan
        usable = ~np.isnan(change)
        if usable.mean() < 0.5 or np.nanstd(change) == 0:
            left_out.append(name)
        else:
            names.append(name)
            columns.append(change)
    if not names or len(names) > MAX_DRIVERS:
        raise InsufficientDataError(
            f"needs 1 to {MAX_DRIVERS} drivers with history, has {len(names)}"
        )
    x = np.column_stack(columns)
    whole = ~np.isnan(x).any(axis=1)
    x_all, x, y_used = x, x[whole], y[whole]
    n = len(y_used)
    if n < MIN_WEEKS:
        raise InsufficientDataError(f"needs {MIN_WEEKS} shared weeks, has {n}")

    beta, error, _ = hc3(x, y_used)
    adjusted = false_discovery(_p(beta, error, n - len(names) - 1))
    shares = shapley_shares(x, y_used)
    halves = [hc3(part_x, part_y)[0] for part_x, part_y in (
        (x[: n // 2], y_used[: n // 2]), (x[n // 2 :], y_used[n // 2 :])
    )]
    explained = float(shares.sum())

    drivers = []
    for i, name in enumerate(names):
        steady = halves[0][i] * halves[1][i] > 0
        drivers.append(
            {
                "name": name,
                "unit": "0.1 points" if name in rates else "1%",
                "sensitivity": round(float(beta[i]), 4),
                "low": round(float(beta[i] - 1.96 * error[i]), 4),
                "high": round(float(beta[i] + 1.96 * error[i]), 4),
                "p_adjusted": round(float(adjusted[i]), 4),
                "share": round(float(shares[i]), 4),
                "steady": bool(steady),
                "real": bool(adjusted[i] <= FALSE_DISCOVERY and steady),
            }
        )

    # Did last week's driver say anything about this week's price?
    both = whole[:-1]
    past, ahead = x_all[:-1][both], y[1:][both]
    lead = [hc3(past[:, [i]], ahead) for i in range(len(names))]
    lead_p = false_discovery(
        np.array([_p(b, e, len(ahead) - 2)[0] for b, e, _ in lead])
    )

    recent = x_all[-4:]
    logged = float(y[-4:].sum())
    # Logs add up and percentages do not: scale the parts to the real change.
    scale = 100 * math.expm1(logged / 100) / logged if logged else 1.0
    last_month: dict[str, Any] = {"moved": round(logged * scale, 2)}
    if not np.isnan(recent).any():
        parts = (recent * beta).sum(axis=0) * scale
        last_month |= {
            "from": {n: round(float(v), 2) for n, v in zip(names, parts, strict=True)},
            "own": round(float(logged * scale - parts.sum()), 2),
        }
    return {
        "weeks": n,
        "explained": round(explained, 4),
        "own": round(1 - explained, 4),
        "drivers": sorted(drivers, key=lambda d: -d["share"]),
        "leading": [
            {"name": name, "p_adjusted": round(float(p), 4)}
            for name, p in zip(names, lead_p, strict=True) if p <= FALSE_DISCOVERY
        ],
        "last_month": last_month,
        "left_out": left_out,
    }
