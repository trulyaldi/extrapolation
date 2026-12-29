"""Opt-in limit estimates. No reference values or trained parameters are used."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._validation import model_name, optional_b_fixed, optional_n_fit


@dataclass(frozen=True)
class Limit:
    """An estimate in input units. Spread is descriptive, never a confidence limit."""

    value: float
    correction: float
    status: str
    n: int
    supported: int
    attempted: int
    spread: float | None
    flags: tuple[str, ...]
    shrinkage: float | None = None
    energy_limit: float | None = None


def _inputs(x, y, energy, n_fit, error_bound):
    arrays = [np.asarray(v, dtype=float) for v in (x, y)]
    if energy is not None:
        arrays.append(np.asarray(energy, dtype=float))
    if any(v.ndim != 1 or v.shape != arrays[0].shape for v in arrays):
        raise ValueError("Expected equally long one-dimensional series.")
    size = len(arrays[0])
    k = optional_n_fit(n_fit, size) or size
    if k < 3:
        raise ValueError("At least three distinct positive basis sizes are required.")
    if error_bound is not None:
        if energy is not None:
            raise ValueError("error_bound is for a single free-rate series only.")
        arrays.append(np.broadcast_to(np.asarray(error_bound, float), (size,)))
    order = np.argsort(arrays[0][:k])
    values = [v[:k][order] for v in arrays]
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("All fitted observations must be finite.")
    if values[0][0] <= 0 or np.any(np.diff(values[0]) <= 0):
        raise ValueError("Basis sizes must be positive and distinct.")
    if error_bound is not None and np.any(values[-1] < 0):
        raise ValueError("Negative error bound.")
    return values


def _gaps(a, b, xmax, model):
    """Positive t(b)-t(a), using the fitted maximum for B units."""
    if model == "power_law":
        with np.errstate(over="ignore"):
            ratio = (b - a) / a
        return np.where(np.isfinite(ratio), np.log1p(ratio), np.log(b) - np.log(a))
    if model == "sqrt_exponential":
        return ((b - a) / (np.sqrt(b) + np.sqrt(a))) / np.sqrt(xmax)
    return (b - a) / xmax


def _log_exprel(z):
    """log((exp(z)-1)/z), extended continuously at zero."""
    t = np.abs(z)
    # Taylor expansion at zero avoids subtracting nearly equal logarithms.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.where(t < np.finfo(float).eps**0.25,
                        z / 2 + z*z / 24,
                        np.maximum(z, 0) + np.log(-np.expm1(-t)) - np.log(t))


def _tail_argument(u, v, log_ratio):
    """Solve for q=B*v from two signed differences sharing a sign."""
    # The log ratio of the two absolute secant slopes increases from zero.
    # In log(q), the analytic upper bound handles unequal spacings.
    logr = np.log(u) - np.log(v)
    target = log_ratio - logr
    hi = np.log(np.logaddexp(0., log_ratio)) - logr
    # log(exprel(ru)/exprel(-u)) <= (1+r)u, r=gap1/gap2.
    lo = np.log(target) - np.logaddexp(0., logr)
    with np.errstate(under="ignore", over="ignore"):
        for _ in range(np.finfo(float).nmant + 8):
            mid = (lo + hi) / 2
            lhs = _log_exprel(np.exp(mid + logr)) - _log_exprel(-np.exp(mid))
            left = lhs < target
            lo = np.where(left, mid, lo)
            hi = np.where(left, hi, mid)
        return np.exp((lo + hi) / 2)


def _single(x, y, model, fixed, bound):
    n = len(x)
    if np.all(y == y[-1]):
        return Limit(float(y[-1]), 0., "constant", n, 0, 0, None, ("rate_unknown",))
    scale = np.max(np.abs(y))
    with np.errstate(over="ignore"):
        z = y - y[-1]
    if not np.isfinite(z).all():
        z = y / scale - y[-1] / scale
    else:
        scale = np.max(np.abs(z))
        z = z / scale
    flags = []
    if np.any(np.diff(z) > 0) and np.any(np.diff(z) < 0):
        flags.append("reversal")
    if n == 3 and fixed is None:
        flags.append("saturated")
    with np.errstate(all="ignore"):
        if fixed is None:
            i = np.arange(n - 2)
            j = (i + n - 1) // 2
            u = _gaps(x[i], x[j], x[-1], model)
            v = _gaps(x[j], x[-1], x[-1], model)
            a, b = z[j] - z[i], -z[j]
            # Both secants must stay ordered even under the input bounds.
            # Roundoff safeguard only. Decimal measurement precision is unknown.
            tol = np.maximum(np.finfo(float).eps * np.abs(y),
                             0. if bound is None else bound) / scale
            first = np.abs(a) - tol[i] - tol[j]
            last = np.abs(b) + tol[j] + tol[-1]
            lr = np.log(np.abs(a)) - np.log(np.abs(b))
            support = ((np.sign(a) == np.sign(b)) & (np.abs(b) > tol[j]+tol[-1])
                       & (u > 0) & (v > 0) & (first*v > last*u)
                       & (lr > np.log(u) - np.log(v)))
            q = _tail_argument(u[support], v[support], lr[support])
            delta = b[support] / np.expm1(q)
        else:
            q = fixed * _gaps(x[:-1], x[-1], x[-1], model)
            support = q > 0
            delta = -z[:-1][support] / np.expm1(q[support])
        votes = np.zeros(len(support))
        votes[support] = delta
        support &= np.isfinite(votes) & np.isfinite(y[-1] + votes*scale)
        votes[~support] = 0.
        count = int(support.sum())
        if count < len(votes):
            flags.append("unsupported_contrasts")
        if count*2 <= len(votes):
            return Limit(float(y[-1]), 0., "fallback", n, count, len(votes),
                         None, tuple(flags))
        # Unsupported triples vote for persistence. Require majority agreement
        # on direction, preventing a half-supported median on an even split.
        if max((votes > 0).sum(), (votes < 0).sum())*2 <= len(votes):
            return Limit(float(y[-1]), 0., "fallback", n, count, len(votes),
                         None, tuple(flags + ["no_majority_direction"]))
        center = np.median(votes)
        correction = center * scale
        value = float(y[-1] + correction)
        if not np.isfinite(value):
            return Limit(float(y[-1]), 0., "fallback", n, count, len(votes),
                         None, tuple(flags + ["numeric_range"]))
        if abs(center) > np.ptp(z):
            flags.append("beyond_range")
        if value == y[-1]:
            flags.append("below_resolution")
        mad = float(scale*np.median(np.abs(votes-center))) if len(votes)>1 else None
        return Limit(value, float(correction), "estimated", n, count,
                     len(votes), mad, tuple(flags))


def _linked(x, y, e, model, gamma):
    """Use the observed energy gaps as a covariate, propagating diagnostics."""
    energy = _single(x, e, model, None, None)
    n = len(x)
    flags = ["energy_" + name for name in energy.flags]
    if np.all(y == y[-1]):
        return Limit(float(y[-1]), 0., "constant", n, 0, 0, None, tuple(flags))
    if np.any(np.diff(y) > 0) and np.any(np.diff(y) < 0):
        flags.append("reversal")

    def fallback(why):
        return Limit(float(y[-1]), 0., "fallback", n, 0, n-1, None,
                     tuple(flags + [why]), energy_limit=energy.value)

    if energy.status != "estimated" or energy.correction >= 0:
        return fallback("unresolved_energy")
    with np.errstate(all="ignore"):
        d = (e[:-1] - e[-1]) / (-energy.correction)
        if not np.all(d > 0):
            return fallback("last_energy_not_lowest")
        t = np.expm1(gamma*np.log1p(d))
        if not (np.isfinite(t).all() and np.all(t > 0)):
            return fallback("unresolved_covariate")
        scale = np.max(np.abs(y-y[-1]))
        z = (y-y[-1])/scale
        secant = np.median(-z[:-1]/t)
        norm = t.max()
        a, b = -np.diff(np.r_[t/norm, 0.]), np.diff(z)
        beta = (a @ b) / (a @ a)
        residual = b - beta*a
        signal = beta**2 * (a @ a)
        noise = (residual @ residual)/(n-2)
        weight = signal / (signal + noise)
        # Consensus between no change, the anchored median, and difference OLS.
        slope = np.median([0., secant, beta/norm])
        correction = scale * (weight * slope)
        value = float(y[-1] + correction)
        if not np.isfinite(value) or not np.isfinite(weight):
            return fallback("numeric_range")
        if slope == 0:
            return fallback("discordant_slopes")
        if abs(correction) > np.ptp(y):
            flags.append("beyond_range")
        if value == y[-1]:
            flags.append("below_resolution")
        return Limit(value, float(correction), "linked", n, n-1, n-1,
                     None, tuple(flags), float(weight), energy.value)


def estimate_limit(x, y, *, model="power_law", b_fixed=None, n_fit=None,
                   energy=None, gamma=None, error_bound=None) -> Limit:
    """Estimate a limit for at least three distinct positive basis sizes.

    Select the first n_fit rows, then sort. Reject missing or duplicate data.
    The default assumes a power tail. The other two families and b_fixed use
    the original package's B convention with x_max from the fitted rows only.
    error_bound optionally supplies absolute y error bounds for screening
    secants. A fallback returns the last observation and must not be presented
    as an extrapolation. A three-point result cannot validate the chosen law.

    For a property, optionally supply paired decreasing energies AND an explicit
    positive gamma for the hypothesis y-C proportional to (E-E_inf)**gamma.
    No automatic column-name rules, confidence intervals or reference fitting.
    """
    family = model_name(model)
    fixed = optional_b_fixed(b_fixed)
    if fixed is not None and (error_bound is not None or energy is not None):
        raise ValueError("b_fixed is a standalone option.")
    vals = _inputs(x, y, energy, n_fit, error_bound)
    if energy is None:
        if gamma is not None:
            raise ValueError("gamma requires energy.")
        return _single(vals[0], vals[1], family, fixed,
                       vals[2] if error_bound is not None else None)
    if gamma is None or not np.isfinite(float(gamma)) or float(gamma) <= 0:
        raise ValueError("Provide a finite positive gamma with energy.")
    return _linked(*vals, family, float(gamma))
