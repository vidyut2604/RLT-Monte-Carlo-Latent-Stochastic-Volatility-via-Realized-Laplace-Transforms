"""Exact CIR stochastic-variance simulation and Heston log-price increments.

Model (daily time units)::

    dV_t = kappa * (theta - V_t) dt + xi * sqrt(V_t) dB_t
    dX_t = alpha_t dt + sqrt(V_t) dW_t,          d<W, B>_t = rho dt

The CIR transition is sampled *exactly* from the scaled non-central chi-square
law and the initial variance is drawn from the stationary Gamma distribution::

    V_{t+Delta} | V_t ~ c * chi'^2_d(lambda)
    c     = xi^2 (1 - e^{-kappa Delta}) / (4 kappa)
    d     = 4 kappa theta / xi^2          (= 2 * shape of the stationary Gamma)
    lambda = V_t e^{-kappa Delta} / c

so that E[V_{t+Delta} | V_t] and Var(V_{t+Delta} | V_t) equal the exact CIR
conditional moments.  The stationary law is Gamma(alpha, rate=beta) with

    alpha = 2 kappa theta / xi^2,      beta = 2 kappa / xi^2,
    E[V] = alpha / beta = theta,       Var(V) = theta xi^2 / (2 kappa).

Log-price increments use the leverage-matched Euler coupling::

    Z^V_i  = (V_{i+1} - E[V_{i+1} | V_i]) / sd(V_{i+1} | V_i)   (standardised
             exact CIR innovation, skewness O(sqrt(Delta))),
    Z^W_i  = rho Z^V_i + sqrt(1 - rho^2) eps_i,     eps_i ~ N(0, 1),
    dX_i   = alpha_{t_i} Delta + sqrt(V_i Delta) Z^W_i.

Corr(Z^W_i, Z^V_i) = rho exactly, and as Delta -> 0 the joint law converges to
the Heston/CIR diffusion.  An Euler-Maruyama baseline (full truncation) is
included for discretisation-error comparisons.

References
----------
Cox, Ingersoll & Ross (1985), Econometrica; Broadie & Kaya (2006), Management
Science; Todorov & Tauchen (2012), Annals of Statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

import numpy as np

__all__ = [
    "CIRParams",
    "HestonBatch",
    "cir_transition_moments",
    "simulate_cir_paths",
    "simulate_cir_euler",
    "simulate_heston_paths",
    "simulate_heston_paths_euler",
    "iter_heston_batches",
    "iter_regime_switching_batches",
    "iter_lognormal_sv_batches",
]


def _resolve_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    """Return a Generator from ``rng``/``seed`` (never both)."""
    if rng is not None and seed is not None:
        raise ValueError("pass either 'rng' or 'seed', not both")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        return rng
    return np.random.default_rng(seed)


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return value


@dataclass(frozen=True)
class CIRParams:
    """Parameters of the CIR variance process in daily units."""

    kappa: float
    theta: float
    xi: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "kappa", _positive("kappa", self.kappa))
        object.__setattr__(self, "theta", _positive("theta", self.theta))
        object.__setattr__(self, "xi", _positive("xi", self.xi))

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / xi^2; the Feller condition is ratio >= 1."""
        return 2.0 * self.kappa * self.theta / self.xi**2

    @property
    def feller_holds(self) -> bool:
        return self.feller_ratio >= 1.0

    @property
    def alpha(self) -> float:
        """Shape of the stationary Gamma law, alpha = 2 kappa theta / xi^2."""
        return 2.0 * self.kappa * self.theta / self.xi**2

    @property
    def beta(self) -> float:
        """Rate (inverse scale) of the stationary Gamma law, beta = 2 kappa / xi^2."""
        return 2.0 * self.kappa / self.xi**2

    @property
    def xi2_over_kappa(self) -> float:
        """Identified ratio xi^2 / kappa = 2 / beta."""
        return self.xi**2 / self.kappa

    @property
    def stationary_mean(self) -> float:
        return self.theta

    @property
    def stationary_variance(self) -> float:
        return self.theta * self.xi**2 / (2.0 * self.kappa)

    @property
    def half_life(self) -> float:
        """Half-life of variance shocks, ln(2) / kappa (in days)."""
        return float(np.log(2.0) / self.kappa)

    def scaled(self, c: float) -> "CIRParams":
        """Return (c*kappa, theta, sqrt(c)*xi), which preserves (alpha, beta)."""
        c = _positive("c", c)
        return CIRParams(self.kappa * c, self.theta, self.xi * np.sqrt(c))

    def with_theta(self, theta: float) -> "CIRParams":
        return CIRParams(self.kappa, theta, self.xi)


def cir_transition_moments(
    v: np.ndarray | float, params: CIRParams, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CIR conditional mean and variance of V_{t+delta} given V_t = v."""
    delta = _positive("delta", delta)
    v_arr = np.asarray(v, dtype=float)
    if np.any(~np.isfinite(v_arr)) or np.any(v_arr < 0.0):
        raise ValueError("v must be finite and non-negative")
    e = np.exp(-params.kappa * delta)
    one_minus_e = -np.expm1(-params.kappa * delta)
    mean = params.theta * one_minus_e + e * v_arr
    var = v_arr * params.xi**2 / params.kappa * e * one_minus_e
    var = var + params.theta * params.xi**2 / (2.0 * params.kappa) * one_minus_e**2
    return mean, var


def _stationary_gamma_draw(params: CIRParams, size: int, rng: np.random.Generator) -> np.ndarray:
    return rng.gamma(shape=params.alpha, scale=1.0 / params.beta, size=size)


def simulate_cir_paths(
    params: CIRParams,
    n_steps: int,
    delta: float,
    n_paths: int = 1,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    x0: np.ndarray | float | None = None,
) -> np.ndarray:
    """Simulate exact CIR paths of shape ``(n_paths, n_steps + 1)``.

    If ``x0`` is None the initial variance is drawn from the stationary
    Gamma(alpha, rate=beta) law, so the simulated path is stationary.
    """
    if int(n_steps) != n_steps or n_steps < 0:
        raise ValueError("n_steps must be a non-negative integer")
    if int(n_paths) != n_paths or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")
    delta = _positive("delta", delta)
    gen = _resolve_rng(rng, seed)
    n_steps = int(n_steps)
    n_paths = int(n_paths)

    e = float(np.exp(-params.kappa * delta))
    c = params.xi**2 * (-np.expm1(-params.kappa * delta)) / (4.0 * params.kappa)
    d = 4.0 * params.kappa * params.theta / params.xi**2
    lam_scale = e / c

    v = np.empty(n_paths, dtype=float)
    if x0 is None:
        v[:] = _stationary_gamma_draw(params, n_paths, gen)
    else:
        x0_arr = np.asarray(x0, dtype=float)
        if x0_arr.ndim == 0:
            x0_arr = np.full(n_paths, float(x0_arr))
        if x0_arr.shape != (n_paths,):
            raise ValueError(f"x0 must be a scalar or have shape ({n_paths},)")
        if np.any(~np.isfinite(x0_arr)) or np.any(x0_arr < 0.0):
            raise ValueError("x0 must be finite and non-negative")
        v[:] = x0_arr

    out = np.empty((n_paths, n_steps + 1), dtype=float)
    out[:, 0] = v
    for i in range(n_steps):
        lam = np.maximum(v * lam_scale, 0.0)
        v = c * gen.noncentral_chisquare(d, lam, size=n_paths)
        out[:, i + 1] = v
    return out


def simulate_cir_euler(
    params: CIRParams,
    n_steps: int,
    delta: float,
    n_paths: int = 1,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    x0: np.ndarray | float | None = None,
    clamp: bool = True,
) -> np.ndarray:
    """Euler-Maruyama CIR baseline (full truncation when ``clamp=True``).

    V_{i+1} = V_i + kappa (theta - V_i) Delta + xi sqrt(max(V_i, 0)) sqrt(Delta) Z_i
    followed by V_{i+1} <- max(V_{i+1}, 0) if ``clamp``.  Returned with the
    same shape convention as :func:`simulate_cir_paths`.
    """
    if int(n_steps) != n_steps or n_steps < 0:
        raise ValueError("n_steps must be a non-negative integer")
    if int(n_paths) != n_paths or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")
    delta = _positive("delta", delta)
    gen = _resolve_rng(rng, seed)
    n_steps = int(n_steps)
    n_paths = int(n_paths)

    v = np.empty(n_paths, dtype=float)
    if x0 is None:
        v[:] = _stationary_gamma_draw(params, n_paths, gen)
    else:
        x0_arr = np.asarray(x0, dtype=float)
        if x0_arr.ndim == 0:
            x0_arr = np.full(n_paths, float(x0_arr))
        if x0_arr.shape != (n_paths,):
            raise ValueError(f"x0 must be a scalar or have shape ({n_paths},)")
        if np.any(~np.isfinite(x0_arr)) or np.any(x0_arr < 0.0):
            raise ValueError("x0 must be finite and non-negative")
        v[:] = x0_arr

    out = np.empty((n_paths, n_steps + 1), dtype=float)
    out[:, 0] = v
    sqrt_delta = np.sqrt(delta)
    for i in range(n_steps):
        z = gen.standard_normal(n_paths)
        v_pos = np.maximum(v, 0.0) if clamp else v
        v = v + params.kappa * (params.theta - v) * delta
        v = v + params.xi * np.sqrt(v_pos) * sqrt_delta * z
        if clamp:
            v = np.maximum(v, 0.0)
        out[:, i + 1] = v
    return out


def _prepare_drift(drift: np.ndarray | float, n_days: int, steps_per_day: int) -> np.ndarray:
    """Broadcast an optional drift ``alpha_t`` (per unit time) to (n_days, steps)."""
    arr = np.asarray(drift, dtype=float)
    if arr.ndim == 0:
        arr = np.broadcast_to(arr, (n_days, steps_per_day))
    elif arr.shape == (n_days,):
        arr = np.broadcast_to(arr[:, None], (n_days, steps_per_day))
    elif arr.shape == (n_days, steps_per_day):
        pass
    else:
        raise ValueError(
            "drift must be a scalar, shape (n_days,) or shape (n_days, steps_per_day)"
        )
    if np.any(~np.isfinite(arr)):
        raise ValueError("drift must be finite")
    return arr


@dataclass
class HestonBatch:
    """A contiguous block of simulated Heston paths (used for streaming stats)."""

    day_start: int
    returns: np.ndarray  # (n_paths, chunk_days, steps_per_day)
    delta: float
    variance_start: np.ndarray | None = None


def _iter_price_batches(
    day_params: Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_days: int,
    steps_per_day: int,
    n_paths: int,
    rho: float,
    drift_2d: np.ndarray,
    has_drift: bool,
    rng: np.random.Generator,
    v0: np.ndarray,
    chunk_days: int,
) -> Iterator[HestonBatch]:
    """Shared exact-CIR + leverage-coupled-Euler price simulator.

    ``day_params(day)`` returns arrays ``(kappa, theta, xi)`` of length n_paths.
    The Markov state (if any) lives inside that closure.
    """
    delta = 1.0 / steps_per_day
    srho = float(np.sqrt(max(1.0 - rho * rho, 0.0)))
    v = np.asarray(v0, dtype=float).copy()
    if v.shape != (n_paths,):
        raise ValueError("v0 has the wrong shape")
    noncentral = rng.noncentral_chisquare
    normal = rng.standard_normal

    for start in range(0, n_days, chunk_days):
        nd = min(chunk_days, n_days - start)
        n_steps = nd * steps_per_day
        r_flat = np.empty((n_steps, n_paths), dtype=float)
        for d in range(nd):
            kappa, theta, xi = day_params(start + d)
            one_minus_e = -np.expm1(-kappa * delta)
            e = np.exp(-kappa * delta)
            c = xi**2 * one_minus_e / (4.0 * kappa)
            df = 4.0 * kappa * theta / xi**2
            lam_scale = e / c
            if rho != 0.0:
                var_a = xi**2 / kappa * e * one_minus_e
                var_b = theta * xi**2 / (2.0 * kappa) * one_minus_e**2
                mean0 = theta * one_minus_e
            base = d * steps_per_day
            for s in range(steps_per_day):
                v_next = noncentral(df, np.maximum(v * lam_scale, 0.0))
                v_next = v_next * c
                if rho != 0.0:
                    zv = (v_next - mean0 - e * v) / np.sqrt(var_a * v + var_b)
                    zw = rho * zv + srho * normal(n_paths)
                else:
                    zw = normal(n_paths)
                # Non-negativity clamp is justified: sqrt(V) requires V >= 0.
                r = np.sqrt(np.maximum(v, 0.0) * delta) * zw
                if has_drift:
                    r = r + drift_2d[start + d, s] * delta
                r_flat[base + s] = r
                v = v_next
        returns = r_flat.reshape(nd, steps_per_day, n_paths).transpose(2, 0, 1)
        yield HestonBatch(day_start=start, returns=returns, delta=delta)


def _validate_batch_args(n_days: int, steps_per_day: int, n_paths: int, rho: float, chunk_days: int) -> None:
    if int(n_days) != n_days or n_days < 1:
        raise ValueError("n_days must be a positive integer")
    if int(steps_per_day) != steps_per_day or steps_per_day < 1:
        raise ValueError("steps_per_day must be a positive integer")
    if int(n_paths) != n_paths or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")
    if int(chunk_days) != chunk_days or chunk_days < 1:
        raise ValueError("chunk_days must be a positive integer")
    rho = float(rho)
    if not np.isfinite(rho) or abs(rho) > 1.0:
        raise ValueError("rho must be in [-1, 1]")


def _expand_params(params: CIRParams | Sequence[CIRParams], n_paths: int) -> list[CIRParams]:
    if isinstance(params, CIRParams):
        return [params] * n_paths
    params = list(params)
    if len(params) == 1:
        return params * n_paths
    if len(params) != n_paths:
        raise ValueError("provide one CIRParams or a sequence of length n_paths")
    if not all(isinstance(p, CIRParams) for p in params):
        raise TypeError("params entries must be CIRParams instances")
    return params


def iter_heston_batches(
    params: CIRParams | Sequence[CIRParams],
    n_days: int,
    steps_per_day: int,
    n_paths: int,
    rho: float = 0.0,
    drift: np.ndarray | float = 0.0,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    x0: np.ndarray | float | None = None,
    chunk_days: int = 25,
) -> Iterator[HestonBatch]:
    """Stream stationary Heston paths in day-aligned chunks.

    ``params`` may be a single CIRParams or one per path (useful for
    invariance experiments).  Yields :class:`HestonBatch` objects with returns
    of shape ``(n_paths, chunk_days, steps_per_day)``.
    """
    _validate_batch_args(n_days, steps_per_day, n_paths, rho, chunk_days)
    gen = _resolve_rng(rng, seed)
    plist = _expand_params(params, n_paths)
    kappa = np.array([p.kappa for p in plist], dtype=float)
    theta = np.array([p.theta for p in plist], dtype=float)
    xi = np.array([p.xi for p in plist], dtype=float)
    drift_2d = _prepare_drift(drift, n_days, steps_per_day)
    has_drift = bool(np.any(drift_2d != 0.0))
    rho = float(rho)

    if x0 is None:
        shape = np.array([p.alpha for p in plist], dtype=float)
        scale = 1.0 / np.array([p.beta for p in plist], dtype=float)
        v0 = gen.gamma(shape=shape, scale=scale)
    else:
        v0 = np.asarray(x0, dtype=float)
        if v0.ndim == 0:
            v0 = np.full(n_paths, float(v0))
        if v0.shape != (n_paths,) or np.any(~np.isfinite(v0)) or np.any(v0 < 0.0):
            raise ValueError(f"x0 must be finite, non-negative, shape ({n_paths},) or scalar")

    def day_params(day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return kappa, theta, xi

    yield from _iter_price_batches(
        day_params, n_days, steps_per_day, n_paths, rho, drift_2d, has_drift,
        gen, v0, chunk_days,
    )


def iter_regime_switching_batches(
    regime_params: Sequence[CIRParams],
    p01: float,
    p10: float,
    n_days: int,
    steps_per_day: int,
    n_paths: int,
    rho: float = 0.0,
    drift: np.ndarray | float = 0.0,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    x0: np.ndarray | float | None = None,
    chunk_days: int = 25,
) -> Iterator[HestonBatch]:
    """Regime-switching CIR/Heston paths (two-state Markov chain on days).

    The regime evolves at day boundaries with P(1|0) = p01 and P(0|1) = p10;
    within a day the CIR transition is exact with that regime's parameters.
    Because regime changes are persistent and V carries over across switches,
    the unconditional law of V is well approximated by a 50/50 mixture of the
    two regime Gamma laws (used as an approximate population reference in the
    misspecification experiment).
    """
    _validate_batch_args(n_days, steps_per_day, n_paths, rho, chunk_days)
    regime_params = list(regime_params)
    if len(regime_params) != 2 or not all(isinstance(p, CIRParams) for p in regime_params):
        raise ValueError("regime_params must contain exactly two CIRParams")
    p01, p10 = float(p01), float(p10)
    if not (0.0 < p01 < 1.0) or not (0.0 < p10 < 1.0):
        raise ValueError("p01 and p10 must lie in (0, 1)")
    gen = _resolve_rng(rng, seed)
    drift_2d = _prepare_drift(drift, n_days, steps_per_day)
    has_drift = bool(np.any(drift_2d != 0.0))
    rho = float(rho)

    p0, p1 = regime_params
    pi1 = p01 / (p01 + p10)
    state = (gen.random(n_paths) < pi1).astype(np.int8)
    if x0 is None:
        shape = np.where(state == 0, p0.alpha, p1.alpha)
        scale = np.where(state == 0, 1.0 / p0.beta, 1.0 / p1.beta)
        v0 = gen.gamma(shape=shape, scale=scale)
    else:
        v0 = np.asarray(x0, dtype=float)
        if v0.ndim == 0:
            v0 = np.full(n_paths, float(v0))
        if v0.shape != (n_paths,) or np.any(~np.isfinite(v0)) or np.any(v0 < 0.0):
            raise ValueError(f"x0 must be finite, non-negative, shape ({n_paths},) or scalar")

    first = {"flag": True}

    def day_params(day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal state
        if not first["flag"]:
            u = gen.random(n_paths)
            state = np.where(state == 0, (u < p01).astype(np.int8), (u >= p10).astype(np.int8))
        first["flag"] = False
        kappa = np.where(state == 0, p0.kappa, p1.kappa)
        theta = np.where(state == 0, p0.theta, p1.theta)
        xi = np.where(state == 0, p0.xi, p1.xi)
        return kappa, theta, xi

    yield from _iter_price_batches(
        day_params, n_days, steps_per_day, n_paths, rho, drift_2d, has_drift,
        gen, v0, chunk_days,
    )


def iter_lognormal_sv_batches(
    log_mean: float,
    log_sd: float,
    kappa: float,
    n_days: int,
    steps_per_day: int,
    n_paths: int,
    rho: float = 0.0,
    drift: np.ndarray | float = 0.0,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    chunk_days: int = 50,
) -> Iterator[HestonBatch]:
    """Lognormal stochastic volatility (exact log-OU variance, Euler price).

    d log V_t = kappa (log_mean - log V_t) dt + log_sd sqrt(2 kappa) dB_t, so
    log V is stationary N(log_mean, log_sd^2) and V has a heavy right tail.
    The log-variance AR(1) is applied with ``scipy.signal.lfilter``; the same
    Gaussian shock Z_i drives the leverage-coupled price increment
    ``dX_i = sqrt(V_i Delta) (rho Z_i + sqrt(1-rho^2) eps_i)``.
    """
    _validate_batch_args(n_days, steps_per_day, n_paths, rho, chunk_days)
    log_sd = _positive("log_sd", log_sd)
    kappa = _positive("kappa", kappa)
    if not np.isfinite(log_mean):
        raise ValueError("log_mean must be finite")
    gen = _resolve_rng(rng, seed)
    drift_2d = _prepare_drift(drift, n_days, steps_per_day)
    has_drift = bool(np.any(drift_2d != 0.0))
    rho = float(rho)
    srho = float(np.sqrt(max(1.0 - rho * rho, 0.0)))

    from scipy.signal import lfilter

    delta = 1.0 / steps_per_day
    phi = float(np.exp(-kappa * delta))
    shock_sd = log_sd * np.sqrt(-np.expm1(-2.0 * kappa * delta))
    y = log_mean + log_sd * gen.standard_normal(n_paths)

    for start in range(0, n_days, chunk_days):
        nd = min(chunk_days, n_days - start)
        n_steps = nd * steps_per_day
        z = gen.standard_normal((n_paths, n_steps))
        eps = gen.standard_normal((n_paths, n_steps))
        zi = (phi * (y - log_mean))[:, None]
        w, _ = lfilter([1.0], [1.0, -phi], shock_sd * z, axis=1, zi=zi)
        y_path = log_mean + w  # log V after each step
        log_v_start = np.empty((n_paths, n_steps), dtype=float)
        log_v_start[:, 0] = y
        log_v_start[:, 1:] = y_path[:, :-1]
        r = np.exp(0.5 * log_v_start) * np.sqrt(delta) * (rho * z + srho * eps)
        if has_drift:
            drift_flat = drift_2d[start:start + nd, :].reshape(1, n_steps)
            r = r + drift_flat * delta
        y = y_path[:, -1]
        returns = r.reshape(n_paths, nd, steps_per_day)
        yield HestonBatch(day_start=start, returns=returns, delta=delta)


def simulate_heston_paths(
    params: CIRParams,
    n_days: int,
    steps_per_day: int,
    rho: float = 0.0,
    drift: np.ndarray | float = 0.0,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    x0: np.ndarray | float | None = None,
    return_variance: bool = True,
):
    """Simulate one stationary Heston path by exact CIR + coupled price Euler.

    Returns ``(variance, returns)`` with variance of shape ``(n_days*steps + 1,)``
    and returns of shape ``(n_days, steps_per_day)``.  With
    ``return_variance=False`` only returns are returned.
    """
    _validate_batch_args(n_days, steps_per_day, 1, rho, 1)
    gen = _resolve_rng(rng, seed)
    delta = 1.0 / steps_per_day
    rho = float(rho)
    srho = float(np.sqrt(max(1.0 - rho * rho, 0.0)))
    drift_2d = _prepare_drift(drift, n_days, steps_per_day)

    e = float(np.exp(-params.kappa * delta))
    c = params.xi**2 * (-np.expm1(-params.kappa * delta)) / (4.0 * params.kappa)
    d = 4.0 * params.kappa * params.theta / params.xi**2
    lam_scale = e / c
    var_a = params.xi**2 / params.kappa * e * (-np.expm1(-params.kappa * delta))
    var_b = params.theta * params.xi**2 / (2.0 * params.kappa) * (-np.expm1(-params.kappa * delta)) ** 2
    mean0 = params.theta * (-np.expm1(-params.kappa * delta))

    if x0 is None:
        v = float(_stationary_gamma_draw(params, 1, gen)[0])
    else:
        v = float(x0)
        if not np.isfinite(v) or v < 0.0:
            raise ValueError("x0 must be finite and non-negative")

    n_steps = n_days * steps_per_day
    variance = np.empty(n_steps + 1, dtype=float)
    variance[0] = v
    returns = np.empty((n_days, steps_per_day), dtype=float)
    sqrt_delta = np.sqrt(delta)
    for day in range(n_days):
        for s in range(steps_per_day):
            v_next = c * float(gen.noncentral_chisquare(d, max(v * lam_scale, 0.0)))
            eps = float(gen.standard_normal())
            if rho != 0.0:
                zv = (v_next - mean0 - e * v) / np.sqrt(var_a * v + var_b)
                zw = rho * zv + srho * eps
            else:
                zw = eps
            returns[day, s] = drift_2d[day, s] * delta + np.sqrt(max(v, 0.0) * delta) * zw
            v = v_next
            variance[day * steps_per_day + s + 1] = v
    if return_variance:
        return variance, returns
    return returns


def simulate_heston_paths_euler(
    params: CIRParams,
    n_days: int,
    steps_per_day: int,
    rho: float = 0.0,
    drift: np.ndarray | float = 0.0,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    x0: float | None = None,
    return_variance: bool = True,
):
    """Joint Euler-Maruyama baseline for (V, X) with leverage ``rho``.

    Both processes are discretised with the same Brownian shocks
    dW = rho dB + sqrt(1-rho^2) dB_perp and full truncation of V in the
    diffusion coefficients.  Useful for discretisation-error comparisons.
    """
    _validate_batch_args(n_days, steps_per_day, 1, rho, 1)
    gen = _resolve_rng(rng, seed)
    delta = 1.0 / steps_per_day
    rho = float(rho)
    srho = float(np.sqrt(max(1.0 - rho * rho, 0.0)))
    drift_2d = _prepare_drift(drift, n_days, steps_per_day)
    sqrt_delta = np.sqrt(delta)

    v = float(_stationary_gamma_draw(params, 1, gen)[0]) if x0 is None else float(x0)
    if not np.isfinite(v) or v < 0.0:
        raise ValueError("x0 must be finite and non-negative")
    n_steps = n_days * steps_per_day
    variance = np.empty(n_steps + 1, dtype=float)
    variance[0] = v
    returns = np.empty((n_days, steps_per_day), dtype=float)
    for day in range(n_days):
        for s in range(steps_per_day):
            z_b = float(gen.standard_normal())
            z_perp = float(gen.standard_normal())
            v_pos = max(v, 0.0)
            z_w = rho * z_b + srho * z_perp
            returns[day, s] = drift_2d[day, s] * delta + np.sqrt(v_pos * delta) * z_w
            v = v + params.kappa * (params.theta - v) * delta + params.xi * np.sqrt(v_pos) * sqrt_delta * z_b
            v = max(v, 0.0)
            variance[day * steps_per_day + s + 1] = v
    if return_variance:
        return variance, returns
    return returns
