"""Realized Laplace Transform (RLT) estimators and benchmark quantities.

For a log-price semimartingale X sampled at grid spacing Delta_n = T / n::

    V_T(X, Delta_n, u)     = Delta_n * sum_{i=1}^n cos(sqrt(2 u / Delta_n) * dX_i)
    Lambda_hat_T(u)        = V_T(X, Delta_n, u) / T
                           = (1 / n) * sum_{i=1}^n cos(sqrt(2 u / Delta_n) * dX_i)

For the continuous Heston/CIR model, Todorov & Tauchen (2012) show that as
Delta_n -> 0 and then T -> infinity::

    Lambda_hat_T(u) -> Lambda(u) = E[e^{-u V}],      u >= 0,

where V has the stationary Gamma(alpha, rate=beta) law.  The closed-form
Gamma/CIR Laplace transform is::

    L(u; alpha, beta) = (1 + u / beta)^(-alpha).

The conditional Gaussian covariance kernel for one conditionally Gaussian
increment sqrt(V) Z (Z ~ N(0, 1), V independent of Z) at frequencies x, y is::

    F(x, y) = E[cos(x sqrt(V) Z) cos(y sqrt(V) Z)]
            = 0.5 * [ L((x - y)^2 / 2) + L((x + y)^2 / 2) ].

For the RLT frequencies x = sqrt(2u), y = sqrt(2v)::

    F(sqrt(2u), sqrt(2v)) = 0.5 * [ L((sqrt(u) - sqrt(v))^2)
                                  + L((sqrt(u) + sqrt(v))^2) ].

This kernel drives the intraday-noise variance of the RLT::

    Var(cos(sqrt(2u) sqrt(V) Z) | V) averaged over V
        = F(sqrt(2u), sqrt(2u)) - L(2u)
        = 0.5 * (1 + L(4u)) - L(2u)  ==  v_intra(u),

so the discretisation-noise standard deviation of Lambda_hat_T(u) is
sqrt(Delta_n * v_intra(u) / T) at leading order.

References: Todorov & Tauchen (2012), "Realized Laplace transforms for
pure-jump semimartingales", Annals of Statistics 40(2), 1233-1262.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "gamma_laplace",
    "gamma_mixture_laplace",
    "lognormal_laplace",
    "rlt_cosines",
    "rlt_lambda",
    "rlt_vt",
    "rlt_daily_moments",
    "conditional_gaussian_covariance",
    "rlt_covariance_kernel",
    "rlt_kernel_estimate",
    "intraday_noise_variance",
    "realized_variance",
    "bipower_variation",
    "realized_variance_rate",
    "bipower_variation_rate",
    "realized_variance_daily",
    "bipower_variation_daily",
]


def _check_delta(delta_n: float) -> float:
    delta_n = float(delta_n)
    if not np.isfinite(delta_n) or delta_n <= 0.0:
        raise ValueError(f"delta_n must be finite and > 0, got {delta_n!r}")
    return delta_n


def _check_u(u) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(u, dtype=float))
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("u must be a non-empty scalar or 1-D array")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("u must be finite and >= 0")
    return arr


def _check_returns(log_returns) -> np.ndarray:
    arr = np.asarray(log_returns, dtype=float)
    if arr.size == 0:
        raise ValueError("log_returns must not be empty")
    if np.any(~np.isfinite(arr)):
        raise ValueError("log_returns must be finite")
    return arr


def gamma_laplace(u, alpha: float, beta: float):
    """Gamma/CIR Laplace transform L(u; alpha, beta) = (1 + u / beta)^(-alpha)."""
    alpha = float(alpha)
    beta = float(beta)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha!r}")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    arr = np.asarray(u, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("u must be finite and >= 0")
    return (1.0 + arr / beta) ** (-alpha)


def gamma_mixture_laplace(u, components: list[tuple[float, float]], weights=None):
    """Laplace transform of a finite mixture of Gamma laws.

    ``components`` is a list of ``(alpha, beta)`` pairs (shape/rate) and
    ``weights`` an optional vector of mixture weights (default uniform).
    Returns ``sum_j w_j (1 + u / beta_j)^(-alpha_j)``.
    """
    if len(components) == 0:
        raise ValueError("components must be non-empty")
    k = len(components)
    if weights is None:
        w = np.full(k, 1.0 / k)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (k,) or np.any(w < 0.0) or not np.isfinite(w).all() or w.sum() <= 0.0:
            raise ValueError("weights must be non-negative, finite and match components")
        w = w / w.sum()
    arr = np.asarray(u, dtype=float)
    out = np.zeros(arr.shape, dtype=float)
    for (alpha, beta), wj in zip(components, w):
        out = out + wj * gamma_laplace(arr, alpha, beta)
    return out


def lognormal_laplace(u, log_mean: float, log_sd: float):
    """Laplace transform of V = exp(log_mean + log_sd * Z), Z ~ N(0,1).

    Evaluated with Gauss-Hermite quadrature (no closed form in elementary
    functions); provided as a benchmark for the misspecification experiment.
    """
    arr = np.asarray(u, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("u must be finite and >= 0")
    if not np.isfinite(log_mean) or not np.isfinite(log_sd) or log_sd < 0.0:
        raise ValueError("log_mean must be finite and log_sd finite and >= 0")
    nodes, weights = np.polynomial.hermite.hermgauss(240)
    z = np.sqrt(2.0) * nodes
    v_nodes = np.exp(log_mean + log_sd * z)
    weights = weights / np.sqrt(np.pi)
    flat = np.atleast_1d(arr).ravel()
    out = np.exp(-np.outer(flat, v_nodes)) @ weights
    return out.reshape(arr.shape) if arr.ndim > 0 else float(out[0])


def rlt_cosines(log_returns, delta_n: float, u) -> np.ndarray:
    """Cosine summands cos(sqrt(2u/Delta_n) * dX_i) with shape (K, *returns.shape)."""
    delta_n = _check_delta(delta_n)
    u_arr = _check_u(u)
    r = _check_returns(log_returns)
    scale = np.sqrt(2.0 * u_arr / delta_n)
    return np.cos(scale.reshape((-1,) + (1,) * r.ndim) * r[None, ...])


def rlt_lambda(log_returns, delta_n: float, u) -> np.ndarray:
    """Normalised RLT Lambda_hat_T(u) = V_T / T (mean cosine), shape (K,)."""
    cos = rlt_cosines(log_returns, delta_n, u)
    return cos.mean(axis=tuple(range(1, cos.ndim)))


def rlt_vt(log_returns, delta_n: float, u) -> np.ndarray:
    """Realized Laplace transform V_T = Delta_n * sum_i cos(...), shape (K,)."""
    delta_n = _check_delta(delta_n)
    r = _check_returns(log_returns)
    cos = rlt_cosines(r, delta_n, u)
    return delta_n * cos.sum(axis=tuple(range(1, cos.ndim)))


def rlt_daily_moments(returns_2d, delta_n: float, u) -> np.ndarray:
    """Daily averages of RLT cosines, shape (n_days, K).

    ``returns_2d`` has shape (n_days, steps_per_day) with ``delta_n`` the
    length of one intraday step in days.  Averaging the rows over days gives
    Lambda_hat_T(u).
    """
    arr = _check_returns(returns_2d)
    if arr.ndim != 2:
        raise ValueError("returns_2d must have shape (n_days, steps_per_day)")
    cos = rlt_cosines(arr, delta_n, u)  # (K, n_days, steps)
    return cos.mean(axis=-1).T


def conditional_gaussian_covariance(x, y, alpha: float, beta: float):
    """Conditional Gaussian second-moment kernel F(x, y).

    F(x, y) = E[cos(x sqrt(V) Z) cos(y sqrt(V) Z)]
            = 0.5 * [L((x-y)^2/2) + L((x+y)^2/2)].
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    diff = 0.5 * (x_arr - y_arr) ** 2
    summ = 0.5 * (x_arr + y_arr) ** 2
    return 0.5 * (gamma_laplace(diff, alpha, beta) + gamma_laplace(summ, alpha, beta))


def rlt_covariance_kernel(u, v, alpha: float, beta: float):
    """F at RLT frequencies x = sqrt(2u), y = sqrt(2v) (see module docstring)."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    if np.any(u_arr < 0.0) or np.any(v_arr < 0.0) or np.any(~np.isfinite(u_arr)) or np.any(~np.isfinite(v_arr)):
        raise ValueError("u and v must be finite and >= 0")
    su, sv = np.sqrt(u_arr), np.sqrt(v_arr)
    return 0.5 * (gamma_laplace((su - sv) ** 2, alpha, beta) + gamma_laplace((su + sv) ** 2, alpha, beta))


def rlt_kernel_estimate(log_returns, delta_n: float, u, v) -> np.ndarray:
    """Empirical second-moment kernel: mean_i cos(lambda_u r_i) cos(lambda_v r_i).

    ``u`` and ``v`` are paired (same length K); returns shape (K,).
    """
    delta_n = _check_delta(delta_n)
    u_arr, v_arr = _check_u(u), _check_u(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError("u and v must have the same shape")
    r = _check_returns(log_returns).ravel()
    cu = np.cos(np.sqrt(2.0 * u_arr / delta_n)[:, None] * r[None, :])
    cv = np.cos(np.sqrt(2.0 * v_arr / delta_n)[:, None] * r[None, :])
    return (cu * cv).mean(axis=1)


def intraday_noise_variance(u, alpha: float, beta: float) -> np.ndarray:
    """v_intra(u) = F(sqrt(2u), sqrt(2u)) - L(2u) = 0.5(1 + L(4u)) - L(2u)."""
    u_arr = _check_u(u)
    return 0.5 * (1.0 + gamma_laplace(4.0 * u_arr, alpha, beta)) - gamma_laplace(2.0 * u_arr, alpha, beta)


def realized_variance(log_returns) -> float:
    """Realized variance RV = sum_i r_i^2 (total over the sample)."""
    r = _check_returns(log_returns)
    return float(np.sum(r * r))


def bipower_variation(log_returns) -> float:
    """Bipower variation BV = (pi/2) sum_{i>=2} |r_i| |r_{i-1}| (total sample)."""
    r = _check_returns(log_returns).ravel()
    if r.size < 2:
        return 0.0
    return float(0.5 * np.pi * np.sum(np.abs(r[1:] * r[:-1])))


def realized_variance_rate(log_returns, delta_n: float) -> float:
    """Time-averaged RV per day: RV / T with T = n * Delta_n."""
    r = _check_returns(log_returns)
    delta_n = _check_delta(delta_n)
    t_span = r.size * delta_n
    return realized_variance(r) / t_span


def bipower_variation_rate(log_returns, delta_n: float) -> float:
    """Time-averaged BV per day: BV / T with T = n * Delta_n."""
    r = _check_returns(log_returns)
    delta_n = _check_delta(delta_n)
    t_span = r.size * delta_n
    return bipower_variation(r) / t_span


def realized_variance_daily(returns_2d) -> np.ndarray:
    """Within-day realized variance sum_i r_{j,i}^2, shape (n_days,)."""
    r = _check_returns(returns_2d)
    if r.ndim != 2:
        raise ValueError("returns_2d must have shape (n_days, steps_per_day)")
    return np.sum(r * r, axis=1)


def bipower_variation_daily(returns_2d) -> np.ndarray:
    """Within-day bipower variation (pi/2) sum |r_{j,i}| |r_{j,i-1}|, shape (n_days,)."""
    r = _check_returns(returns_2d)
    if r.ndim != 2:
        raise ValueError("returns_2d must have shape (n_days, steps_per_day)")
    if r.shape[1] < 2:
        return np.zeros(r.shape[0], dtype=float)
    return 0.5 * np.pi * np.sum(np.abs(r[:, 1:] * r[:, :-1]), axis=1)
