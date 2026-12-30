"""Calibration of the Gamma/CIR Laplace transform to RLT estimates.

Given RLT estimates Lambda_hat_T(u_k) on a grid u_1 < ... < u_K (K >= 2), the
Gamma/CIR parameters are recovered by non-linear least squares::

    (alpha_hat, beta_hat) = argmin_{alpha, beta > 0}
        sum_{k=1}^K [ Lambda_hat_T(u_k) - (1 + u_k / beta)^(-alpha) ]^2

with the optimisation carried out in bounded log-parameterisation
(log alpha, log beta).  The identified structural quantities are::

    theta_hat            = alpha_hat / beta_hat        (= long-run mean variance)
    xi2_over_kappa_hat   = 2 / beta_hat                (= xi^2 / kappa)
    stationary_var_hat   = alpha_hat / beta_hat^2      (= theta xi^2 / (2 kappa))

(kappa and xi are *not* separately identified from the marginal RLT: the map
(kappa, theta, xi) -> (c kappa, theta, sqrt(c) xi) leaves alpha and beta
unchanged).

For over-identified grids (K > 2) a HAC (Newey-West) sandwich covariance and a
Wald-type over-identification statistic are provided::

    J = T * (R' g_bar)' (R' Omega R)^(-1) (R' g_bar)  ~  chi^2_{K-2},

where g_bar = mean_j m_j - L(u; theta_hat), m_j are daily cosine averages,
Omega is the HAC long-run covariance of the daily residual series, and the
columns of R span the orthogonal complement of the NLS Jacobian (so that the
NLS first-order conditions make R' g_bar the (K-2)-dimensional over-identifying
residual).  A circular block bootstrap over days provides finite-sample
standard errors, confidence intervals and a bootstrap p-value for J.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.stats import chi2

from .rlt import gamma_laplace

__all__ = [
    "U_GRID",
    "GammaLaplaceFit",
    "fit_gamma_laplace",
    "newey_west_long_run_covariance",
    "overidentification_test",
    "hac_inference",
    "block_bootstrap_calibration",
    "circular_block_indices",
]

U_GRID = np.array([0.5, 1.25, 2.5, 3.75], dtype=float)


@dataclass
class GammaLaplaceFit:
    """Result of fitting L(u; alpha, beta) = (1 + u/beta)^(-alpha) by NLS."""

    alpha: float
    beta: float
    theta: float
    xi2_over_kappa: float
    stationary_variance: float
    u: np.ndarray
    lambda_hat: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    sse: float
    rmse: float
    success: bool
    message: str
    nfev: int
    n_starts: int

    def to_dict(self) -> dict:
        """Scalar summary (JSON friendly)."""
        keys = [
            "alpha", "beta", "theta", "xi2_over_kappa", "stationary_variance",
            "sse", "rmse", "success", "message", "nfev", "n_starts",
        ]
        return {k: getattr(self, k) for k in keys}


def _validate_fit_inputs(u, lambda_hat) -> tuple[np.ndarray, np.ndarray]:
    u_arr = np.atleast_1d(np.asarray(u, dtype=float))
    lam = np.atleast_1d(np.asarray(lambda_hat, dtype=float))
    if u_arr.ndim != 1 or lam.ndim != 1 or u_arr.shape != lam.shape:
        raise ValueError("u and lambda_hat must be 1-D arrays of equal length")
    if u_arr.size < 2:
        raise ValueError("at least two grid points are required to fit (alpha, beta)")
    if np.any(~np.isfinite(u_arr)) or np.any(u_arr <= 0.0):
        raise ValueError("u grid values must be finite and > 0")
    if np.any(~np.isfinite(lam)):
        raise ValueError("lambda_hat must be finite")
    if np.unique(u_arr).size < 2:
        raise ValueError("u grid must contain at least two distinct values")
    return u_arr, lam


def _laplace_and_jac_log(u: np.ndarray, log_params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L(u) and dL/d(log alpha, log beta) for log-parameterised Gamma LT."""
    alpha = float(np.exp(log_params[0]))
    beta = float(np.exp(log_params[1]))
    log_term = np.log1p(u / beta)
    lt = np.exp(-alpha * log_term)
    d_log_alpha = -alpha * lt * log_term
    d_log_beta = lt * alpha * u / (beta + u)
    return lt, np.column_stack([d_log_alpha, d_log_beta])


def _laplace_jac_natural(u: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """dL/d(alpha, beta) at (alpha, beta)."""
    log_term = np.log1p(u / beta)
    lt = np.exp(-alpha * log_term)
    d_alpha = -lt * log_term
    d_beta = lt * alpha * u / (beta * (beta + u))
    return np.column_stack([d_alpha, d_beta])


def fit_gamma_laplace(
    u,
    lambda_hat,
    *,
    initial: tuple[float, float] | None = None,
    alpha_bounds: tuple[float, float] = (1e-4, 1e3),
    beta_bounds: tuple[float, float] = (1e-4, 1e4),
    n_starts: int = 4,
) -> GammaLaplaceFit:
    """Fit (alpha, beta) > 0 to RLT estimates by bounded non-linear least squares.

    Parameters
    ----------
    u, lambda_hat : 1-D arrays of equal length K >= 2 (u > 0).
    initial : optional (alpha, beta) warm start (used e.g. by the bootstrap).
    alpha_bounds, beta_bounds : positive bounds enforced via log-parameters.
    n_starts : number of multi-starts when ``initial`` is not supplied.
    """
    u_arr, lam = _validate_fit_inputs(u, lambda_hat)
    if not (alpha_bounds[0] > 0 and alpha_bounds[1] > alpha_bounds[0]):
        raise ValueError("alpha_bounds must satisfy 0 < low < high")
    if not (beta_bounds[0] > 0 and beta_bounds[1] > beta_bounds[0]):
        raise ValueError("beta_bounds must satisfy 0 < low < high")

    lb = np.log(np.array([alpha_bounds[0], beta_bounds[0]], dtype=float))
    ub = np.log(np.array([alpha_bounds[1], beta_bounds[1]], dtype=float))

    starts: list[np.ndarray] = []
    if initial is not None:
        a0, b0 = float(initial[0]), float(initial[1])
        if not (np.isfinite(a0) and np.isfinite(b0) and a0 > 0 and b0 > 0):
            raise ValueError("initial must contain positive finite (alpha, beta)")
        starts.append(np.clip(np.log([a0, b0]), lb, ub))
    else:
        # Crude mean guess from L(u) ~ 1 - u theta at the smallest u.
        theta_guess = (1.0 - lam[0]) / u_arr[0]
        if not np.isfinite(theta_guess) or not (1e-3 < theta_guess < 1e3):
            theta_guess = 0.5
        for a0 in np.geomspace(0.5, 8.0, num=max(int(n_starts), 1)):
            b0 = a0 / theta_guess
            starts.append(np.clip(np.log([a0, b0]), lb, ub))

    def residual(log_params: np.ndarray) -> np.ndarray:
        alpha = np.exp(log_params[0])
        beta = np.exp(log_params[1])
        return gamma_laplace(u_arr, alpha, beta) - lam

    def jacobian(log_params: np.ndarray) -> np.ndarray:
        return _laplace_and_jac_log(u_arr, log_params)[1]

    best = None
    for x0 in starts:
        res = least_squares(
            residual,
            x0,
            jac=jacobian,
            bounds=(lb, ub),
            method="trf",
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=500,
        )
        if best is None or res.cost < best.cost:
            best = res

    alpha = float(np.exp(best.x[0]))
    beta = float(np.exp(best.x[1]))
    fitted = gamma_laplace(u_arr, alpha, beta)
    residuals = lam - fitted
    sse = float(np.sum(residuals**2))
    return GammaLaplaceFit(
        alpha=alpha,
        beta=beta,
        theta=alpha / beta,
        xi2_over_kappa=2.0 / beta,
        stationary_variance=alpha / beta**2,
        u=u_arr,
        lambda_hat=lam,
        fitted=fitted,
        residuals=residuals,
        sse=sse,
        rmse=float(np.sqrt(sse / u_arr.size)),
        success=bool(best.success),
        message=str(best.message),
        nfev=int(best.nfev),
        n_starts=len(starts),
    )


def _resolve_max_lag(max_lag: int | None, t_len: int) -> int:
    """Default HAC lag: min(100, max(10, T // 40)) days, capped at T - 1.

    For the paper calibration (T = 4000 days, kappa = 0.02) this gives 100
    days, about twice the volatility half-life (35 days); much shorter lags
    (e.g. the Newey-West rule of thumb) severely over-reject because the
    volatility autocorrelation is truncated.
    """
    if max_lag is None:
        max_lag = min(100, max(10, t_len // 40))
    if int(max_lag) != max_lag or max_lag < 0:
        raise ValueError("max_lag must be a non-negative integer or None")
    return int(min(int(max_lag), t_len - 1))


def newey_west_long_run_covariance(x, max_lag: int | None = None, kernel: str = "bartlett") -> np.ndarray:
    """HAC long-run covariance of the mean of a (T, K) daily series.

    Omega = Gamma_0 + sum_{l=1}^L w_l (Gamma_l + Gamma_l'), where
    Gamma_l = (1/T) sum_t (x_t - xbar)(x_{t-l} - xbar)' and w_l = 1 - l/(L+1)
    for the Bartlett kernel.  The covariance of the sample mean is Omega / T.
    Default ``max_lag`` is min(100, max(10, T // 40)).
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("x must have shape (T, K) with T >= 2")
    if kernel != "bartlett":
        raise ValueError("only the Bartlett kernel is implemented")
    t_len, k_dim = arr.shape
    if np.any(~np.isfinite(arr)):
        raise ValueError("x must be finite")
    lag_max = _resolve_max_lag(max_lag, t_len)
    xc = arr - arr.mean(axis=0, keepdims=True)
    omega = xc.T @ xc / t_len
    for lag in range(1, lag_max + 1):
        weight = 1.0 - lag / (lag_max + 1.0)
        gamma_l = xc[lag:].T @ xc[:-lag] / t_len
        omega = omega + weight * (gamma_l + gamma_l.T)
    return omega


def _overid_from_series(daily_resid: np.ndarray, residuals_bar: np.ndarray,
                        jac_resid: np.ndarray, max_lag: int | None) -> dict:
    """Compute the over-identification Wald statistic from daily residual series."""
    t_len, k_dim = daily_resid.shape
    if k_dim <= 2:
        return {"j_stat": 0.0, "j_df": 0, "j_pvalue": 1.0}
    basis = null_space(jac_resid.T)  # K x (K-2): orthogonal to col(Jacobian)
    df = basis.shape[1]
    if df == 0:
        return {"j_stat": 0.0, "j_df": 0, "j_pvalue": 1.0}
    omega = newey_west_long_run_covariance(daily_resid, max_lag=max_lag)
    omega_r = basis.T @ omega @ basis
    g_r = basis.T @ residuals_bar
    stat = float(t_len * g_r @ np.linalg.pinv(omega_r, rcond=1e-12) @ g_r)
    return {"j_stat": stat, "j_df": int(df), "j_pvalue": float(chi2.sf(stat, df))}


def overidentification_test(daily_moments, fit: GammaLaplaceFit, max_lag: int | None = None) -> dict:
    """HAC over-identification test of the Gamma LT on an over-identified grid.

    ``daily_moments`` has shape (T, K): day-j averages of the RLT cosines at
    the K grid points.  Returns J, degrees of freedom K-2 and the chi-square
    p-value (J = 0, df = 0, p = 1 when K <= 2).  ``max_lag=None`` uses
    min(100, max(10, T // 40)) days.
    """
    daily = np.asarray(daily_moments, dtype=float)
    if daily.ndim != 2 or daily.shape[1] != fit.u.size or daily.shape[0] < 2:
        raise ValueError("daily_moments must have shape (T, K) matching fit.u")
    residuals_bar = daily.mean(axis=0) - fit.fitted
    daily_resid = daily - fit.fitted[None, :]
    jac_resid = -_laplace_jac_natural(fit.u, fit.alpha, fit.beta)
    return _overid_from_series(daily_resid, residuals_bar, jac_resid, max_lag)


def hac_inference(fit: GammaLaplaceFit, daily_moments, max_lag: int | None = None) -> dict:
    """HAC sandwich standard errors, delta-method CIs and over-identification test.

    Returns a flat dictionary with derived-parameter standard errors
    (``se_alpha``, ``se_beta``, ``se_theta``, ``se_xi2_over_kappa``), 95%
    confidence intervals, and J-test fields.
    """
    daily = np.asarray(daily_moments, dtype=float)
    if daily.ndim != 2 or daily.shape[1] != fit.u.size or daily.shape[0] < 2:
        raise ValueError("daily_moments must have shape (T, K) matching fit.u")
    t_len = daily.shape[0]
    max_lag = _resolve_max_lag(max_lag, t_len)
    alpha, beta = fit.alpha, fit.beta
    jac_log = _laplace_and_jac_log(fit.u, np.log([alpha, beta]))[1]  # (K, 2)
    omega_daily = newey_west_long_run_covariance(daily, max_lag=max_lag)
    cov_lam = omega_daily / t_len

    a_mat = jac_log.T @ jac_log
    b_mat = jac_log.T @ (t_len * cov_lam) @ jac_log
    a_inv = np.linalg.inv(a_mat)
    cov_log = a_inv @ b_mat @ a_inv / t_len

    def grad(ga: float, gb: float) -> np.ndarray:
        return np.array([ga, gb], dtype=float)

    theta = alpha / beta
    xi2 = 2.0 / beta
    svar = alpha / beta**2
    grads = {
        "alpha": grad(alpha, 0.0),
        "beta": grad(0.0, beta),
        "theta": grad(theta, -theta),
        "xi2_over_kappa": grad(0.0, -xi2),
        "stationary_variance": grad(svar, -2.0 * svar),
    }
    out: dict = {"max_lag": int(max_lag), "n_days": int(t_len)}
    for name, g in grads.items():
        se = float(np.sqrt(max(g @ cov_log @ g, 0.0)))
        out[f"se_{name}"] = se
    # Log-scale CIs for positive quantities are better behaved in small samples.
    se_log_alpha = float(np.sqrt(cov_log[0, 0]))
    se_log_beta = float(np.sqrt(cov_log[1, 1]))
    out["ci_alpha"] = (float(np.exp(np.log(alpha) - 1.96 * se_log_alpha)),
                       float(np.exp(np.log(alpha) + 1.96 * se_log_alpha)))
    out["ci_beta"] = (float(np.exp(np.log(beta) - 1.96 * se_log_beta)),
                      float(np.exp(np.log(beta) + 1.96 * se_log_beta)))
    out["ci_theta"] = (float(theta - 1.96 * out["se_theta"]), float(theta + 1.96 * out["se_theta"]))
    out["ci_xi2_over_kappa"] = (float(xi2 - 1.96 * out["se_xi2_over_kappa"]),
                                float(xi2 + 1.96 * out["se_xi2_over_kappa"]))
    out.update(overidentification_test(daily, fit, max_lag=max_lag))
    return out


def circular_block_indices(n: int, block_len: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Circular (wrap-around) block bootstrap indices, shape (n_boot, n)."""
    if int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    if int(block_len) != block_len or block_len < 1:
        raise ValueError("block_len must be a positive integer")
    if int(n_boot) != n_boot or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    block_len = int(block_len)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return idx.reshape(n_boot, n_blocks * block_len)[:, :n]


def block_bootstrap_calibration(
    u,
    daily_moments,
    fit: GammaLaplaceFit,
    *,
    n_boot: int = 400,
    block_len: int | None = None,
    max_lag: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    compute_j: bool = True,
) -> dict:
    """Circular block bootstrap over days for RLT calibration and J-test.

    The bootstrap is null-imposed: each sample resamples circular blocks of
    centred daily moments ``daily - mean(daily)``, adds back the fitted
    Gamma transform ``L(u; fit)``, and re-estimates (alpha, beta) by NLS on
    the resampled mean transform.  When ``compute_j`` is true the HAC
    over-identification statistic is recomputed on every sample, giving a
    bootstrap p-value for J alongside the chi-square p-value.
    """
    if rng is not None and seed is not None:
        raise ValueError("pass either 'rng' or 'seed', not both")
    gen = rng if rng is not None else np.random.default_rng(seed)
    daily = np.asarray(daily_moments, dtype=float)
    u_arr, lam = _validate_fit_inputs(u, fit.lambda_hat)
    if daily.ndim != 2 or daily.shape[1] != u_arr.size:
        raise ValueError("daily_moments must have shape (T, K) matching u")
    if not np.allclose(u_arr, fit.u):
        raise ValueError("u must match fit.u")
    t_len = daily.shape[0]
    if t_len < 2:
        raise ValueError("need at least two days for the block bootstrap")
    max_lag = _resolve_max_lag(max_lag, t_len)
    if block_len is None:
        block_len = min(100, max(10, t_len // 40))
    if int(block_len) != block_len or block_len < 1:
        raise ValueError("block_len must be a positive integer or None")

    idx = circular_block_indices(t_len, block_len, n_boot, gen)
    boot = {k: np.empty(n_boot) for k in ("alpha", "beta", "theta", "xi2_over_kappa")}
    j_boot = np.full(n_boot, np.nan)
    j_obs = overidentification_test(daily, fit, max_lag=max_lag) if compute_j else None
    k_dim = u_arr.size
    # Null-imposed bootstrap DGP: resample centred daily moments and add back
    # the fitted transform, so the bootstrap mean is centred at L(u; fit).
    centred = daily - daily.mean(axis=0, keepdims=True)
    for b in range(n_boot):
        sample = fit.fitted[None, :] + centred[idx[b]]
        lam_b = sample.mean(axis=0)
        fit_b = fit_gamma_laplace(u_arr, lam_b, initial=(fit.alpha, fit.beta), n_starts=1)
        boot["alpha"][b] = fit_b.alpha
        boot["beta"][b] = fit_b.beta
        boot["theta"][b] = fit_b.theta
        boot["xi2_over_kappa"][b] = fit_b.xi2_over_kappa
        if compute_j and k_dim > 2:
            jac_resid = -_laplace_jac_natural(u_arr, fit_b.alpha, fit_b.beta)
            resid_bar = lam_b - fit_b.fitted
            daily_resid = sample - fit_b.fitted[None, :]
            j_boot[b] = _overid_from_series(daily_resid, resid_bar, jac_resid, max_lag)["j_stat"]

    out: dict = {
        "n_boot": int(n_boot),
        "block_len": int(block_len),
        "max_lag": int(max_lag),
    }
    for name, draws in boot.items():
        out[f"boot_se_{name}"] = float(np.std(draws, ddof=1))
        out[f"boot_ci_{name}"] = (
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        )
        out[f"boot_mean_{name}"] = float(np.mean(draws))
    if compute_j and k_dim > 2:
        out["j_stat"] = float(j_obs["j_stat"])
        out["j_df"] = int(j_obs["j_df"])
        out["j_pvalue"] = float(j_obs["j_pvalue"])
        out["j_pvalue_boot"] = float((1.0 + np.sum(j_boot >= j_obs["j_stat"])) / (n_boot + 1.0))
        out["j_boot_median"] = float(np.nanmedian(j_boot))
        out["j_boot_95pct"] = float(np.nanpercentile(j_boot, 95.0))
    return out
