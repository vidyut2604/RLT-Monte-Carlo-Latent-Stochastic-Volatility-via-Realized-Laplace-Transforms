"""Tests for Gamma/CIR Laplace-transform calibration and inference."""

import numpy as np
import pytest

from rlt_sim.calibration import (
    U_GRID,
    _laplace_and_jac_log,
    block_bootstrap_calibration,
    circular_block_indices,
    fit_gamma_laplace,
    hac_inference,
    newey_west_long_run_covariance,
    overidentification_test,
)
from rlt_sim.rlt import gamma_laplace, lognormal_laplace


ALPHA = 2 * 0.02 * 0.5 / 0.07**2
BETA = 2 * 0.02 / 0.07**2


def test_exact_recovery_on_noise_free_grid():
    lam = gamma_laplace(U_GRID, ALPHA, BETA)
    fit = fit_gamma_laplace(U_GRID, lam)
    assert fit.success
    assert fit.alpha == pytest.approx(ALPHA, rel=1e-7)
    assert fit.beta == pytest.approx(BETA, rel=1e-7)
    assert fit.theta == pytest.approx(0.5, rel=1e-7)
    assert fit.xi2_over_kappa == pytest.approx(0.245, rel=1e-7)
    assert fit.stationary_variance == pytest.approx(0.06125, rel=1e-7)
    assert fit.sse < 1e-16
    assert fit.rmse == pytest.approx(np.sqrt(fit.sse / 4))
    assert fit.u.shape == (4,) and fit.fitted.shape == (4,) and fit.residuals.shape == (4,)
    assert fit.alpha > 0 and fit.beta > 0


def test_two_point_grid_matches_exactly():
    u = np.array([0.5, 2.0])
    lam = gamma_laplace(u, ALPHA, BETA)
    fit = fit_gamma_laplace(u, lam)
    assert fit.alpha == pytest.approx(ALPHA, rel=1e-7)
    assert fit.beta == pytest.approx(BETA, rel=1e-7)
    assert fit.sse < 1e-16

    # For an attainable two-point target (ratio of log-transforms > u1/u2),
    # the two parameters solve the two equations exactly.
    lam_feasible = gamma_laplace(u, 3.0, 5.0) + np.array([0.01, -0.01])
    fit2 = fit_gamma_laplace(u, lam_feasible)
    np.testing.assert_allclose(fit2.fitted, lam_feasible, rtol=1e-6)
    assert fit2.alpha > 0 and fit2.beta > 0
    # An unattainable pair (too steep) produces a boundary solution but
    # remains finite and positive.
    fit3 = fit_gamma_laplace(u, np.array([0.8, 0.3]))
    assert 0.0 < fit3.alpha < 1e3 and 1e-4 <= fit3.beta <= 1e4


def test_analytic_jacobian_matches_finite_differences():
    log_params = np.log([ALPHA, BETA])
    lt, jac = _laplace_and_jac_log(U_GRID, log_params)
    eps = 1e-6
    for j in range(2):
        step = np.zeros(2)
        step[j] = eps
        fd = (gamma_laplace(U_GRID, *np.exp(log_params + step))
              - gamma_laplace(U_GRID, *np.exp(log_params - step))) / (2 * eps)
        np.testing.assert_allclose(jac[:, j], fd, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(lt, gamma_laplace(U_GRID, ALPHA, BETA), rtol=1e-14)


def test_fit_is_robust_to_starting_values_and_respects_bounds():
    rng = np.random.default_rng(0)
    lam = gamma_laplace(U_GRID, ALPHA, BETA) + rng.normal(0.0, 0.004, size=U_GRID.size)
    fit_default = fit_gamma_laplace(U_GRID, lam)
    fit_warm = fit_gamma_laplace(U_GRID, lam, initial=(1.0, 0.5), n_starts=1)
    assert fit_warm.alpha == pytest.approx(fit_default.alpha, rel=1e-6)
    assert fit_warm.beta == pytest.approx(fit_default.beta, rel=1e-6)
    assert fit_default.sse <= fit_warm.sse + 1e-12

    # Extreme values are contained by the positive log-space bounds.
    wild = np.array([0.999, 0.2, 0.05, 0.001])
    fit_wild = fit_gamma_laplace(
        U_GRID, wild, alpha_bounds=(0.05, 50.0), beta_bounds=(0.5, 500.0)
    )
    assert 0.05 <= fit_wild.alpha <= 50.0
    assert 0.5 <= fit_wild.beta <= 500.0
    assert fit_wild.success

    with pytest.raises(ValueError):
        fit_gamma_laplace(U_GRID, lam, alpha_bounds=(0.0, 10.0))
    with pytest.raises(ValueError):
        fit_gamma_laplace(U_GRID, lam, initial=(-1.0, 2.0))


def test_fit_input_validation():
    lam = gamma_laplace(U_GRID, ALPHA, BETA)
    with pytest.raises(ValueError):
        fit_gamma_laplace([0.5], [0.8])
    with pytest.raises(ValueError):
        fit_gamma_laplace([0.5, 2.0], [0.8])
    with pytest.raises(ValueError):
        fit_gamma_laplace([0.0, 1.0], [1.0, 0.5])
    with pytest.raises(ValueError):
        fit_gamma_laplace([0.5, 0.5], [0.8, 0.7])
    with pytest.raises(ValueError):
        fit_gamma_laplace(U_GRID, [0.8, np.nan, 0.3, 0.2])


def test_newey_west_long_run_covariance_properties():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 2.0, size=(2000, 3))
    omega0 = newey_west_long_run_covariance(x, max_lag=0)
    np.testing.assert_allclose(omega0, np.cov(x, rowvar=False, bias=True), rtol=1e-12)
    omega = newey_west_long_run_covariance(x, max_lag=20)
    np.testing.assert_allclose(omega, omega.T, rtol=1e-12)
    eig = np.linalg.eigvalsh(omega)
    assert np.all(eig > -1e-12)

    # AR(1): long-run variance is sigma^2 / (1 - phi)^2.
    n = 20000
    phi, sigma = 0.6, 1.0
    eps = rng.normal(0.0, sigma, size=n)
    series = np.empty(n)
    series[0] = eps[0] / np.sqrt(1 - phi**2)
    for t in range(1, n):
        series[t] = phi * series[t - 1] + eps[t]
    # The Bartlett kernel is downward biased at finite lag; use a long lag
    # and a wide relative tolerance for the sampling error of one AR path.
    omega_ar = newey_west_long_run_covariance(series, max_lag=80)[0, 0]
    assert omega_ar == pytest.approx(sigma**2 / (1 - phi) ** 2, rel=0.12)

    with pytest.raises(ValueError):
        newey_west_long_run_covariance(x, max_lag=-1)
    with pytest.raises(ValueError):
        newey_west_long_run_covariance(x, max_lag=5, kernel="parzen")
    with pytest.raises(ValueError):
        newey_west_long_run_covariance(np.ones((1, 2)), max_lag=1)


def _synthetic_daily(mean_shift, n_days=1200, sigma=0.02, seed=3):
    """Daily moments around true L(u) with mean shift and ar(1) noise."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_days, U_GRID.size))
    innov = rng.normal(0.0, sigma, size=(n_days, U_GRID.size))
    for t in range(1, n_days):
        x[t] = 0.5 * x[t - 1] + innov[t]
    x += mean_shift
    return gamma_laplace(U_GRID, ALPHA, BETA)[None, :] + x


def test_hac_inference_and_overidentification():
    rng = np.random.default_rng(4)
    n_days = 1200
    daily = _synthetic_daily(np.zeros(U_GRID.size), n_days=n_days, sigma=0.02, seed=4)
    lam_hat = daily.mean(axis=0)
    fit = fit_gamma_laplace(U_GRID, lam_hat)
    inf = hac_inference(fit, daily, max_lag=40)
    for name in ("alpha", "beta", "theta", "xi2_over_kappa", "stationary_variance"):
        assert np.isfinite(inf[f"se_{name}"])

    assert np.isfinite(inf["j_stat"]) and inf["j_stat"] >= 0.0
    assert inf["j_df"] == 2
    assert 0.0 <= inf["j_pvalue"] <= 1.0
    assert inf["ci_alpha"][0] < fit.alpha < inf["ci_alpha"][1]
    assert inf["ci_beta"][0] < fit.beta < inf["ci_beta"][1]
    assert inf["ci_theta"][0] < fit.theta < inf["ci_theta"][1]
    assert inf["ci_xi2_over_kappa"][0] < fit.xi2_over_kappa < inf["ci_xi2_over_kappa"][1]
    assert inf["ci_theta"][0] < 0.5 < inf["ci_theta"][1]

    # Well-specified data: the over-identification test should not reject.
    over = overidentification_test(daily, fit, max_lag=40)
    assert over["j_df"] == 2
    assert over["j_pvalue"] > 0.01

    # K = 2 has no over-identifying restrictions.
    fit2 = fit_gamma_laplace(U_GRID[:2], lam_hat[:2])
    over2 = overidentification_test(daily[:, :2], fit2, max_lag=40)
    assert over2 == {"j_stat": 0.0, "j_df": 0, "j_pvalue": 1.0}

    with pytest.raises(ValueError):
        overidentification_test(daily[:, :3], fit, max_lag=40)
    with pytest.raises(ValueError):
        hac_inference(fit, daily[:1], max_lag=40)


def test_orthogonal_misspecification_is_detected_by_j_test():
    # A deviation orthogonal to the Gamma Laplace-transform tangent space
    # cannot be absorbed by re-estimating (alpha, beta), so J must reject.
    from scipy.linalg import null_space
    from rlt_sim.calibration import _laplace_jac_natural

    jac = _laplace_jac_natural(U_GRID, ALPHA, BETA)
    basis = null_space(jac.T)  # (4, 2)
    shift = 1.5 * (basis @ np.array([0.8, 0.6]))
    daily = _synthetic_daily(shift, n_days=2000, sigma=0.015, seed=5)
    fit = fit_gamma_laplace(U_GRID, daily.mean(axis=0))
    over = overidentification_test(daily, fit, max_lag=40)
    assert over["j_stat"] > 20.0
    assert over["j_pvalue"] < 1e-4
    # The Gamma model has to absorb the misspecification in residuals.
    assert fit.rmse > 0.005

    # In contrast, a pure shift along the Gamma manifold is re-absorbed by
    # (alpha, beta) and produces no over-identifying residual.
    along = 0.5 * jac @ np.array([1.0, -0.5])
    daily_along = _synthetic_daily(along, n_days=2000, sigma=0.015, seed=5)
    fit_along = fit_gamma_laplace(U_GRID, daily_along.mean(axis=0))
    over_along = overidentification_test(daily_along, fit_along, max_lag=40)
    assert over_along["j_pvalue"] > 0.01


def test_circular_block_indices_bounds_and_coverage():
    rng = np.random.default_rng(11)
    idx = circular_block_indices(12, 4, 5, rng)
    assert idx.shape == (5, 12)
    assert idx.min() >= 0 and idx.max() < 12
    # Reshaping into blocks gives consecutive runs (mod n) of length block_len.
    blocks = idx.reshape(5, 3, 4)
    assert np.all(np.diff(blocks, axis=2) % 12 == 1)
    # When n is not a multiple of block_len the final block is truncated.
    wrapped = circular_block_indices(7, 3, 4, rng)
    assert wrapped.shape == (4, 7)
    assert np.all(wrapped < 7)
    blocks_w = wrapped[:, :6].reshape(4, 2, 3)
    assert np.all(np.diff(blocks_w, axis=2) % 7 == 1)

    with pytest.raises(ValueError):
        circular_block_indices(0, 4, 5, rng)
    with pytest.raises(ValueError):
        circular_block_indices(10, 0, 5, rng)
    with pytest.raises(ValueError):
        circular_block_indices(10, 4, 0, rng)


def test_block_bootstrap_calibration_well_specified_and_misspecified():
    daily = _synthetic_daily(np.zeros(U_GRID.size), n_days=800, sigma=0.02, seed=6)
    lam_hat = daily.mean(axis=0)
    fit = fit_gamma_laplace(U_GRID, lam_hat)
    boot = block_bootstrap_calibration(
        U_GRID, daily, fit, n_boot=60, block_len=20, max_lag=20, seed=9
    )
    assert boot["n_boot"] == 60 and boot["block_len"] == 20
    for name in ("alpha", "beta", "theta", "xi2_over_kappa"):
        assert np.isfinite(boot[f"boot_se_{name}"])
        lo, hi = boot[f"boot_ci_{name}"]
        assert lo < hi
    # Bootstrap standard error of theta should be in the right ballpark.
    hac = hac_inference(fit, daily, max_lag=20)
    assert 0.3 * hac["se_theta"] < boot["boot_se_theta"] < 3.0 * hac["se_theta"]
    assert 0.0 < boot["j_pvalue_boot"] <= 1.0
    assert boot["j_df"] == 2

    # A large orthogonal misspecification gets a small bootstrap p-value.
    from scipy.linalg import null_space
    from rlt_sim.calibration import _laplace_jac_natural

    basis = null_space(_laplace_jac_natural(U_GRID, ALPHA, BETA).T)
    shift = 6.0 * basis[:, 0]
    daily_bad = _synthetic_daily(shift, n_days=800, sigma=0.015, seed=7)
    fit_bad = fit_gamma_laplace(U_GRID, daily_bad.mean(axis=0))
    boot_bad = block_bootstrap_calibration(
        U_GRID, daily_bad, fit_bad, n_boot=40, block_len=20, max_lag=20, seed=10
    )
    assert boot_bad["j_pvalue_boot"] < 0.05
    assert boot_bad["j_stat"] > boot_bad["j_boot_95pct"]

    with pytest.raises(ValueError):
        block_bootstrap_calibration(U_GRID[:3], daily[:, :3], fit_bad, n_boot=10, seed=1)
    with pytest.raises(ValueError):
        block_bootstrap_calibration(U_GRID, daily, fit_bad, n_boot=10, seed=1, rng=np.random.default_rng(1))
