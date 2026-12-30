"""Tests for RLT estimators, Gamma Laplace transform and kernels."""

import numpy as np
import pytest

from rlt_sim.rlt import (
    bipower_variation,
    bipower_variation_daily,
    bipower_variation_rate,
    conditional_gaussian_covariance,
    gamma_laplace,
    gamma_mixture_laplace,
    intraday_noise_variance,
    lognormal_laplace,
    realized_variance,
    realized_variance_daily,
    realized_variance_rate,
    rlt_cosines,
    rlt_covariance_kernel,
    rlt_daily_moments,
    rlt_kernel_estimate,
    rlt_lambda,
    rlt_vt,
)


U = np.array([0.5, 1.25, 2.5, 3.75])
ALPHA = 2 * 0.02 * 0.5 / 0.07**2
BETA = 2 * 0.02 / 0.07**2


def test_gamma_laplace_values_and_guards():
    values = gamma_laplace(U, ALPHA, BETA)
    expected = (1.0 + U / BETA) ** (-ALPHA)
    np.testing.assert_allclose(values, expected, rtol=1e-14)
    assert gamma_laplace(0.0, ALPHA, BETA) == 1.0
    assert np.all(np.diff(gamma_laplace(U, ALPHA, BETA)) < 0.0)
    # Exact scalar target values from the paper calibration.
    np.testing.assert_allclose(values, [0.78455179, 0.55904056, 0.33606497, 0.21376225], rtol=1e-6)
    # Mixture derivatives: -L'(0) = alpha / beta = theta.
    eps = 1e-6
    slope = (gamma_laplace(0.0, ALPHA, BETA) - gamma_laplace(eps, ALPHA, BETA)) / eps
    assert slope == pytest.approx(ALPHA / BETA, rel=1e-5)

    with pytest.raises(ValueError):
        gamma_laplace(U, 0.0, BETA)
    with pytest.raises(ValueError):
        gamma_laplace(U, ALPHA, -1.0)
    with pytest.raises(ValueError):
        gamma_laplace(-0.1, ALPHA, BETA)
    with pytest.raises(ValueError):
        gamma_laplace(np.array([0.1, np.nan]), ALPHA, BETA)


def test_gamma_mixture_laplace_weights_and_guards():
    # Uniform default equals the equal-weight average of Gamma LTs.
    comps = [(1.5, 3.0), (4.0, 8.0)]
    mix = gamma_mixture_laplace(U, comps)
    avg = 0.5 * (gamma_laplace(U, 1.5, 3.0) + gamma_laplace(U, 4.0, 8.0))
    np.testing.assert_allclose(mix, avg, rtol=1e-14)
    # Explicit (unnormalised) weights are normalised before use.
    weighted = gamma_mixture_laplace(U, comps, weights=[2.0, 2.0])
    np.testing.assert_allclose(weighted, avg, rtol=1e-14)
    # Degenerate weight puts all mass on one component; L(0) = 1.
    only_second = gamma_mixture_laplace(U, comps, weights=[0.0, 1.0])
    np.testing.assert_allclose(only_second, gamma_laplace(U, 4.0, 8.0), rtol=1e-14)
    assert gamma_mixture_laplace(0.0, comps, weights=[0.3, 0.7]) == pytest.approx(1.0)
    assert np.all(np.diff(mix) < 0.0)

    with pytest.raises(ValueError):
        gamma_mixture_laplace(U, [])
    with pytest.raises(ValueError):
        gamma_mixture_laplace(U, comps, weights=[1.0])
    with pytest.raises(ValueError):
        gamma_mixture_laplace(U, comps, weights=[-1.0, 2.0])
    with pytest.raises(ValueError):
        gamma_mixture_laplace(U, comps, weights=[np.nan, 1.0])
    with pytest.raises(ValueError):
        gamma_mixture_laplace(U, comps, weights=[0.0, 0.0])
    with pytest.raises(ValueError):
        gamma_mixture_laplace(U, [(0.0, 3.0)])
    with pytest.raises(ValueError):
        gamma_mixture_laplace(-0.5, comps)


def test_lognormal_laplace_properties():
    assert lognormal_laplace(0.0, -1.0, 0.8) == pytest.approx(1.0)
    vals = lognormal_laplace(U, -1.0, 0.8)
    assert np.all(np.diff(vals) < 0.0)
    assert np.all((vals > 0.0) & (vals < 1.0))
    # Zero log-sd: deterministic V = exp(log_mean).
    v0 = 0.4
    np.testing.assert_allclose(lognormal_laplace(U, np.log(v0), 0.0), np.exp(-U * v0), rtol=1e-12)
    # Small-u slope equals -E[V] = -exp(mu + sigma^2 / 2).
    mu, sd = -1.0, 0.8
    eps = 1e-5
    slope = (lognormal_laplace(0.0, mu, sd) - lognormal_laplace(eps, mu, sd)) / eps
    assert slope == pytest.approx(np.exp(mu + 0.5 * sd**2), rel=1e-4)
    with pytest.raises(ValueError):
        lognormal_laplace(U, -1.0, -0.1)
    with pytest.raises(ValueError):
        lognormal_laplace(-1.0, -1.0, 0.5)


def test_rlt_cosines_shapes_values_and_guards():
    r = np.array([[0.1, -0.2], [0.05, 0.15]])
    delta = 0.5
    u = np.array([0.5, 2.0])
    cos = rlt_cosines(r, delta, u)
    assert cos.shape == (2, 2, 2)
    scale = np.sqrt(2 * u / delta)
    np.testing.assert_allclose(cos[1, 0, 1], np.cos(scale[1] * r[0, 1]), rtol=1e-14)
    lam = rlt_lambda(r, delta, u)
    np.testing.assert_allclose(lam, cos.mean(axis=(1, 2)), rtol=1e-14)
    vt = rlt_vt(r, delta, u)
    np.testing.assert_allclose(vt, delta * cos.sum(axis=(1, 2)), rtol=1e-14)
    # V_T / T = Lambda_hat with T = n * delta.
    np.testing.assert_allclose(vt / (r.size * delta), lam, rtol=1e-13)
    # Scalar u returns a length-1 array.
    assert rlt_lambda(r, delta, 1.0).shape == (1,)

    for bad_delta in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            rlt_cosines(r, bad_delta, u)
    for bad_u in ([-0.5], [np.nan], []):
        with pytest.raises(ValueError):
            rlt_cosines(r, delta, bad_u)
    with pytest.raises(ValueError):
        rlt_cosines([], delta, u)
    with pytest.raises(ValueError):
        rlt_cosines([0.1, np.nan], delta, u)


def test_rlt_daily_moments_shape_and_aggregation():
    rng = np.random.default_rng(0)
    r = rng.standard_normal((10, 40))
    delta = 1.0 / 40.0
    daily = rlt_daily_moments(r, delta, U)
    assert daily.shape == (10, U.size)
    np.testing.assert_allclose(daily.mean(axis=0), rlt_lambda(r, delta, U), rtol=1e-13)
    np.testing.assert_allclose(daily[3], rlt_cosines(r[3], delta, U).mean(axis=-1), rtol=1e-13)
    with pytest.raises(ValueError):
        rlt_daily_moments(r.ravel(), delta, U)


def test_conditional_gaussian_identity_by_monte_carlo():
    # sqrt(V delta) * Z with Z ~ N(0,1): E[cos(sqrt(2u/delta) sqrt(V delta) Z)] = L(u)
    # exactly because the cosine is evaluated at sqrt(2u V) Z.
    rng = np.random.default_rng(123)
    n = 300_000
    v = 0.5
    z = rng.standard_normal(n)
    delta = 0.25
    r = np.sqrt(v * delta) * z
    emp = rlt_lambda(r, delta, U)
    th = np.exp(-v * U)  # deterministic V = v: E[exp(-u V)]
    assert np.max(np.abs(emp - th)) < 0.003

    # Kernel check with V drawn from Gamma(alpha, beta).
    v_draws = rng.gamma(ALPHA, 1.0 / BETA, size=n)
    r = np.sqrt(v_draws * delta) * rng.standard_normal(n)
    u_pairs = U
    v_pairs = U[::-1]
    emp_f = rlt_kernel_estimate(r, delta, u_pairs, v_pairs)
    th_f = rlt_covariance_kernel(u_pairs, v_pairs, ALPHA, BETA)
    assert np.max(np.abs(emp_f - th_f)) < 0.004


def test_kernel_and_intraday_noise_variance_identities():
    # rlt_covariance_kernel broadcasts elementwise; build the grid matrix
    # explicitly with u[:, None] and v[None, :].
    diag = np.diag(rlt_covariance_kernel(U[:, None], U[None, :], ALPHA, BETA))
    np.testing.assert_allclose(diag, 0.5 * (1.0 + gamma_laplace(4.0 * U, ALPHA, BETA)), rtol=1e-13)
    off = rlt_covariance_kernel(U[0], U[1], ALPHA, BETA)
    off_theory = 0.5 * (float(gamma_laplace((np.sqrt(U[0]) - np.sqrt(U[1])) ** 2, ALPHA, BETA))
                        + float(gamma_laplace((np.sqrt(U[0]) + np.sqrt(U[1])) ** 2, ALPHA, BETA)))
    assert off == pytest.approx(off_theory, rel=1e-13)
    intra = intraday_noise_variance(U, ALPHA, BETA)
    np.testing.assert_allclose(intra, diag - gamma_laplace(2.0 * U, ALPHA, BETA), rtol=1e-13)
    assert np.all(intra >= 0.0)

    # Kernel is symmetric and equals E[cos(x sqrt(V)Z) cos(y sqrt(V)Z)].
    x = np.array([0.4, 1.1, 1.9])
    y = np.array([0.7, 1.4])
    k1 = conditional_gaussian_covariance(x[:, None], y[None, :], ALPHA, BETA)
    k2 = rlt_covariance_kernel(x[:, None] ** 2 / 2.0, y[None, :] ** 2 / 2.0, ALPHA, BETA)
    np.testing.assert_allclose(k1, k2, rtol=1e-13)
    k3 = conditional_gaussian_covariance(y[:, None], x[None, :], ALPHA, BETA)
    np.testing.assert_allclose(k1, k3.T, rtol=1e-13)

    # Mixed moment expansion: F(x, y) ~ 1 - (x^2+y^2) theta/2 + ...
    small = 1e-3
    approx = 1.0 - 0.5 * (small**2 + (2 * small) ** 2) * (ALPHA / BETA)
    assert conditional_gaussian_covariance(small, 2 * small, ALPHA, BETA) == pytest.approx(approx, rel=1e-4)
    with pytest.raises(ValueError):
        rlt_covariance_kernel(-1.0, 1.0, ALPHA, BETA)
    with pytest.raises(ValueError):
        conditional_gaussian_covariance(1.0, 1.0, 0.0, BETA)


def test_realized_variance_and_bipower_variation_definitions():
    r = np.array([0.1, -0.2, 0.3, 0.05])
    np.testing.assert_allclose(realized_variance(r), 0.01 + 0.04 + 0.09 + 0.0025, rtol=1e-14)
    expected_bv = 0.5 * np.pi * (0.1 * 0.2 + 0.2 * 0.3 + 0.3 * 0.05)
    np.testing.assert_allclose(bipower_variation(r), expected_bv, rtol=1e-14)
    delta = 0.25
    np.testing.assert_allclose(realized_variance_rate(r, delta), realized_variance(r) / (4 * delta), rtol=1e-14)
    np.testing.assert_allclose(bipower_variation_rate(r, delta), expected_bv / (4 * delta), rtol=1e-14)
    assert bipower_variation(np.array([0.2])) == 0.0

    r2 = np.arange(1, 13, dtype=float).reshape(3, 4) / 10.0
    rv_d = realized_variance_daily(r2)
    bv_d = bipower_variation_daily(r2)
    assert rv_d.shape == (3,) and bv_d.shape == (3,)
    np.testing.assert_allclose(rv_d.sum(), realized_variance(r2), rtol=1e-14)
    # Daily BV excludes the cross-day product between the last increment of
    # one day and the first increment of the next.
    within = 0.5 * np.pi * np.sum(np.abs(r2[:, 1:] * r2[:, :-1]), axis=1)
    np.testing.assert_allclose(bv_d, within, rtol=1e-14)
    cross = 0.5 * np.pi * np.sum(np.abs(r2[1:, 0] * r2[:-1, -1]))
    np.testing.assert_allclose(bv_d.sum() + cross, bipower_variation(r2.ravel()), rtol=1e-14)
    with pytest.raises(ValueError):
        realized_variance_daily(r2.ravel())


def test_rv_and_bv_converge_to_integrated_variance_and_jump_robustness():
    rng = np.random.default_rng(7)
    v = 0.3
    n_days, steps = 300, 200
    delta = 1.0 / steps
    r = np.sqrt(v * delta) * rng.standard_normal((n_days, steps))
    rv = realized_variance_rate(r, delta)
    bv = bipower_variation_rate(r, delta)
    assert rv == pytest.approx(v, rel=0.05)
    assert bv == pytest.approx(v, rel=0.08)
    # One large jump per day on average inflates RV strongly; BV is much less
    # affected because the jump is isolated in a single increment.
    rj = r.copy()
    jump_days = rng.integers(0, n_days, size=n_days)
    jump_idx = rng.integers(1, steps - 1, size=n_days)
    jump_sizes = rng.normal(0.0, 0.5, size=n_days)
    rj[jump_days, jump_idx] += jump_sizes
    rv_j = realized_variance_rate(rj, delta)
    bv_j = bipower_variation_rate(rj, delta)
    assert rv_j > rv + 0.3 * np.mean(jump_sizes**2) * 0.5
    assert abs(bv_j - bv) < 0.25 * abs(rv_j - rv) + 0.02
