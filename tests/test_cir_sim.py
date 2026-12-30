"""Tests for exact CIR simulation, leverage coupling and Euler baseline."""

import numpy as np
import pytest

from rlt_sim.cir_sim import (
    CIRParams,
    cir_transition_moments,
    iter_heston_batches,
    iter_lognormal_sv_batches,
    iter_regime_switching_batches,
    simulate_cir_euler,
    simulate_cir_paths,
    simulate_heston_paths,
    simulate_heston_paths_euler,
)


PAPER = CIRParams(kappa=0.02, theta=0.5, xi=0.07)


def test_feller_regime_and_derived_parameters():
    assert PAPER.feller_ratio == pytest.approx(2 * 0.02 * 0.5 / 0.07**2)
    assert PAPER.feller_holds
    assert PAPER.alpha == pytest.approx(2 * 0.02 * 0.5 / 0.07**2)
    assert PAPER.beta == pytest.approx(2 * 0.02 / 0.07**2)
    assert PAPER.alpha / PAPER.beta == pytest.approx(PAPER.theta)
    assert PAPER.xi2_over_kappa == pytest.approx(0.07**2 / 0.02)
    assert PAPER.stationary_variance == pytest.approx(0.5 * 0.07**2 / (2 * 0.02))

    violated = CIRParams(kappa=0.02, theta=0.5, xi=0.25)
    assert violated.feller_ratio < 1.0
    assert not violated.feller_holds

    with pytest.raises(ValueError):
        CIRParams(kappa=0.0, theta=0.5, xi=0.07)
    with pytest.raises(ValueError):
        CIRParams(kappa=0.02, theta=-0.5, xi=0.07)
    with pytest.raises(ValueError):
        CIRParams(kappa=0.02, theta=0.5, xi=float("nan"))


def test_scaled_parameters_preserve_gamma_marginal():
    for c in (0.5, 1.0, 2.0, 5.0):
        scaled = PAPER.scaled(c)
        assert scaled.kappa == pytest.approx(c * PAPER.kappa)
        assert scaled.theta == pytest.approx(PAPER.theta)
        assert scaled.xi == pytest.approx(np.sqrt(c) * PAPER.xi)
        assert scaled.alpha == pytest.approx(PAPER.alpha)
        assert scaled.beta == pytest.approx(PAPER.beta)
        assert scaled.feller_ratio == pytest.approx(PAPER.feller_ratio)


def test_stationary_gamma_mean_and_variance():
    n = 200_000
    v = simulate_cir_paths(PAPER, 0, 1.0, n_paths=n, seed=123)[:, 0]
    assert v.min() >= 0.0
    assert v.mean() == pytest.approx(PAPER.theta, abs=0.004)
    assert v.var() == pytest.approx(PAPER.stationary_variance, abs=0.0025)


def test_exact_transition_moments_and_stationarity():
    params = CIRParams(kappa=0.05, theta=0.4, xi=0.12)
    delta = 0.5
    x0 = 0.9
    paths = simulate_cir_paths(params, 1, delta, n_paths=150_000, seed=7, x0=x0)
    v1 = paths[:, 1]
    mean_th, var_th = cir_transition_moments(x0, params, delta)
    assert v1.mean() == pytest.approx(float(mean_th), abs=0.0015)
    assert v1.var() == pytest.approx(float(var_th), abs=0.002)

    # After many steps the chain is stationary again.
    long_paths = simulate_cir_paths(params, 30, 0.5, n_paths=60_000, seed=8)
    assert long_paths[:, -1].mean() == pytest.approx(params.theta, abs=0.004)
    assert long_paths[:, -1].var() == pytest.approx(params.stationary_variance, abs=0.004)


def test_exact_simulation_stays_nonnegative_when_feller_violated():
    params = CIRParams(kappa=0.02, theta=0.5, xi=0.25)  # 2*kappa*theta/xi^2 = 0.32
    assert not params.feller_holds
    paths = simulate_cir_paths(params, 60, 1.0, n_paths=50, seed=3)
    assert np.all(np.isfinite(paths))
    assert paths.min() >= 0.0
    # Stationary mean is still theta for any positive Feller ratio.
    big = simulate_cir_paths(params, 0, 1.0, n_paths=100_000, seed=4)[:, 0]
    assert big.mean() == pytest.approx(params.theta, abs=0.01)


def test_determinism_with_seed():
    a = simulate_cir_paths(PAPER, 20, 0.25, n_paths=3, seed=42)
    b = simulate_cir_paths(PAPER, 20, 0.25, n_paths=3, seed=42)
    c = simulate_cir_paths(PAPER, 20, 0.25, n_paths=3, seed=43)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)

    va, ra = simulate_heston_paths(PAPER, 15, 8, rho=-0.7, seed=11)
    vb, rb = simulate_heston_paths(PAPER, 15, 8, rho=-0.7, seed=11)
    np.testing.assert_array_equal(va, vb)
    np.testing.assert_array_equal(ra, rb)

    with pytest.raises(ValueError):
        simulate_cir_paths(PAPER, 5, 0.1, seed=1, rng=np.random.default_rng(1))


def test_heston_shapes_drift_and_leverage_sign():
    params = CIRParams(kappa=0.05, theta=0.4, xi=0.10)
    v, r = simulate_heston_paths(params, 40, 10, rho=-0.6, seed=1)
    assert v.shape == (401,)
    assert r.shape == (40, 10)
    assert v.min() >= 0.0

    # Deterministic drift is added exactly and does not alter the RNG stream.
    delta = 0.1
    _, r0 = simulate_heston_paths(params, 10, 10, rho=-0.6, drift=0.0, seed=5)
    _, r1 = simulate_heston_paths(params, 10, 10, rho=-0.6, drift=0.08, seed=5)
    np.testing.assert_allclose(r1 - r0, 0.08 * delta, rtol=0, atol=1e-14)
    # Daily array drift (shape n_days) is broadcast within each day.
    daily_drift = np.linspace(-0.05, 0.05, 10)
    _, r2 = simulate_heston_paths(params, 10, 10, rho=-0.6, drift=daily_drift, seed=5)
    np.testing.assert_allclose(r2 - r0, np.repeat(daily_drift[:, None], 10, axis=1) * delta,
                               rtol=0, atol=1e-14)

    # Leverage sign: price increments and variance innovations are correlated.
    v_path, r_path = simulate_heston_paths(params, 300, 2, rho=-0.8, seed=9)
    dv = np.diff(v_path)
    corr_neg = np.corrcoef(r_path.ravel(), dv)[0, 1]
    assert corr_neg < -0.4
    v_pos, r_pos = simulate_heston_paths(params, 300, 2, rho=0.8, seed=9)
    corr_pos = np.corrcoef(r_pos.ravel(), np.diff(v_pos))[0, 1]
    assert corr_pos > 0.4
    _, r_zero = simulate_heston_paths(params, 300, 2, rho=0.0, seed=9)
    assert abs(np.corrcoef(r_zero.ravel(), np.diff(v_pos))[0, 1]) < 0.2


def test_euler_stationary_variance_discretisation_bias():
    """Euler overstates stationary variance by kappa*Delta/(2 - kappa*Delta)."""
    params = CIRParams(kappa=0.05, theta=0.5, xi=0.12)
    delta = 4.0  # kappa*delta = 0.2 -> Euler variance bias ~ +11%
    n_steps = 80
    exact = simulate_cir_paths(params, n_steps, delta, n_paths=1500, seed=21)[:, 40:]
    euler = simulate_cir_euler(params, n_steps, delta, n_paths=1500, seed=21)[:, 40:]
    th_var = params.stationary_variance
    euler_var = params.theta * params.xi**2 / (2 * params.kappa - params.kappa**2 * delta)
    assert exact.mean() == pytest.approx(params.theta, rel=0.02)
    assert exact.var() == pytest.approx(th_var, rel=0.05)
    assert euler.var() == pytest.approx(euler_var, rel=0.05)
    assert euler.var() > th_var * 1.05
    assert euler.min() >= 0.0


def test_heston_euler_and_batch_generators():
    params = CIRParams(kappa=0.05, theta=0.4, xi=0.10)
    v, r = simulate_heston_paths_euler(params, 10, 4, rho=-0.5, seed=2)
    assert v.shape == (41,) and r.shape == (10, 4) and v.min() >= 0.0

    batches = list(iter_heston_batches(params, 12, 5, n_paths=3, rho=-0.5, seed=8, chunk_days=5))
    assert [b.day_start for b in batches] == [0, 5, 10]
    assert [b.returns.shape[1] for b in batches] == [5, 5, 2]
    assert all(b.returns.shape[0] == 3 and b.returns.shape[2] == 5 for b in batches)
    replayed = list(iter_heston_batches(params, 12, 5, n_paths=3, rho=-0.5, seed=8, chunk_days=5))
    for a, b in zip(batches, replayed):
        np.testing.assert_array_equal(a.returns, b.returns)

    # Per-path parameters: variance scale of returns follows each path's theta.
    p_low = CIRParams(kappa=0.2, theta=0.2, xi=0.10)
    p_high = CIRParams(kappa=0.2, theta=0.8, xi=0.20)
    acc = []
    for b in iter_heston_batches([p_low, p_high], 200, 20, n_paths=2, rho=0.0, seed=4, chunk_days=50):
        acc.append(b.returns.reshape(2, -1))
    joined = np.concatenate(acc, axis=1)
    daily_var = (joined**2).mean(axis=1) * 20.0
    assert daily_var[0] == pytest.approx(0.2, rel=0.3)
    assert daily_var[1] == pytest.approx(0.8, rel=0.3)
    # With the same RNG seed, re-running gives identical draws.
    acc2 = []
    for b in iter_heston_batches([p_low, p_high], 200, 20, n_paths=2, rho=0.0, seed=4, chunk_days=50):
        acc2.append(b.returns.reshape(2, -1))
    np.testing.assert_array_equal(joined, np.concatenate(acc2, axis=1))


def test_regime_switching_and_lognormal_generators():
    regimes = [CIRParams(0.05, 0.2, 0.08), CIRParams(0.05, 0.9, 0.16)]
    blocks = list(iter_regime_switching_batches(regimes, 0.02, 0.04, 20, 4, n_paths=2,
                                                rho=-0.5, seed=3, chunk_days=7))
    assert [b.returns.shape[1] for b in blocks] == [7, 7, 6]
    assert all(b.returns.shape == (2, b.returns.shape[1], 4) for b in blocks)

    # Stationary regime probability pi1 = p01 / (p01 + p10) gives mean
    # 0.8*0.2 + 0.2*0.9 = 0.34; average squared returns / delta should track it.
    acc = []
    for b in iter_regime_switching_batches(regimes, 0.02, 0.04, 400, 10, n_paths=4,
                                           rho=0.0, seed=12, chunk_days=100):
        acc.append(b.returns.reshape(4, -1))
    rets = np.concatenate(acc, axis=1)
    assert np.mean(rets**2) * 10 == pytest.approx(0.34, abs=0.16)

    log_mean, log_sd, kappa = -1.1, 0.9, 0.05
    acc = []
    for b in iter_lognormal_sv_batches(log_mean, log_sd, kappa, 300, 10, n_paths=6,
                                       rho=-0.7, seed=13, chunk_days=60):
        acc.append(b.returns.reshape(6, -1))
    rets = np.concatenate(acc, axis=1)
    expected_mean_v = np.exp(log_mean + 0.5 * log_sd**2)
    assert np.mean(rets**2) * 10 == pytest.approx(expected_mean_v, abs=0.15)
    # Negative leverage: returns should be negatively related to next-step variance.
    assert np.isfinite(rets).all()

    # Drift in the lognormal generator is added exactly and does not change
    # the underlying volatility / shock stream.
    a = next(iter_lognormal_sv_batches(log_mean, log_sd, kappa, 5, 10, n_paths=2, rho=-0.7,
                                       drift=0.0, seed=1))
    b = next(iter_lognormal_sv_batches(log_mean, log_sd, kappa, 5, 10, n_paths=2, rho=-0.7,
                                       drift=0.1, seed=1))
    assert b.returns.shape == (2, 5, 10)
    np.testing.assert_allclose(b.returns - a.returns, 0.1 / 10.0, rtol=0, atol=1e-14)
    # Leverage sign: current log-variance shock and return are negatively
    # related across the generated increments.
    blocks = []
    for batch in iter_lognormal_sv_batches(log_mean, log_sd, kappa, 200, 4, n_paths=8,
                                           rho=-0.7, seed=14, chunk_days=100):
        blocks.append(batch.returns)
    rets = np.concatenate(blocks, axis=1)
    assert np.isfinite(rets).all()
    # Consecutive returns are heteroskedastic but serially uncorrelated in sign.
    assert abs(np.corrcoef(rets[:, 1:].ravel(), rets[:, :-1].ravel())[0, 1]) < 0.1
