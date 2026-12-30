"""Monte Carlo experiments for the Realized Laplace Transform project.

Five seeded experiment suites are implemented, each writing tidy CSV/JSON
tables under ``outputs/tables`` and returning the data needed by
:mod:`rlt_sim.plotting`:

1. ``experiment_baseline``       -- baseline CIR/Heston calibration, HAC
                                    inference, over-identification and block
                                    bootstrap for the paper parameters.
2. ``experiment_convergence``    -- paired grid-coarsening convergence of
                                    Lambda_hat, the sqrt(Delta_n) error law and
                                    the conditional Gaussian covariance kernel.
3. ``experiment_invariance``     -- (c*kappa, theta, sqrt(c)*xi) invariance.
4. ``experiment_jumps``          -- finite-activity compound Poisson jumps
                                    (symmetric and asymmetric): RLT vs RV/BV.
5. ``experiment_misspecification`` -- regime-switching and heavy-tailed
                                    lognormal SV with residual-based J tests.
6. ``experiment_euler_discretisation`` -- small exact-vs-Euler CIR variance
                                    discretisation-bias table.

All randomness comes from ``numpy.random.default_rng`` with explicit seeds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import linregress

from .calibration import (
    U_GRID,
    block_bootstrap_calibration,
    fit_gamma_laplace,
    hac_inference,
)
from .cir_sim import (
    CIRParams,
    HestonBatch,
    iter_heston_batches,
    iter_lognormal_sv_batches,
    iter_regime_switching_batches,
    simulate_cir_euler,
    simulate_cir_paths,
)
from .rlt import (
    gamma_laplace,
    gamma_mixture_laplace,
    intraday_noise_variance,
    lognormal_laplace,
)

__all__ = [
    "SEEDS",
    "PAPER_PARAMS",
    "PAPER_RHO",
    "RuntimeLogger",
    "experiment_baseline",
    "experiment_convergence",
    "experiment_invariance",
    "experiment_jumps",
    "experiment_misspecification",
    "experiment_euler_discretisation",
]

PAPER_PARAMS = CIRParams(kappa=0.02, theta=0.5, xi=0.07)
PAPER_RHO = -0.7

SEEDS = {
    "baseline": 20240101,
    "bootstrap": 20240102,
    "convergence": 20240201,
    "invariance": 20240301,
    "jumps": 20240401,
    "jumps_symmetric": 20240402,
    "jumps_asymmetric": 20240403,
    "regime_switching": 20240501,
    "lognormal": 20240502,
    "euler": 20240601,
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
class RuntimeLogger:
    """Collects wall-clock timings per experiment and milestone."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.start = time.perf_counter()

    def record(self, experiment: str, step: str, seconds: float, note: str = "") -> None:
        row = {
            "experiment": experiment,
            "step": step,
            "seconds": float(seconds),
            "note": note,
        }
        self.rows.append(row)
        msg = f"[{experiment}] {step}: {seconds:.2f}s"
        if note:
            msg += f" ({note})"
        print(msg, flush=True)

    def total(self) -> float:
        return time.perf_counter() - self.start

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["experiment", "step", "seconds", "note"])

    def save(self, path: Path) -> None:
        self.table().to_csv(path, index=False)


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def _save_json(path: Path, payload: Mapping) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
        fh.write("\n")


def _truth_map(params: CIRParams) -> dict[str, float]:
    return {
        "alpha_hat": params.alpha,
        "beta_hat": params.beta,
        "theta_hat": params.theta,
        "xi2_over_kappa_hat": params.xi2_over_kappa,
        "stationary_variance_hat": params.stationary_variance,
    }


PARAM_LABELS = {
    "alpha_hat": "alpha",
    "beta_hat": "beta",
    "theta_hat": "theta",
    "xi2_over_kappa_hat": "xi2_over_kappa",
    "stationary_variance_hat": "stationary_variance",
    "rv_rate": "realized_variance_rate",
    "bv_rate": "bipower_variation_rate",
}


def _cos_daily(returns: np.ndarray, delta: float, u_grid: np.ndarray) -> np.ndarray:
    """Per-day intraday cosine averages; returns (n_paths, n_days, K)."""
    n_paths, nd, steps = returns.shape
    out = np.empty((n_paths, nd, u_grid.size), dtype=float)
    for k, uk in enumerate(u_grid):
        scale = np.sqrt(2.0 * uk / delta)
        out[:, :, k] = np.cos(scale * returns).mean(axis=2)
    return out


def _stream_daily_moments(
    batches: Iterable[HestonBatch], n_paths: int, n_days: int, u_grid: np.ndarray
) -> np.ndarray:
    """Collect daily RLT cosine averages from a batch generator."""
    daily = np.empty((n_paths, n_days, u_grid.size), dtype=float)
    for batch in batches:
        ret = np.ascontiguousarray(batch.returns)
        nd = ret.shape[1]
        sl = slice(batch.day_start, batch.day_start + nd)
        daily[:, sl, :] = _cos_daily(ret, batch.delta, u_grid)
    return daily


def _fit_paths(
    daily: np.ndarray, u_grid: np.ndarray, with_hac: bool = False
) -> pd.DataFrame:
    """Fit (alpha, beta) path by path from daily RLT moments."""
    n_paths = daily.shape[0]
    rows: list[dict] = []
    for p in range(n_paths):
        lam = daily[p].mean(axis=0)
        fit = fit_gamma_laplace(u_grid, lam)
        row = {
            "path": p,
            "alpha_hat": fit.alpha,
            "beta_hat": fit.beta,
            "theta_hat": fit.theta,
            "xi2_over_kappa_hat": fit.xi2_over_kappa,
            "stationary_variance_hat": fit.stationary_variance,
            "sse": fit.sse,
            "rmse_fit": fit.rmse,
            "fit_success": bool(fit.success),
        }
        if with_hac:
            inf = hac_inference(fit, daily[p])
            for key in (
                "se_alpha",
                "se_beta",
                "se_theta",
                "se_xi2_over_kappa",
                "se_stationary_variance",
                "j_stat",
                "j_df",
                "j_pvalue",
            ):
                row[key] = inf[key]
            row["ci_theta_low"], row["ci_theta_high"] = inf["ci_theta"]
            row["ci_xi_low"], row["ci_xi_high"] = inf["ci_xi2_over_kappa"]
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_estimates(
    estimates: pd.DataFrame,
    truth: Mapping[str, float],
    label_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    label_map = label_map or PARAM_LABELS
    rows: list[dict] = []
    for col, true_val in truth.items():
        if col not in estimates.columns:
            continue
        vals = estimates[col].to_numpy(dtype=float)
        n = vals.size
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 0 else np.nan
        bias = mean - true_val
        rows.append(
            {
                "parameter": label_map.get(col, col),
                "true": float(true_val),
                "n_paths": int(n),
                "mean_estimate": mean,
                "bias": bias,
                "sd": sd,
                "mc_se_bias": se,
                "t_bias": bias / se if se > 0 else np.nan,
                "rmse": float(np.sqrt(np.mean((vals - true_val) ** 2))),
                "rel_bias_pct": 100.0 * bias / true_val,
            }
        )
    return pd.DataFrame(rows)


def _lambda_stats(
    daily: np.ndarray, u_grid: np.ndarray, true_lambda: np.ndarray
) -> pd.DataFrame:
    """Summary of per-path Lambda_hat(u) across paths."""
    n_paths, n_days, k = daily.shape
    per_path = daily.mean(axis=1)  # (n_paths, K)
    rows: list[dict] = []
    for j, u in enumerate(u_grid):
        vals = per_path[:, j]
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if n_paths > 1 else 0.0
        se = sd / np.sqrt(n_paths)
        rows.append(
            {
                "u": float(u),
                "true_lambda": float(true_lambda[j]),
                "mean_lambda": mean,
                "bias": mean - float(true_lambda[j]),
                "sd": sd,
                "se_mean": se,
                "t_bias": (mean - float(true_lambda[j])) / se if se > 0 else np.nan,
                "rmse": float(np.sqrt(np.mean((vals - true_lambda[j]) ** 2))),
                "ci_low": mean - 1.96 * se,
                "ci_high": mean + 1.96 * se,
            }
        )
    return pd.DataFrame(rows)


def _inference_summary(
    estimates: pd.DataFrame, params: CIRParams, n_days: int
) -> dict:
    out: dict = {
        "n_paths": int(len(estimates)),
        "n_days": int(n_days),
        "hac_max_lag": int(min(100, max(10, n_days // 40))),
    }
    for name in ("alpha", "beta", "theta", "xi2_over_kappa"):
        out[f"mean_se_{name}"] = float(estimates[f"se_{name}"].mean())
    out["coverage_theta_95"] = float(
        ((estimates["ci_theta_low"] <= params.theta) & (params.theta <= estimates["ci_theta_high"])).mean()
    )
    out["coverage_xi2_over_kappa_95"] = float(
        ((estimates["ci_xi_low"] <= params.xi2_over_kappa) & (params.xi2_over_kappa <= estimates["ci_xi_high"])).mean()
    )
    out["j_stat_mean"] = float(estimates["j_stat"].mean())
    out["j_stat_median"] = float(estimates["j_stat"].median())
    out["j_pvalue_mean"] = float(estimates["j_pvalue"].mean())
    out["j_pvalue_median"] = float(estimates["j_pvalue"].median())
    out["j_reject_5pct"] = float((estimates["j_pvalue"] < 0.05).mean())
    out["j_reject_1pct"] = float((estimates["j_pvalue"] < 0.01).mean())
    out["all_fits_success"] = bool(estimates["fit_success"].all())
    return out


def _truth_lambda(params: CIRParams, u_grid: np.ndarray) -> np.ndarray:
    return gamma_laplace(u_grid, params.alpha, params.beta)


# ---------------------------------------------------------------------------
# 1. Baseline calibration
# ---------------------------------------------------------------------------
def experiment_baseline(
    tables_dir: Path,
    logger: RuntimeLogger,
    *,
    params: CIRParams = PAPER_PARAMS,
    rho: float = PAPER_RHO,
    n_days: int = 4000,
    steps_per_day: int = 400,
    n_paths: int = 64,
    seed: int = SEEDS["baseline"],
    bootstrap_seed: int = SEEDS["bootstrap"],
    chunk_days: int = 25,
    n_boot: int = 400,
    u_grid: np.ndarray = U_GRID,
) -> dict:
    """Baseline CIR calibration at the paper parameters (rho=-0.7, T=4000)."""
    exp = "baseline"
    u_grid = np.asarray(u_grid, dtype=float)
    t0 = time.perf_counter()
    batches = iter_heston_batches(
        params, n_days, steps_per_day, n_paths=n_paths, rho=rho,
        seed=seed, chunk_days=chunk_days,
    )
    daily = _stream_daily_moments(batches, n_paths, n_days, u_grid)
    logger.record(
        exp, "simulate + daily RLT",
        time.perf_counter() - t0,
        f"{n_paths} paths x {n_days} days x {steps_per_day} steps, rho={rho}",
    )

    t0 = time.perf_counter()
    estimates = _fit_paths(daily, u_grid, with_hac=True)
    logger.record(exp, "NLS fits + HAC inference", time.perf_counter() - t0,
                  "K=4 grid, Bartlett lag=min(100,max(10,T/40))")

    true_lam = _truth_lambda(params, u_grid)
    lam_stats = _lambda_stats(daily, u_grid, true_lam)
    summary = _summarize_estimates(estimates, _truth_map(params))
    inference = _inference_summary(estimates, params, n_days)

    t0 = time.perf_counter()
    lam0 = daily[0].mean(axis=0)
    fit0 = fit_gamma_laplace(u_grid, lam0)
    boot = block_bootstrap_calibration(
        u_grid, daily[0], fit0, n_boot=n_boot, block_len=100,
        max_lag=100, seed=bootstrap_seed, compute_j=True,
    )
    logger.record(exp, "circular block bootstrap (path 0)", time.perf_counter() - t0,
                  f"n_boot={n_boot}, block_len=100")

    lam_mean = daily.mean(axis=(0, 1))
    fit_mean = fit_gamma_laplace(u_grid, lam_mean)

    estimates.to_csv(tables_dir / "baseline_estimates.csv", index=False)
    summary.to_csv(tables_dir / "baseline_summary.csv", index=False)
    lam_stats.to_csv(tables_dir / "baseline_lambda.csv", index=False)
    _save_json(tables_dir / "baseline_inference_summary.json", inference)
    _save_json(tables_dir / "baseline_bootstrap.json", boot)
    _save_json(
        tables_dir / "baseline_metadata.json",
        {
            "params": {
                "kappa": params.kappa, "theta": params.theta, "xi": params.xi,
                "alpha": params.alpha, "beta": params.beta,
                "xi2_over_kappa": params.xi2_over_kappa,
                "feller_ratio": params.feller_ratio,
                "half_life_days": params.half_life,
            },
            "rho": rho, "n_days": n_days, "steps_per_day": steps_per_day,
            "n_paths": n_paths, "seed": seed, "bootstrap_seed": bootstrap_seed,
            "u_grid": u_grid.tolist(),
            "fit_mean": fit_mean.to_dict(),
            "fit_mean_lambda": lam_mean.tolist(),
            "fit_mean_fitted": fit_mean.fitted.tolist(),
        },
    )
    return {
        "estimates": estimates,
        "summary": summary,
        "lambda_stats": lam_stats,
        "inference": inference,
        "bootstrap": boot,
        "fit_mean": fit_mean,
        "lam_mean": lam_mean,
        "params": params,
        "u_grid": u_grid,
        "daily": daily,
        "n_days": n_days,
        "steps_per_day": steps_per_day,
        "rho": rho,
    }


# ---------------------------------------------------------------------------
# 2. Convergence, sqrt(Delta_n) error law and covariance kernel
# ---------------------------------------------------------------------------
def experiment_convergence(
    tables_dir: Path,
    logger: RuntimeLogger,
    *,
    params: CIRParams = PAPER_PARAMS,
    rho: float = PAPER_RHO,
    n_days: int = 2000,
    steps_per_day: int = 400,
    n_paths: int = 64,
    seed: int = SEEDS["convergence"],
    chunk_days: int = 25,
    u_grid: np.ndarray = U_GRID,
) -> dict:
    """Paired grid-coarsening convergence and empirical kernel check.

    A single fine-grid simulation (n_steps = 400 per day) is aggregated to
    coarser grids n in ``grids`` by summing consecutive fine increments.  For
    each grid the per-path RLT error relative to the fine grid is compared
    with the intraday-noise prediction sqrt(v_intra(u) (Delta_n - Delta_f)/T),
    and the pooled empirical cosine covariance kernel is compared with the
    theoretical conditional-Gaussian kernel F(x, y).
    """
    exp = "convergence"
    u_grid = np.asarray(u_grid, dtype=float)
    k = u_grid.size
    n_fine = steps_per_day
    grids = [n for n in (1, 2, 4, 5, 8, 10, 16, 20, 25, 40, 50, 100, 200, 400) if n_fine % n == 0]
    if grids[-1] != n_fine:
        grids.append(n_fine)
    delta_f = 1.0 / n_fine
    t_span = float(n_days)

    sum_cos = {n: np.zeros((n_paths, k), dtype=float) for n in grids}
    kernel_sum = np.zeros((k, k), dtype=float)
    count = 0

    t0 = time.perf_counter()
    batches = iter_heston_batches(
        params, n_days, n_fine, n_paths=n_paths, rho=rho,
        seed=seed, chunk_days=chunk_days,
    )
    for batch in batches:
        ret = np.ascontiguousarray(batch.returns)
        p, nd, _ = ret.shape
        cos_fine = [np.cos(np.sqrt(2.0 * u * n_fine) * ret) for u in u_grid]
        for n in grids:
            if n == n_fine:
                cos_list = cos_fine
            else:
                m = n_fine // n
                coarse = ret.reshape(p, nd, n, m).sum(axis=-1)
                cos_list = [np.cos(np.sqrt(2.0 * u * n) * coarse) for u in u_grid]
            for j in range(k):
                sum_cos[n][:, j] += cos_list[j].sum(axis=(1, 2))
        for i in range(k):
            for j in range(i, k):
                kernel_sum[i, j] += float(np.sum(cos_fine[i] * cos_fine[j]))
        count += int(ret.size)
    logger.record(exp, "simulate + coarsened RLT + kernel sums", time.perf_counter() - t0,
                  f"{n_paths} paths x {n_days} days x {n_fine} steps")

    lambda_by_grid = {n: sum_cos[n] / (n_days * n) for n in grids}
    lam_fine = lambda_by_grid[n_fine]
    truth = _truth_lambda(params, u_grid)
    v_intra = intraday_noise_variance(u_grid, params.alpha, params.beta)

    rows: list[dict] = []
    for n in grids:
        delta_n = 1.0 / n
        lam = lambda_by_grid[n]
        for j, u in enumerate(u_grid):
            vals = lam[:, j]
            diff = vals - lam_fine[:, j]
            rmse = float(np.sqrt(np.mean(diff**2)))
            mean_diff = float(diff.mean())
            se_mean_diff = float(diff.std(ddof=1) / np.sqrt(n_paths)) if n_paths > 1 else np.nan
            mean_lam = float(vals.mean())
            sd_lam = float(vals.std(ddof=1)) if n_paths > 1 else 0.0
            se_lam = sd_lam / np.sqrt(n_paths)
            if n == n_fine:
                theory_paired = 0.0
                ratio = np.nan
            else:
                theory_paired = float(np.sqrt(v_intra[j] * (delta_n - delta_f) / t_span))
                ratio = rmse / theory_paired if theory_paired > 0 else np.nan
            rows.append(
                {
                    "n_steps_per_day": int(n),
                    "delta_n": delta_n,
                    "u": float(u),
                    "rmse_paired": rmse,
                    "theory_paired_rmse": theory_paired,
                    "ratio": ratio,
                    "mean_diff_vs_fine": mean_diff,
                    "se_mean_diff": se_mean_diff,
                    "mean_lambda": mean_lam,
                    "se_mean_lambda": se_lam,
                    "true_lambda": float(truth[j]),
                    "bias_mean_lambda": mean_lam - float(truth[j]),
                    "rmse_vs_true_lambda": float(np.sqrt(np.mean((vals - truth[j]) ** 2))),
                }
            )
    convergence = pd.DataFrame(rows)

    t0 = time.perf_counter()
    slope_rows: list[dict] = []
    for j, u in enumerate(u_grid):
        sub = convergence[(convergence["u"] == u) & (convergence["n_steps_per_day"] < n_fine)]
        x_excess = sub["delta_n"].to_numpy() - delta_f
        y = sub["rmse_paired"].to_numpy()
        reg_excess = linregress(np.log(x_excess), np.log(y))
        reg_raw = linregress(np.log(sub["delta_n"].to_numpy()), np.log(y))
        slope_rows.append(
            {
                "u": float(u),
                "v_intra": float(v_intra[j]),
                "slope_vs_delta_excess": float(reg_excess.slope),
                "slope_se": float(reg_excess.stderr),
                "r2": float(reg_excess.rvalue**2),
                "slope_vs_delta_raw": float(reg_raw.slope),
                "mean_ratio_rmse_to_theory": float(sub["ratio"].mean()),
            }
        )
    slopes = pd.DataFrame(slope_rows)

    emp_kernel = kernel_sum / count
    kernel_rows: list[dict] = []
    for i in range(k):
        for j in range(i, k):
            th = float(
                0.5
                * (
                    gamma_laplace((np.sqrt(u_grid[i]) - np.sqrt(u_grid[j])) ** 2, params.alpha, params.beta)
                    + gamma_laplace((np.sqrt(u_grid[i]) + np.sqrt(u_grid[j])) ** 2, params.alpha, params.beta)
                )
            )
            kernel_rows.append(
                {
                    "u": float(u_grid[i]),
                    "v": float(u_grid[j]),
                    "empirical_F": float(emp_kernel[i, j]),
                    "theory_F": th,
                    "diff": float(emp_kernel[i, j]) - th,
                }
            )
    kernel_table = pd.DataFrame(kernel_rows)
    kernel_summary = {
        "n_pairs": int(len(kernel_table)),
        "rmse": float(np.sqrt(np.mean(kernel_table["diff"] ** 2))),
        "max_abs_diff": float(kernel_table["diff"].abs().max()),
        "n_increments": int(count),
        "n_days": n_days,
        "steps_per_day": n_fine,
    }
    logger.record(exp, "summaries + log-log slope fits", time.perf_counter() - t0)

    convergence.to_csv(tables_dir / "convergence.csv", index=False)
    slopes.to_csv(tables_dir / "convergence_slopes.csv", index=False)
    kernel_table.to_csv(tables_dir / "kernel_estimates.csv", index=False)
    _save_json(tables_dir / "kernel_summary.json", kernel_summary)
    return {
        "convergence": convergence,
        "slopes": slopes,
        "kernel": kernel_table,
        "kernel_summary": kernel_summary,
        "lambda_fine": lam_fine,
        "truth": truth,
        "params": params,
        "u_grid": u_grid,
        "n_days": n_days,
        "delta_fine": delta_f,
    }


# ---------------------------------------------------------------------------
# 3. Invariance (c*kappa, theta, sqrt(c)*xi)
# ---------------------------------------------------------------------------
def experiment_invariance(
    tables_dir: Path,
    logger: RuntimeLogger,
    *,
    params: CIRParams = PAPER_PARAMS,
    rho: float = PAPER_RHO,
    c_values: Sequence[float] = (0.5, 1.0, 2.0, 5.0),
    n_paths_per_c: int = 32,
    n_days: int = 2000,
    steps_per_day: int = 400,
    seed: int = SEEDS["invariance"],
    chunk_days: int = 25,
    u_grid: np.ndarray = U_GRID,
) -> dict:
    """Simulate the time-scale transformation c -> (c*kappa, theta, sqrt(c)*xi)."""
    exp = "invariance"
    u_grid = np.asarray(u_grid, dtype=float)
    c_values = [float(c) for c in c_values]
    params_list: list[CIRParams] = []
    c_labels: list[float] = []
    for c in c_values:
        p_c = params.scaled(c)
        params_list.extend([p_c] * n_paths_per_c)
        c_labels.extend([c] * n_paths_per_c)
    n_paths = len(params_list)
    c_arr = np.asarray(c_labels, dtype=float)

    t0 = time.perf_counter()
    batches = iter_heston_batches(
        params_list, n_days, steps_per_day, n_paths=n_paths, rho=rho,
        seed=seed, chunk_days=chunk_days,
    )
    daily = _stream_daily_moments(batches, n_paths, n_days, u_grid)
    logger.record(exp, "simulate + daily RLT (all c)", time.perf_counter() - t0,
                  f"{len(c_values)} values of c x {n_paths_per_c} paths x {n_days} days")

    t0 = time.perf_counter()
    estimates = _fit_paths(daily, u_grid, with_hac=False)
    estimates["c"] = c_arr
    estimates["kappa"] = [p.kappa for p in params_list]
    estimates["theta_param"] = [p.theta for p in params_list]
    estimates["xi"] = [p.xi for p in params_list]
    logger.record(exp, "NLS fits", time.perf_counter() - t0, f"{n_paths} paths")

    truth = _truth_map(params)
    per_c = []
    for c in c_values:
        sub = estimates[estimates["c"] == c]
        s = _summarize_estimates(sub, truth)
        s.insert(0, "c", c)
        per_c.append(s)
    summary = pd.concat(per_c, ignore_index=True)

    true_lam = _truth_lambda(params, u_grid)
    lam_rows: list[dict] = []
    for c in c_values:
        idx = np.where(c_arr == c)[0]
        sub_stats = _lambda_stats(daily[idx], u_grid, true_lam)
        sub_stats.insert(0, "c", c)
        lam_rows.append(sub_stats)
    lambda_table = pd.concat(lam_rows, ignore_index=True)

    trend_rows: list[dict] = []
    log_c = np.log(np.asarray(c_values, dtype=float))
    for j, u in enumerate(u_grid):
        y = lambda_table[lambda_table["u"] == u].sort_values("c")["mean_lambda"].to_numpy()
        reg = linregress(log_c, y)
        trend_rows.append(
            {
                "u": float(u),
                "slope_per_log_c": float(reg.slope),
                "slope_se": float(reg.stderr),
                "t_stat": float(reg.slope / reg.stderr) if reg.stderr > 0 else np.nan,
                "p_value": float(reg.pvalue),
            }
        )
    trends = pd.DataFrame(trend_rows)

    estimates.to_csv(tables_dir / "invariance_estimates.csv", index=False)
    summary.to_csv(tables_dir / "invariance_summary.csv", index=False)
    lambda_table.to_csv(tables_dir / "invariance_lambda.csv", index=False)
    trends.to_csv(tables_dir / "invariance_trends.csv", index=False)
    return {
        "estimates": estimates,
        "summary": summary,
        "lambda_table": lambda_table,
        "trends": trends,
        "c_values": c_values,
        "params": params,
        "u_grid": u_grid,
        "lambda_true": true_lam,
    }


# ---------------------------------------------------------------------------
# 4. Jumps: symmetric and asymmetric compound Poisson
# ---------------------------------------------------------------------------
def _inject_jumps(
    returns: np.ndarray,
    lam_per_day: float,
    size_sampler,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add compound Poisson jumps uniformly inside the intraday grid."""
    out = np.ascontiguousarray(returns).copy()
    n_paths, nd, steps = out.shape
    counts = rng.poisson(lam_per_day, size=(n_paths, nd))
    total = int(counts.sum())
    if total == 0:
        return out
    day_index = np.repeat(np.arange(n_paths * nd), counts.ravel())
    step_index = rng.integers(0, steps, size=total)
    sizes = size_sampler(total, rng)
    flat = out.reshape(-1)
    np.add.at(flat, day_index * steps + step_index, sizes)
    return out


def experiment_jumps(
    tables_dir: Path,
    logger: RuntimeLogger,
    *,
    params: CIRParams = PAPER_PARAMS,
    rho: float = PAPER_RHO,
    n_days: int = 4000,
    steps_per_day: int = 400,
    n_paths: int = 64,
    seed: int = SEEDS["jumps"],
    seed_symmetric: int = SEEDS["jumps_symmetric"],
    seed_asymmetric: int = SEEDS["jumps_asymmetric"],
    chunk_days: int = 25,
    jump_intensity: float = 1.0,
    symmetric_sd: float = 0.5,
    asymmetric_neg_prob: float = 0.8,
    asymmetric_neg_scale: float = 0.4,
    asymmetric_pos_scale: float = 0.25,
    u_grid: np.ndarray = U_GRID,
) -> dict:
    """RLT vs RV/BV under symmetric and asymmetric finite-activity jumps."""
    exp = "jumps"
    u_grid = np.asarray(u_grid, dtype=float)
    k = u_grid.size
    scenarios = ("diffusion", "symmetric", "asymmetric")
    rng_sym = np.random.default_rng(seed_symmetric)
    rng_asym = np.random.default_rng(seed_asymmetric)

    def symmetric_sizes(n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, symmetric_sd, size=n)

    def asymmetric_sizes(n: int, rng: np.random.Generator) -> np.ndarray:
        negative = rng.random(n) < asymmetric_neg_prob
        sizes = np.where(
            negative,
            -rng.exponential(asymmetric_neg_scale, size=n),
            rng.exponential(asymmetric_pos_scale, size=n),
        )
        return sizes

    lam_sum = {s: np.zeros((n_paths, k), dtype=float) for s in scenarios}
    rv_sum = {s: np.zeros(n_paths, dtype=float) for s in scenarios}
    bv_sum = {s: np.zeros(n_paths, dtype=float) for s in scenarios}

    t0 = time.perf_counter()
    batches = iter_heston_batches(
        params, n_days, steps_per_day, n_paths=n_paths, rho=rho,
        seed=seed, chunk_days=chunk_days,
    )
    for batch in batches:
        base = np.ascontiguousarray(batch.returns)
        for scenario in scenarios:
            if scenario == "diffusion":
                ret = base
            elif scenario == "symmetric":
                ret = _inject_jumps(base, jump_intensity, symmetric_sizes, rng_sym)
            else:
                ret = _inject_jumps(base, jump_intensity, asymmetric_sizes, rng_asym)
            daily = _cos_daily(ret, batch.delta, u_grid)  # (P, nd, K)
            lam_sum[scenario] += daily.sum(axis=1)
            rv_sum[scenario] += np.sum(ret * ret, axis=(1, 2))
            bv_sum[scenario] += 0.5 * np.pi * np.sum(
                np.abs(ret[:, :, 1:] * ret[:, :, :-1]), axis=(1, 2)
            )
    logger.record(exp, "simulate + inject jumps + daily RLT/RV/BV", time.perf_counter() - t0,
                  f"{n_paths} paths x {n_days} days x {steps_per_day} steps, {len(scenarios)} scenarios")

    t0 = time.perf_counter()
    true_lam = _truth_lambda(params, u_grid)
    truth_params = _truth_map(params)
    truth_all = dict(truth_params)
    truth_all["rv_rate"] = params.theta
    truth_all["bv_rate"] = params.theta

    est_frames: list[pd.DataFrame] = []
    lam_frames: list[pd.DataFrame] = []
    summary_frames: list[pd.DataFrame] = []
    for scenario in scenarios:
        lam_hat = lam_sum[scenario] / n_days
        rv_rate = rv_sum[scenario] / n_days
        bv_rate = bv_sum[scenario] / n_days
        rows: list[dict] = []
        for p in range(n_paths):
            fit = fit_gamma_laplace(u_grid, lam_hat[p])
            rows.append(
                {
                    "scenario": scenario,
                    "path": p,
                    "alpha_hat": fit.alpha,
                    "beta_hat": fit.beta,
                    "theta_hat": fit.theta,
                    "xi2_over_kappa_hat": fit.xi2_over_kappa,
                    "stationary_variance_hat": fit.stationary_variance,
                    "sse": fit.sse,
                    "rmse_fit": fit.rmse,
                    "fit_success": bool(fit.success),
                    "rv_rate": float(rv_rate[p]),
                    "bv_rate": float(bv_rate[p]),
                    "lambda_mean_sq_error": float(np.mean((lam_hat[p] - true_lam) ** 2)),
                }
            )
        est = pd.DataFrame(rows)
        est_frames.append(est)
        s = _summarize_estimates(est, truth_all)
        s.insert(0, "scenario", scenario)
        summary_frames.append(s)
        # Lambda summary per scenario from per-path RLT estimates.
        lrows: list[dict] = []
        for j, u in enumerate(u_grid):
            vals = lam_hat[:, j]
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            se = sd / np.sqrt(n_paths)
            lrows.append(
                {
                    "scenario": scenario,
                    "u": float(u),
                    "true_lambda": float(true_lam[j]),
                    "mean_lambda": mean,
                    "bias": mean - float(true_lam[j]),
                    "sd": sd,
                    "se_mean": se,
                    "t_bias": (mean - float(true_lam[j])) / se if se > 0 else np.nan,
                    "rmse": float(np.sqrt(np.mean((vals - true_lam[j]) ** 2))),
                    "ci_low": mean - 1.96 * se,
                    "ci_high": mean + 1.96 * se,
                }
            )
        lam_frames.append(pd.DataFrame(lrows))
    logger.record(exp, "NLS fits + summaries", time.perf_counter() - t0,
                  f"{n_paths * len(scenarios)} fits")

    estimates = pd.concat(est_frames, ignore_index=True)
    summary = pd.concat(summary_frames, ignore_index=True)
    lambda_table = pd.concat(lam_frames, ignore_index=True)
    estimates.to_csv(tables_dir / "jumps_estimates.csv", index=False)
    summary.to_csv(tables_dir / "jumps_summary.csv", index=False)
    lambda_table.to_csv(tables_dir / "jumps_lambda.csv", index=False)
    _save_json(
        tables_dir / "jumps_metadata.json",
        {
            "jump_intensity_per_day": jump_intensity,
            "symmetric_sd": symmetric_sd,
            "asymmetric": {
                "neg_prob": asymmetric_neg_prob,
                "neg_scale": asymmetric_neg_scale,
                "pos_scale": asymmetric_pos_scale,
                "mean_jump": -asymmetric_neg_prob * asymmetric_neg_scale
                + (1.0 - asymmetric_neg_prob) * asymmetric_pos_scale,
                "second_moment_jump": 2.0 * asymmetric_neg_prob * asymmetric_neg_scale**2
                + 2.0 * (1.0 - asymmetric_neg_prob) * asymmetric_pos_scale**2,
            },
            "symmetric_second_moment_jump": symmetric_sd**2,
            "implied_rv_bias_symmetric": jump_intensity * symmetric_sd**2,
            "n_days": n_days, "steps_per_day": steps_per_day, "n_paths": n_paths,
            "seed": seed, "seed_symmetric": seed_symmetric,
            "seed_asymmetric": seed_asymmetric,
        },
    )
    return {
        "estimates": estimates,
        "summary": summary,
        "lambda_table": lambda_table,
        "params": params,
        "u_grid": u_grid,
    }


# ---------------------------------------------------------------------------
# 5. Misspecification: regime-switching and lognormal SV
# ---------------------------------------------------------------------------
def _specification_summary(
    dgp: str,
    estimates: pd.DataFrame,
    residuals: pd.DataFrame,
    extra: Mapping,
) -> dict:
    out: dict = {
        "dgp": dgp,
        "n_paths": int(len(estimates)),
        "j_reject_5pct": float((estimates["j_pvalue"] < 0.05).mean()),
        "j_reject_1pct": float((estimates["j_pvalue"] < 0.01).mean()),
        "j_stat_mean": float(estimates["j_stat"].mean()),
        "j_stat_median": float(estimates["j_stat"].median()),
        "j_pvalue_median": float(estimates["j_pvalue"].median()),
        "mean_rmse_fit": float(estimates["rmse_fit"].mean()),
        "mean_se_theta": float(estimates["se_theta"].mean()),
    }
    for col in (
        "alpha_hat", "beta_hat", "theta_hat", "xi2_over_kappa_hat",
        "stationary_variance_hat",
    ):
        out[f"mean_{col}"] = float(estimates[col].mean())
        out[f"sd_{col}"] = float(estimates[col].std(ddof=1))
    out["rms_mean_residual"] = float(np.sqrt(np.mean(residuals["mean_residual"] ** 2)))
    out.update(extra)
    return out


def experiment_misspecification(
    tables_dir: Path,
    logger: RuntimeLogger,
    *,
    params: CIRParams = PAPER_PARAMS,
    rho: float = PAPER_RHO,
    n_days: int = 2000,
    steps_per_day: int = 400,
    n_paths: int = 64,
    seed_regime: int = SEEDS["regime_switching"],
    seed_lognormal: int = SEEDS["lognormal"],
    chunk_days: int = 25,
    u_grid: np.ndarray = U_GRID,
) -> dict:
    """Residual-based J tests for two non-Gamma stationary variance laws."""
    exp = "misspecification"
    u_grid = np.asarray(u_grid, dtype=float)

    # --- Regime-switching CIR (two symmetric regimes, p01 = p10 = 0.01) ---
    low = CIRParams(kappa=0.05, theta=0.15, xi=0.06)
    high = CIRParams(kappa=0.05, theta=1.20, xi=0.15)
    regimes = [low, high]
    p01, p10 = 0.01, 0.01
    t0 = time.perf_counter()
    batches = iter_regime_switching_batches(
        regimes, p01, p10, n_days, steps_per_day, n_paths=n_paths,
        rho=rho, seed=seed_regime, chunk_days=chunk_days,
    )
    daily_regime = _stream_daily_moments(batches, n_paths, n_days, u_grid)
    logger.record(exp, "regime-switching simulate + daily RLT", time.perf_counter() - t0,
                  f"{n_paths} paths x {n_days} days x {steps_per_day} steps")

    t0 = time.perf_counter()
    est_regime = _fit_paths(daily_regime, u_grid, with_hac=True)
    alt_regime = gamma_mixture_laplace(
        u_grid,
        [(low.alpha, low.beta), (high.alpha, high.beta)],
        weights=[0.5, 0.5],
    )
    fit_alt_regime = fit_gamma_laplace(u_grid, alt_regime)
    logger.record(exp, "regime-switching fits + HAC", time.perf_counter() - t0,
                  "mixture-of-Gammas LT used as approximate population reference")

    # --- Lognormal SV (heavy right tail, same stationary mean as baseline) ---
    log_sd = 1.2
    log_mean = float(np.log(params.theta) - 0.5 * log_sd**2)
    log_kappa = 0.05
    t0 = time.perf_counter()
    batches = iter_lognormal_sv_batches(
        log_mean, log_sd, log_kappa, n_days, steps_per_day, n_paths=n_paths,
        rho=rho, seed=seed_lognormal, chunk_days=max(chunk_days, 50),
    )
    daily_lognormal = _stream_daily_moments(batches, n_paths, n_days, u_grid)
    logger.record(exp, "lognormal SV simulate + daily RLT", time.perf_counter() - t0,
                  f"{n_paths} paths x {n_days} days, log_sd={log_sd}, kappa_log={log_kappa}")

    t0 = time.perf_counter()
    est_lognormal = _fit_paths(daily_lognormal, u_grid, with_hac=True)
    alt_lognormal = np.asarray(lognormal_laplace(u_grid, log_mean, log_sd), dtype=float)
    fit_alt_lognormal = fit_gamma_laplace(u_grid, alt_lognormal)
    logger.record(exp, "lognormal fits + HAC", time.perf_counter() - t0,
                  "Gauss-Hermite population LT used as reference")

    # --- Residual summaries and tables ---
    est_frames: list[pd.DataFrame] = []
    residual_frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    configs = [
        ("regime_switching", est_regime, daily_regime, alt_regime, fit_alt_regime,
         {"dgp_detail": "two-state CIR, low(0.05,0.15,0.06)/high(0.05,1.20,0.15), p01=p10=0.01"}),
        ("lognormal_sv", est_lognormal, daily_lognormal, alt_lognormal, fit_alt_lognormal,
         {"dgp_detail": f"log-OU variance, log_mean={log_mean:.4f}, log_sd={log_sd}, kappa_log={log_kappa}"}),
    ]
    for dgp, est, daily, alt_truth, fit_alt, meta in configs:
        est = est.copy()
        est.insert(0, "dgp", dgp)
        est_frames.append(est)
        lam_paths = daily.mean(axis=1)  # (P, K)
        fitted_paths = np.array(
            [gamma_laplace(u_grid, a, b) for a, b in zip(est["alpha_hat"], est["beta_hat"])]
        )
        resid = lam_paths - fitted_paths
        mean_resid = resid.mean(axis=0)
        se_resid = resid.std(axis=0, ddof=1) / np.sqrt(n_paths)
        reference_resid = alt_truth - fit_alt.fitted
        rows: list[dict] = []
        for j, u in enumerate(u_grid):
            rows.append(
                {
                    "dgp": dgp,
                    "u": float(u),
                    "mean_residual": float(mean_resid[j]),
                    "se_residual": float(se_resid[j]),
                    "ci_low": float(mean_resid[j] - 1.96 * se_resid[j]),
                    "ci_high": float(mean_resid[j] + 1.96 * se_resid[j]),
                    "reference_residual": float(reference_resid[j]),
                    "reference_truth_lambda": float(alt_truth[j]),
                    "mean_lambda": float(lam_paths[:, j].mean()),
                    "mean_gamma_fitted": float(fitted_paths[:, j].mean()),
                }
            )
        res_df = pd.DataFrame(rows)
        residual_frames.append(res_df)
        extra = {
            "n_days": int(n_days),
            "steps_per_day": int(steps_per_day),
            "reference_rmse_fit": float(fit_alt.rmse),
            "reference_alpha": float(fit_alt.alpha),
            "reference_beta": float(fit_alt.beta),
            "reference_theta": float(fit_alt.theta),
            "seed": int(seed_regime if dgp == "regime_switching" else seed_lognormal),
        }
        extra.update(meta)
        summary_rows.append(_specification_summary(dgp, est, res_df, extra))

    estimates = pd.concat(est_frames, ignore_index=True)
    residuals = pd.concat(residual_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows)

    estimates.to_csv(tables_dir / "misspecification_estimates.csv", index=False)
    summary.to_csv(tables_dir / "misspecification_summary.csv", index=False)
    residuals.to_csv(tables_dir / "specification_residuals.csv", index=False)
    _save_json(
        tables_dir / "misspecification_metadata.json",
        {
            "regime_switching": {
                "low": {"kappa": low.kappa, "theta": low.theta, "xi": low.xi,
                        "alpha": low.alpha, "beta": low.beta},
                "high": {"kappa": high.kappa, "theta": high.theta, "xi": high.xi,
                         "alpha": high.alpha, "beta": high.beta},
                "p01": p01, "p10": p10,
                "mixture_weights": [0.5, 0.5],
                "alt_laplace": alt_regime.tolist(),
            },
            "lognormal_sv": {
                "log_mean": log_mean, "log_sd": log_sd, "kappa_log": log_kappa,
                "alt_laplace": alt_lognormal.tolist(),
            },
            "u_grid": u_grid.tolist(),
            "seed_regime": seed_regime, "seed_lognormal": seed_lognormal,
        },
    )
    return {
        "estimates": estimates,
        "summary": summary,
        "residuals": residuals,
        "u_grid": u_grid,
        "params": params,
    }


# ---------------------------------------------------------------------------
# 6. Euler vs exact CIR discretisation bias (small auxiliary table)
# ---------------------------------------------------------------------------
def experiment_euler_discretisation(
    tables_dir: Path,
    logger: RuntimeLogger,
    *,
    params: CIRParams = CIRParams(kappa=0.05, theta=0.5, xi=0.12),
    deltas: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    n_paths: int = 4000,
    n_steps: int = 120,
    burn_in: int = 60,
    seed: int = SEEDS["euler"],
) -> dict:
    """Stationary variance of exact CIR vs Euler-Maruyama at coarse steps."""
    exp = "euler_discretisation"
    t0 = time.perf_counter()
    rows: list[dict] = []
    for i, delta in enumerate(deltas):
        exact = simulate_cir_paths(
            params, n_steps, float(delta), n_paths=n_paths, seed=seed + i, x0=None
        )[:, burn_in:]
        euler = simulate_cir_euler(
            params, n_steps, float(delta), n_paths=n_paths, seed=seed + i, x0=None
        )[:, burn_in:]
        exact_var = float(exact.var(ddof=1))
        euler_var = float(euler.var(ddof=1))
        th_var = params.stationary_variance
        euler_theory = params.theta * params.xi**2 / (2.0 * params.kappa - params.kappa**2 * delta)
        rows.append(
            {
                "delta": float(delta),
                "kappa_delta": params.kappa * delta,
                "exact_mean": float(exact.mean()),
                "exact_var": exact_var,
                "theory_var": th_var,
                "exact_var_bias_pct": 100.0 * (exact_var - th_var) / th_var,
                "euler_mean": float(euler.mean()),
                "euler_var": euler_var,
                "euler_theory_var": euler_theory,
                "euler_theory_bias_pct": 100.0 * (euler_theory - th_var) / th_var,
                "euler_empirical_bias_pct": 100.0 * (euler_var - th_var) / th_var,
            }
        )
    table = pd.DataFrame(rows)
    logger.record(exp, "exact vs Euler CIR paths", time.perf_counter() - t0,
                  f"{n_paths} paths x {n_steps} steps x {len(deltas)} deltas")
    table.to_csv(tables_dir / "euler_discretisation.csv", index=False)
    return {"table": table, "params": params}
