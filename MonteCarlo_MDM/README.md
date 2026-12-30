# RLT Monte Carlo: Latent Stochastic Volatility via Realized Laplace Transforms

A reproducible, seeded Monte Carlo study of the **Realized Laplace Transform (RLT)** estimator of latent stochastic volatility, following Todorov & Tauchen (2012). The code simulates Heston/CIR log-price paths with exact CIR variance transitions, builds the RLT from intraday returns, calibrates the stationary Gamma/CIR Laplace transform by non-linear least squares, and studies finite-sample inference, convergence, invariance, jump robustness and misspecification.

Everything here is **simulated data only**; no empirical market data are used.

## Highlights

- Exact CIR sampling from the stationary Gamma law via scaled non-central chi-square, with leverage-coupled Heston price increments, optional drift, and an Euler–Maruyama CIR baseline.
- Vectorised RLT computation, closed-form Gamma Laplace transform, conditional Gaussian covariance kernel `F(x,y)`, RV/BV benchmarks, and an intraday-noise variance formula.
- Bounded multi-start NLS calibration of `(alpha, beta)`, HAC (Newey–West) sandwich inference, over-identification `J` test, and a null-imposed circular block bootstrap.
- Five seeded experiment suites plus an exact-vs-Euler discretisation table, all driven by `scripts/run_all.py`, writing tidy CSV/JSON outputs and clean PNG figures under `outputs/`.
- 29 unit tests covering simulation exactness, estimator identities, guards, calibration recovery, HAC/J inference, block bootstrap and Gamma-mixture transforms.

## Setup

Python >= 3.10 is required. From the repository root:

```bash
python -m pip install -e ".[dev]"
# or simply install the runtime dependencies:
python -m pip install numpy scipy pandas matplotlib pytest
```

The script adds `src/` to `sys.path`, so an editable install is optional.

## Quickstart

```bash
# 1. Run the unit tests
python -m pytest tests/

# 2. Reproduce all tables and figures (full run ~4-8 minutes on a laptop CPU)
python scripts/run_all.py

# 3. Fast smoke test into a temporary directory (not for reported results)
python scripts/run_all.py --quick --output-dir C:/Users/<you>/AppData/Local/Temp/rlt_quick
```

Minimal Python API example:

```python
import sys, numpy as np
sys.path.insert(0, "src")
from rlt_sim import (
    CIRParams, U_GRID, fit_gamma_laplace, gamma_laplace,
    iter_heston_batches, rlt_daily_moments,
)

params = CIRParams(kappa=0.02, theta=0.5, xi=0.07)   # alpha=4.0816, beta=8.1633
u = U_GRID                                            # [0.5, 1.25, 2.5, 3.75]

daily = []
for batch in iter_heston_batches(params, 2000, 400, n_paths=16, rho=-0.7, seed=1):
    for path_return in batch.returns:                 # (nd, 400)
        daily.append(rlt_daily_moments(path_return, batch.delta, u))
lam = np.mean([d.mean(axis=0) for d in daily], axis=0)
fit = fit_gamma_laplace(u, lam)
print(fit.alpha, fit.beta, fit.theta, fit.xi2_over_kappa)
np.testing.assert_allclose(fit.fitted, gamma_laplace(u, fit.alpha, fit.beta))
```

## Repository layout

```text
MonteCarlo_MDM/
├── pyproject.toml
├── README.md
├── REPORT.md
├── scripts/
│   └── run_all.py                 # end-to-end experiment driver
├── src/rlt_sim/
│   ├── __init__.py                # public API exports
│   ├── cir_sim.py                 # CIR/Heston simulation engines & generators
│   ├── rlt.py                     # RLT, Laplace transforms, kernels, RV/BV
│   ├── calibration.py             # NLS fit, HAC/J test, block bootstrap
│   ├── experiments.py             # seeded experiment suites & runtime logger
│   └── plotting.py                # publication-style figures (Agg backend)
├── tests/
│   ├── test_cir_sim.py
│   ├── test_rlt.py
│   └── test_calibration.py
└── outputs/                       # produced by scripts/run_all.py
    ├── tables/                    # CSV/JSON tables, runtime log, manifest
    └── figures/                   # five PNG figures
```

## Methodology

### Simulation (`rlt_sim.cir_sim`)

In daily time units,

```
dV_t = kappa (theta - V_t) dt + xi sqrt(V_t) dB_t
dX_t = alpha_t dt + sqrt(V_t) dW_t,     d<W, B>_t = rho dt
```

The variance transitions are exact: `V_{t+Delta} | V_t ~ c * chi'^2_d(lambda)` with `c = xi^2 (1 - e^{-kappa Delta}) / (4 kappa)`, `d = 4 kappa theta / xi^2` and `lambda = V_t e^{-kappa Delta} / c`; the initial variance is drawn from the stationary `Gamma(alpha, beta)` law, `alpha = 2 kappa theta / xi^2`, `beta = 2 kappa / xi^2`. For leverage, the standardised exact CIR innovation `Z^V` is combined with an independent Gaussian to form `Z^W = rho Z^V + sqrt(1 - rho^2) eps`, and `r = alpha_t Delta + sqrt(V_t Delta) Z^W`. This matches `Corr(Z^W, Z^V) = rho` exactly and converges to the Heston/CIR diffusion as `Delta -> 0`. Alternative generators cover Euler–Maruyama CIR (`simulate_cir_euler`), regime-switching CIR (`iter_regime_switching_batches`) and heavy-tailed lognormal SV (`iter_lognormal_sv_batches`). All generators use `numpy.random.default_rng` with explicit seeds or a user-supplied `Generator`.

### RLT and transforms (`rlt_sim.rlt`)

For log-returns `dX_i` on a grid of spacing `Delta_n = 1/n` and T days:

```
V_T(u)        = Delta_n * sum_i cos( sqrt(2u / Delta_n) * dX_i )
Lambda_hat(u) = V_T(u) / T = mean_i cos( sqrt(2u / Delta_n) * dX_i )
```

Under the CIR model the stationary Laplace transform is `L(u; alpha, beta) = (1 + u/beta)^(-alpha)`. The module also provides `gamma_mixture_laplace`, `lognormal_laplace` (Gauss–Hermite), the conditional Gaussian covariance kernel

```
F(x, y) = 0.5 * [ L((x - y)^2 / 2) + L((x + y)^2 / 2) ],
```

its RLT-frequency form `rlt_covariance_kernel(u, v)`, the intraday-noise variance `v_intra(u) = 0.5 (1 + L(4u)) - L(2u)`, and annualised/daily RV and BV benchmarks. Guards enforce finite inputs and `Delta_n > 0`, `u >= 0`, `alpha > 0`, `beta > 0`.

### Calibration and inference (`rlt_sim.calibration`)

`fit_gamma_laplace` solves the bounded NLS problem in `(log alpha, log beta)` with analytic Jacobians and multi-start initialisation, returning `alpha_hat`, `beta_hat`, `theta_hat = alpha_hat / beta_hat` and `xi2_over_kappa_hat = 2 / beta_hat`. `kappa` and `xi` are **not** separately identified from the marginal transform: `(kappa, theta, xi)` and `(c kappa, theta, sqrt(c) xi)` give the same `(alpha, beta)`.

For `K > 2`, `newey_west_long_run_covariance` computes a Bartlett HAC estimate (default lag `min(100, max(10, T//40))` days, i.e. 100 days at `T = 4000`, about twice the 35-day variance half-life). `hac_inference` returns sandwich standard errors and confidence intervals; `overidentification_test` computes `J = T (R' gbar)' (R' Omega R)^(-1) (R' gbar) ~ chi^2_{K-2}` where `R` spans the orthogonal complement of the NLS Jacobian. `block_bootstrap_calibration` implements a null-imposed circular block bootstrap: centered daily moment series are resampled in blocks, the fitted Gamma transform is added back, and calibration and `J` are recomputed.

## Experiments (`rlt_sim.experiments`)

| # | Function | Design (full run) | Purpose |
|---|----------|-------------------|---------|
| 1 | `experiment_baseline` | `kappa=0.02, theta=0.5, xi=0.07, rho=-0.7`, `T=4000` days, `n=400`, `R=64` paths, seed `20240101`; bootstrap seed `20240102` | Baseline calibration, HAC inference, J size, block bootstrap |
| 2 | `experiment_convergence` | Paper params, `T=2000`, `R=64`, fine grid `n=400` aggregated to 14 grids from `n=1` to `400` | Paired RMSE of `Lambda_hat` vs fine grid against `sqrt(v_intra(u)(Delta_n - Delta_f)/T)`; log–log slopes; empirical covariance kernel vs `F` over 10 pairs |
| 3 | `experiment_invariance` | `(c kappa, theta, sqrt(c) xi)` for `c in {0.5, 1, 2, 5}`, `T=2000`, 32 paths per `c` (128 total) | Invariance of RLT and identified parameters to the time-scale transformation |
| 4 | `experiment_jumps` | Paper params, `T=4000`, `R=64`; compound Poisson jumps, intensity 1/day: symmetric `N(0, 0.5^2)` and asymmetric 80% `-Exp(scale=0.4)` / 20% `+Exp(scale=0.25)`; shared base paths | RLT vs RV/BV bias under finite-activity jumps, with no truncation tuning |
| 5 | `experiment_misspecification` | Paper params + `rho=-0.7`, `T=2000`, `R=64`; (a) two-state regime-switching CIR, (b) lognormal SV with `log_sd=1.2`, `kappa_log=0.05` | Heavy-tail / non-Gamma alternatives; residual comparisons and HAC `J` rejection rates |
| 6 | `experiment_euler_discretisation` | `kappa=0.05, theta=0.5, xi=0.12`, 4000 paths, 120 steps after 60 burn-in, `Delta in {0.25, 0.5, 1, 2, 4}` | Exact CIR vs Euler–Maruyama stationary variance bias |

All seeds live in `SEEDS`; wall-clock runtime per experiment is collected by `RuntimeLogger` and written to `outputs/tables/runtime_log.csv`.

## Outputs

`python scripts/run_all.py` writes:

**Figures (`outputs/figures/`)**

- `transform_fit.png` — mean RLT with 95% MC CI vs true and fitted Gamma Laplace transforms.
- `sqrt_delta_convergence.png` — (a) paired discretisation RMSE and `sqrt(Delta)` theory; (b) empirical covariance kernel vs theoretical `F`.
- `invariance.png` — (a) RLT bias across `c`; (b) identified parameter ratios with CI.
- `jump_robustness.png` — (a) relative bias of `theta`, `xi^2/kappa`, RV and BV; (b) RLT bias by `u`.
- `specification_residuals.png` — mean Gamma-fit residuals with CI and theoretical reference residuals for both misspecified DGPs.

**Tables (`outputs/tables/`)**

- Baseline: `baseline_estimates.csv`, `baseline_summary.csv`, `baseline_lambda.csv`, `baseline_inference_summary.json`, `baseline_bootstrap.json`, `baseline_metadata.json`.
- Convergence: `convergence.csv`, `convergence_slopes.csv`, `kernel_estimates.csv`, `kernel_summary.json`.
- Invariance: `invariance_estimates.csv`, `invariance_summary.csv`, `invariance_lambda.csv`, `invariance_trends.csv`.
- Jumps: `jumps_estimates.csv`, `jumps_summary.csv`, `jumps_lambda.csv`, `jumps_metadata.json`.
- Misspecification: `misspecification_estimates.csv`, `misspecification_summary.csv`, `specification_residuals.csv`, `misspecification_metadata.json`.
- Discretisation: `euler_discretisation.csv`.
- Runtime and manifest: `runtime_log.csv`, `run_manifest.json`.

`REPORT.md` summarises the observed numbers, caveats and resume bullets from the executed full run.

## References

- Todorov, V. & Tauchen, G. (2012). Realized Laplace transforms for pure-jump semimartingales. *Annals of Statistics* 40(2), 1233–1262.
- Cox, J. C., Ingersoll, J. E. & Ross, S. A. (1985). A theory of the term structure of interest rates. *Econometrica* 53(2), 385–407.
- Broadie, M. & Kaya, O. (2006). Exact simulation of stochastic volatility and other affine jump diffusion processes. *Operations Research* 54(2), 217–231.
- Andersen, T. G., Dobrev, D. & Schaumburg, E. (2012). Jump-robust volatility estimation using nearest neighbor truncation. *Journal of Econometrics* 169(1), 75–93.
