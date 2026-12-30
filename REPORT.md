# Report: Monte Carlo Study of the Realized Laplace Transform

**Scope.** Simulated data only. This report summarises the executed full run of `python scripts/run_all.py` on Python 3.12.4 (numpy 2.5.0, scipy 1.18.0, pandas 3.0.5, matplotlib 3.11.0). All results are deterministic given the seeds in `rlt_sim.experiments.SEEDS`; every table and figure cited below is under `outputs/`. The final full run took **455.3 s** wall-clock in a single process (an earlier identical run, same seeds and results, took 234.5 s; timings depend on machine load). In the final run the main costs were 81.6 s baseline simulation, 136.5 s jumps, 61.7 s convergence, 91.4 s invariance and 60.9 s misspecification simulation, with the remainder in fits, bootstrap, figures and the Euler table. `pytest tests/` reports **29 passed**.

## 1. Baseline calibration and inference

Design: CIR/Heston with `kappa=0.02, theta=0.5, xi=0.07` (Feller ratio 4.08, variance half-life 34.7 days, stationary variance `theta*xi^2/(2*kappa)=0.06125`), leverage `rho=-0.7`, `T=4000` days, `n=400` intraday steps (`Delta=0.0025`), `R=64` independent paths, seed `20240101`. The identified transform parameters are `alpha=4.0816`, `beta=8.1633`, `xi^2/kappa=0.245`, with target `L(u)=[0.78455, 0.55904, 0.33606, 0.21376]` at `u=[0.5, 1.25, 2.5, 3.75]`.

**Table 1 — Per-path NLS estimates (R=64, T=4000).** Source: `baseline_summary.csv`.

| Parameter | True | Mean estimate | Bias (MC SE) | SD across paths | RMSE | Relative bias |
|---|---:|---:|---:|---:|---:|---:|
| `alpha` | 4.0816 | 4.2198 | +0.1382 (0.0721) | 0.5765 | 0.5884 | +3.39% |
| `beta` | 8.1633 | 8.3337 | +0.1704 (0.1604) | 1.2836 | 1.2848 | +2.09% |
| `theta` | 0.5000 | 0.5091 | +0.00914 (0.00481) | 0.03849 | 0.03926 | +1.83% |
| `xi^2/kappa` | 0.2450 | 0.2456 | +0.00058 (0.00469) | 0.03752 | 0.03723 | +0.24% |
| stationary variance | 0.06125 | 0.06288 | +0.00163 (0.00161) | 0.01287 | 0.01288 | +2.66% |

All five biases are within two MC standard errors of zero (t-stats 1.92, 1.06, 1.90, 0.12 and 1.01). Fitting the pooled mean RLT over all 64×4000 days gives `alpha=4.0669, beta=7.9908, theta=0.5090, xi^2/kappa=0.2503`, with fit RMSE `3.95e-6` (`baseline_metadata.json`; `transform_fit.png`).

**Table 2 — RLT bias by frequency.** Source: `baseline_lambda.csv`.

| `u` | True `L(u)` | Mean `Lambda_hat(u)` | Bias | MC SE of mean | Per-path SD | RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.78455 | 0.78127 | −0.00328 | 0.00176 | 0.01409 | 0.01436 |
| 1.25 | 0.55904 | 0.55373 | −0.00531 | 0.00289 | 0.02312 | 0.02355 |
| 2.50 | 0.33606 | 0.33054 | −0.00553 | 0.00310 | 0.02478 | 0.02520 |
| 3.75 | 0.21376 | 0.20911 | −0.00465 | 0.00269 | 0.02154 | 0.02187 |

The RLT bias is negative at every frequency, `−0.4%` to `−2.2%` of `L(u)` (each about 1.7–1.9 MC SE). The sign is not stable at this sample size: the no-jump arm of the jump experiment (same parameters, `T`, `R` and grid, seed `20240401`) gives small positive biases of `+0.0011` to `+0.0022` (all within 0.6 MC SE). The baseline biases are therefore consistent with Monte Carlo noise plus at most a small O(`Delta`) finite-grid effect; per-path SDs are about 2–10% of `L(u)`.

**HAC inference, J size and bootstrap.** Source: `baseline_inference_summary.json`, `baseline_bootstrap.json`. Average HAC sandwich SEs are `0.514` (`alpha`), `1.102` (`beta`), `0.0295` (`theta`) and `0.0330` (`xi^2/kappa`), close to the empirical SDs across paths (0.576, 1.284, 0.0385, 0.0375). Empirical 95% coverage is **82.8%** for `theta` (53/64) and **92.2%** for `xi^2/kappa` (59/64); `theta` under-covers because the HAC SE (mean 0.0295) is somewhat smaller than the actual path-to-path SD (0.0385). The over-identification statistic on the 4-point grid (`df=2`) has mean 2.62 and median 1.80 (chi-square_2 mean 2, median 1.39), rejects at 5% in **9.4%** of paths (6/64) and at 1% in **4.7%** (3/64), with median p-value 0.406 — mildly liberal at 5% but acceptable at 1%. A null-imposed circular block bootstrap on path 0 (400 replications, block length 100 days) gives SEs `0.491, 1.212, 0.0359, 0.0430` and 95% percentile CIs for `alpha [2.88, 4.78]`, `beta [5.42, 10.33]`, `theta [0.439, 0.577]`, `xi^2/kappa [0.194, 0.369]`, all covering the true values; path-0 `J=1.993` (chi-square p=0.369, bootstrap p=0.509; bootstrap 95th percentile 9.63).

## 2. Convergence, square-root error law and covariance kernel

Design: paper parameters, `T=2000`, `R=64`, seed `20240201`, one fine simulation with `n=400` steps/day (51.2 million increments) aggregated into 14 grids from `n=1` to `n=400` (`Delta_n=1/n`), paired with the fine grid (`Delta_f=1/400`). Source: `convergence_slopes.csv`, `convergence.csv`, `kernel_estimates.csv`, `kernel_summary.json`, `sqrt_delta_convergence.png`.

**Table 3 — Paired RMSE law.** Log–log slope of paired RMSE on `Delta_n - Delta_f` for the 13 grids with `n < 400`; theory is `sqrt(v_intra(u)(Delta_n - Delta_f)/T)`.

| `u` | `v_intra(u)` | Slope on `Delta_n-Delta_f` (SE) | R^2 | Mean ratio empirical/theory |
|---:|---:|---:|---:|---:|
| 0.50 | 0.0805 | 0.497 (0.010) | 0.9953 | 0.948 |
| 1.25 | 0.2351 | 0.475 (0.012) | 0.9928 | 0.950 |
| 2.50 | 0.3769 | 0.448 (0.015) | 0.9873 | 0.971 |
| 3.75 | 0.4371 | 0.432 (0.015) | 0.9874 | 0.999 |

The slopes cluster around the theoretical 0.5 and the empirical paired RMSE tracks the square-root law across four orders of magnitude in `Delta_n`; the slight flattening with `u` comes from the coarsest grids (`Delta_n` near 0.2–1 day), where higher-order finite-grid effects enter and where the empirical RMSE sits 5–10% below the leading-order prediction. Ratios at individual grids range from 0.82 to 1.32, with the largest values at near-fine grids for `u=2.5, 3.75` where only 64 paths are available to estimate a small paired variance.

**Kernel.** Across the 10 unique pairs `(u_i, u_j)`, the empirical pooled cosine kernel has RMSE **0.00384** and maximum absolute deviation **0.00598** from the theoretical conditional Gaussian kernel `F(u,v) = 0.5 [L((sqrt(u)-sqrt(v))^2) + L((sqrt(u)+sqrt(v))^2)]`; empirical values range from 0.296 to 0.709 versus theory 0.290 to 0.704. Nine of the ten empirical values lie slightly *above* theory (by +0.00042 to +0.00598); the diagonal pair `(3.75, 3.75)` lies below by only `−0.00004`. The near-uniform positive offset is much larger than the MC SE of each pooled moment (about `6e-5`), so it reflects a small systematic finite-grid/leverage effect rather than sampling noise. No unverified theoretical bias curve is overlaid; the figure compares only the leading-order paired-noise law and the kernel.

## 3. Invariance under `(c*kappa, theta, sqrt(c)*xi)`

Design: `c in {0.5, 1, 2, 5}`, `T=2000`, 32 paths per `c` (128 total), `rho=-0.7`, seed `20240301`. All four designs have identical `alpha=4.0816, beta=8.1633`, hence identical `L(u)`, but different variance persistence (`kappa` from 0.01 to 0.10). Source: `invariance_lambda.csv`, `invariance_summary.csv`, `invariance_trends.csv`, `invariance.png`.

**Table 4 — Trend in mean RLT across `c`.** Slope of mean `Lambda_hat(u)` on `log c` (four design points).

| `u` | Slope per `log c` (SE) | t | p-value |
|---:|---:|---:|---:|
| 0.50 | +0.00206 (0.00137) | 1.50 | 0.271 |
| 1.25 | +0.00270 (0.00215) | 1.26 | 0.336 |
| 2.50 | +0.00176 (0.00228) | 0.77 | 0.522 |
| 3.75 | +0.00067 (0.00204) | 0.33 | 0.775 |

No frequency shows a significant trend across `c`. Calibrated means stay near the baseline targets at every `c`: `theta` ranges 0.5024–0.5230 (true 0.5) and `xi^2/kappa` ranges 0.2444–0.2671 (true 0.245). Of the 20 parameter-by-`c` cells (5 parameters × 4 values of `c`), 19 have 95% CIs covering the truth; the single miss is `theta` at `c=5` (mean 0.5083, CI `[0.5008, 0.5158]`, t=2.18), close to the one-in-twenty false-rejection rate expected across 20 intervals. Dispersion shrinks as `c` rises (per-path SD of `alpha`: 1.44 at `c=0.5`, 1.02 at `c=1`, 0.54 at `c=2`, 0.38 at `c=5`), because faster mean reversion gives more effective independent variation in `V` over the fixed 2000-day span.

## 4. Jump robustness: RLT versus RV and BV

Design: paper parameters, `T=4000`, `R=64`, seed `20240401` for base paths; compound Poisson jumps with intensity `lambda=1/day` injected uniformly into intraday increments, with separate jump seeds (`20240402`, `20240403`). Symmetric jumps are `N(0, 0.5^2)` (`E[J^2]=0.25`); asymmetric jumps are 80% `-Exp(scale=0.4)` and 20% `+Exp(scale=0.25)` (`E[J]=-0.27`, `E[J^2]=0.281`). No truncation threshold is used by the RLT; RV is the sum of squared increments and BV uses the adjacent-absolute-product estimator with `0.5*pi` scaling, all annualised by dividing by `T` days. Source: `jumps_summary.csv`, `jumps_lambda.csv`, `jump_robustness.png`.

**Table 5 — Relative bias (%) versus no-jump truth.**

| Estimator | No jumps | Symmetric jumps | Asymmetric jumps |
|---|---:|---:|---:|
| `theta_hat` | −0.54% | **+0.31%** | **+0.31%** |
| `xi^2/kappa_hat` | −2.70% | **+1.93%** | **+1.93%** |
| `alpha_hat` | +4.75% | +0.67% | +0.67% |
| `beta_hat` | +6.07% | +1.02% | +1.03% |
| stationary variance | −2.55% | +2.92% | +2.91% |
| RV rate | −0.56% | **+49.55%** | **+56.03%** |
| BV rate | −0.81% | **+5.62%** | **+5.17%** |

The RV bias matches the theoretical jump contribution `lambda*E[J^2]/theta`: `0.25/0.5 = +50%` and `0.281/0.5 = +56.2%`. BV removes most of the jump variance but retains a finite-grid bias of +5.2–5.6% (`t` = 4.5–4.9) at `n=400`. By contrast, all RLT parameter biases under jumps are small and statistically insignificant: `theta` +0.31% (t=0.28), `xi^2/kappa` +1.93% (t=0.88), stationary variance +2.92% (t=1.00). Across frequencies, RLT bias under jumps lies between `−0.85e-3` and `+1.46e-3` with all `|t| <= 0.59`; the no-jump diffusion cases in this experiment happen to have positive small biases (`+1.10e-3` to `+2.21e-3`, all `|t| <= 0.59`). The contrast is therefore clear: with one jump per day, RLT calibration is essentially unaffected at this sample size, while RV is unusable as a variance estimate and BV still carries a measurable finite-sample contamination.

## 5. Misspecification and residual-based specification testing

Design: paper parameters with `rho=-0.7`, `T=2000`, `R=64`; two alternative stationary variance laws, each with HAC sandwich inference and the `J` test from the 4-point RLT grid. Sources: `misspecification_summary.csv`, `specification_residuals.csv`, `misspecification_estimates.csv`, `specification_residuals.png`.

Alternative (a): two-state regime-switching CIR, low regime `(kappa, theta, xi)=(0.05, 0.15, 0.06)` (`alpha=4.17, beta=27.8`) and high regime `(0.05, 1.20, 0.15)` (`alpha=5.33, beta=4.44`), symmetric daily transition probabilities `p01=p10=0.01`, seed `20240501`. Alternative (b): lognormal SV with `d log V = 0.05(log_mean - log V)dt + 1.2*sqrt(2*0.05)dB`, `log_mean = log(0.5) - 0.5*1.2^2 = -1.4131` (so `E[V]=0.5`, but `E[V^2]=1.056`), Euler leverage-coupled price increments, seed `20240502`.

**Table 6 — J-test rejection and fit summary.**

| DGP | J reject @5% | J reject @1% | Median J (mean) | Median p | Mean fit RMSE | Mean `theta_hat` | Mean `xi^2/kappa_hat` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regime-switching CIR | **82.8%** (53/64) | 54.7% | 9.87 (12.53) | 0.0072 | 0.00141 | 0.715 (SD 0.142) | 1.130 (SD 0.238) |
| Lognormal SV | **95.3%** (61/64) | 90.6% | 19.66 (20.53) | 5.4e-5 | 0.00293 | 0.459 (SD 0.086) | 1.212 (SD 0.270) |

For the regime-switching DGP the 50/50 mixture-of-Gammas Laplace transform gives an *approximate* population reference; fitted on the same grid it has `alpha=0.779, beta=1.092, theta=0.714`, RMSE 0.00153. Empirical path-level means (`alpha 1.309, beta 1.855, theta 0.715, xi^2/kappa 1.130`) fluctuate widely (SD of `alpha` 0.335, `beta` 0.440) because `p=0.01` implies only about 20 regime switches over 2000 days and individual paths can spend long stretches in one regime. For lognormal SV, the Gauss–Hermite population transform gives a Gamma pseudo-true `alpha=0.781, beta=1.777, theta=0.439` with fit RMSE 0.00294; empirical means `alpha=0.771, beta=1.732, theta=0.459, xi^2/kappa=1.212` agree within roughly 1–2.5 MC SEs.

**Table 7 — Mean Gamma-fit residuals `Lambda_hat - L(u; alpha_hat, beta_hat)` (×1000).** Parentheses are 95% MC CIs; "reference" is the population alternative transform minus its Gamma projection.

| `u` | Regime empirical residual | Regime reference | Lognormal empirical residual | Lognormal reference |
|---:|---:|---:|---:|---:|
| 0.50 | +0.954 [+0.569, +1.339] | +1.910 | −3.772 [−4.071, −3.472] | −3.851 |
| 1.25 | −1.190 [−1.508, −0.872] | −2.239 | +2.432 [+2.170, +2.694] | +2.333 |
| 2.50 | +0.024 [−0.284, +0.333] | +0.039 | +2.615 [+2.444, +2.785] | +2.708 |
| 3.75 | +0.556 [+0.170, +0.941] | +0.831 | −2.650 [−2.859, −2.442] | −2.632 |

The residual sign pattern is as predicted by the alternatives. For lognormal SV the empirical residuals match the theoretical residuals almost exactly (within `0.0001` at every frequency), and `J` rejects in 61/64 paths even though the Gamma LT reproduces the four population RLT values to RMSE 0.0029 — the over-identifying residual is small relative to the transform level but large relative to sampling noise at `T=2000`. For regime switching the empirical residuals are roughly half the mixture reference but retain the same sign pattern and are individually significant; `J` rejects in 53/64 paths, so the test has useful but imperfect power against this persistent two-regime alternative at this span.

## 6. Exact CIR versus Euler–Maruyama discretisation

Design (auxiliary): `kappa=0.05, theta=0.5, xi=0.12` (stationary variance 0.072), 4000 paths, 120 daily steps after 60-day burn-in, `Delta in {0.25, 0.5, 1, 2, 4}`, seed `20240601`; exact CIR vs full-truncation Euler. Source: `euler_discretisation.csv`.

| `Delta` | `kappa*Delta` | Exact empirical variance (bias) | Euler empirical variance (bias) | Euler theoretical bias |
|---:|---:|---:|---:|---:|
| 0.25 | 0.0125 | 0.07210 (+0.14%) | 0.06978 (−3.08%) | +0.63% |
| 0.50 | 0.0250 | 0.07455 (+3.54%) | 0.07126 (−1.02%) | +1.27% |
| 1.00 | 0.0500 | 0.07059 (−1.96%) | 0.07308 (+1.50%) | +2.56% |
| 2.00 | 0.1000 | 0.07171 (−0.41%) | 0.07700 (+6.95%) | +5.26% |
| 4.00 | 0.2000 | 0.07150 (−0.69%) | 0.08033 (+11.57%) | +11.11% |

Exact-path variance fluctuations of ±2–3.5% are MC noise (only 240,000 strongly autocorrelated observations per `Delta`). Euler's empirical bias rises with `Delta` and tracks the theoretical inflation `theta*xi^2/(2*kappa - kappa^2*Delta)`, reaching +11.6% at `Delta=4` (theory +11.1%), while the exact sampler has no systematic drift in stationary variance.

## Caveats and limitations

1. **`kappa` and `xi` are not separately identified.** The stationary RLT depends only on `alpha=2*kappa*theta/xi^2` and `beta=2*kappa/xi^2`, so only `theta=alpha/beta`, `xi^2/kappa=2/beta` and the stationary variance `alpha/beta^2` are identified. The invariance experiment confirms that `(c*kappa, theta, sqrt(c)*xi)` leaves both the RLT and these quantities unchanged. Recovering `kappa` and `xi` separately requires additional information such as conditional autocorrelation or derivative/option data.
2. **Finite-sample span and persistence.** Path-level dispersion at `T=2000` is roughly `sqrt(2)` times that at `T=4000`; at `c=0.5` (`kappa=0.01`, half-life 69 days) the fixed 2000-day span yields only about 29 half-lives and the SD of `alpha_hat` is 3.8 times its `c=5` value. Baseline HAC coverage for `theta` is 82.8% (not 95%), and J size is 9.4% at the 5% level with our lag choice; these are honest small-sample limitations of the 64-path, 4-point design. HAC lag selection matters: the default `min(100, max(10, T//40))` is about twice the variance half-life, and shorter rules of thumb severely over-reject in earlier diagnostics.
3. **Finite-grid/leverage effects.** At `n=400`, baseline mean RLT biases are negative at all frequencies (about −0.4% to −2.2% of `L(u)`), each within about two MC SE and with opposite-signed, equally small values in the independent jump-experiment diffusion draw, so the bias sign is not robust at 64 paths. The pooled empirical covariance kernel, estimated from 51.2M increments, lies above `F` on 9 of 10 pairs (by up to 0.0060). Paired convergence RMSE follows the leading square-root law with slopes 0.43–0.50 (R^2 > 0.987, mean empirical/theory ratios 0.95–1.00); the largest deviations from the leading-order law occur at very coarse grids. No theoretical Edgeworth bias correction is claimed because none was verified.
4. **Jump design scope.** The jump study uses finite-activity compound Poisson jumps with intensity 1/day and moderate jump sizes, and no threshold tuning. RLT is robust in this design; results need not carry over unchanged to infinite-activity or much higher-intensity jumps, nor to coarser intraday grids where jump effects on the RLT are larger.
5. **Misspecification references are approximate in one case.** The regime-switching reference is a naive 50/50 Gamma mixture; because `V` carries across persistent regime changes, the true stationary marginal is only approximately that mixture. The empirical residual magnitude is about half the mixture reference, although the rejection conclusion is robust (82.8%). Lognormal SV is a strong stress test (Gamma pseudo-true fit on the 4-point grid is already close, RMSE 0.0029, yet J rejects 95.3%); its price increments use a leverage-coupled Euler scheme with exact log-OU variance, not an exact Heston-type joint law.
6. **Price-increment discretisation.** Variance transitions are exact, but log-price increments use the leverage-matched standardised CIR innovation with `sqrt(V_i*Delta)` scaling (weak order one in `Delta`). The Euler table quantifies the CIR variance discretisation bias that exact sampling avoids; it does not separately quantify price-increment discretisation bias at `n=400`, which is left to the convergence experiment's RLT noise scaling.
7. **Monte Carlo precision.** `R=64` paths per scenario gives MC standard errors on bias of roughly 0.07 (`alpha`), 0.16 (`beta`), 0.005 (`theta`) and 0.005 (`xi^2/kappa`) at `T=4000`, and larger at `T=2000`. The five baseline parameter biases are correlated through the same paths and RLT errors and should not be treated as five independent tests. All reported conclusions rest on the seeded full run; rerunning with more paths or longer `T` would narrow MC intervals.

## Resume bullets

- Built a tested Python research codebase (`rlt_sim`, 29 passing pytest tests) implementing exact CIR/Heston Monte Carlo simulation via scaled non-central chi-square transitions, vectorized Realized Laplace Transform and RV/BV estimators, closed-form Gamma/mixture/lognormal Laplace transforms, and bounded multi-start NLS calibration; one command reproduces all tables, figures and runtime logs in roughly 4–8 minutes.
- Designed and executed six seeded Monte Carlo studies (4000-day baseline with 64 paths; 51.2M-increment convergence study; time-scale invariance across four `kappa` values; symmetric and asymmetric compound-Poisson jump stress tests; regime-switching and lognormal misspecification; exact-vs-Euler variance bias) and showed RLT `theta` bias of +0.3% under one jump per day versus +49.5% to +56.0% for realized variance and +5.2% to +5.6% for bipower variation.
- Implemented HAC sandwich inference, an over-identification J test and a null-imposed circular block bootstrap; documented empirical J size (9.4% at 5%), baseline 95% coverage for `xi^2/kappa` (92.2%) and `theta` (82.8%), convergence slopes of 0.43–0.50 against square-root theory, and J rejection rates of 82.8% (regime switching) and 95.3% (lognormal SV).
