"""Monte Carlo simulation and estimation of stochastic volatility via RLT.

Public API
----------
Simulation:  CIRParams, simulate_cir_paths, simulate_cir_euler,
             simulate_heston_paths, simulate_heston_paths_euler,
             iter_heston_batches, iter_regime_switching_batches,
             iter_lognormal_sv_batches.
RLT:         rlt_cosines, rlt_lambda, rlt_vt, rlt_daily_moments,
             gamma_laplace, gamma_mixture_laplace, lognormal_laplace,
             rlt_covariance_kernel,
             conditional_gaussian_covariance, rlt_kernel_estimate,
             intraday_noise_variance, realized_variance, bipower_variation, ...
Calibration: fit_gamma_laplace, GammaLaplaceFit, U_GRID,
             newey_west_long_run_covariance, overidentification_test,
             hac_inference, block_bootstrap_calibration.
"""

from .cir_sim import (
    CIRParams,
    HestonBatch,
    cir_transition_moments,
    iter_heston_batches,
    iter_lognormal_sv_batches,
    iter_regime_switching_batches,
    simulate_cir_euler,
    simulate_cir_paths,
    simulate_heston_paths,
    simulate_heston_paths_euler,
)
from .rlt import (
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
from .calibration import (
    U_GRID,
    GammaLaplaceFit,
    block_bootstrap_calibration,
    circular_block_indices,
    fit_gamma_laplace,
    hac_inference,
    newey_west_long_run_covariance,
    overidentification_test,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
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
    "rlt_cosines",
    "rlt_lambda",
    "rlt_vt",
    "rlt_daily_moments",
    "gamma_laplace",
    "gamma_mixture_laplace",
    "lognormal_laplace",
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
    "U_GRID",
    "GammaLaplaceFit",
    "fit_gamma_laplace",
    "newey_west_long_run_covariance",
    "overidentification_test",
    "hac_inference",
    "block_bootstrap_calibration",
    "circular_block_indices",
]
