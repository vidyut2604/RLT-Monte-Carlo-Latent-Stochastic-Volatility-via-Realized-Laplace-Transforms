"""Run all Monte Carlo experiments and generate tables and figures.

Usage
-----
    python scripts/run_all.py                # full seeded run (~4-6 minutes)
    python scripts/run_all.py --quick        # small smoke-test configuration

Outputs
-------
    outputs/tables/*.csv, *.json
    outputs/figures/*.png
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rlt_sim.experiments import (  # noqa: E402
    SEEDS,
    RuntimeLogger,
    _save_json,
    experiment_baseline,
    experiment_convergence,
    experiment_euler_discretisation,
    experiment_invariance,
    experiment_jumps,
    experiment_misspecification,
)
from rlt_sim.plotting import (  # noqa: E402
    plot_convergence,
    plot_invariance,
    plot_jumps,
    plot_specification,
    plot_transform_fit,
)


def run_all(output_dir: Path, quick: bool = False) -> dict:
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    logger = RuntimeLogger()

    if quick:
        cfg_baseline = dict(n_paths=8, n_days=500, chunk_days=25, n_boot=50)
        cfg_convergence = dict(n_paths=16, n_days=300, chunk_days=25)
        cfg_invariance = dict(n_paths_per_c=8, n_days=300, chunk_days=25)
        cfg_jumps = dict(n_paths=8, n_days=500, chunk_days=25)
        cfg_misspec = dict(n_paths=8, n_days=500, chunk_days=25)
        cfg_euler = dict(n_paths=500, n_steps=60, burn_in=30)
    else:
        cfg_baseline = {}
        cfg_convergence = {}
        cfg_invariance = {}
        cfg_jumps = {}
        cfg_misspec = {}
        cfg_euler = {}

    # 1. Baseline CIR calibration ------------------------------------------------
    baseline = experiment_baseline(tables_dir, logger, **cfg_baseline)
    t0 = time.perf_counter()
    plot_transform_fit(baseline, figures_dir / "transform_fit.png")
    logger.record("figures", "transform_fit.png", time.perf_counter() - t0)

    # 2. Convergence, sqrt(Delta_n) law and kernel -------------------------------
    convergence = experiment_convergence(tables_dir, logger, **cfg_convergence)
    t0 = time.perf_counter()
    plot_convergence(convergence, figures_dir / "sqrt_delta_convergence.png")
    logger.record("figures", "sqrt_delta_convergence.png", time.perf_counter() - t0)

    # 3. Invariance --------------------------------------------------------------
    invariance = experiment_invariance(tables_dir, logger, **cfg_invariance)
    t0 = time.perf_counter()
    plot_invariance(invariance, figures_dir / "invariance.png")
    logger.record("figures", "invariance.png", time.perf_counter() - t0)

    # 4. Jumps -------------------------------------------------------------------
    jumps = experiment_jumps(tables_dir, logger, **cfg_jumps)
    t0 = time.perf_counter()
    plot_jumps(jumps, figures_dir / "jump_robustness.png")
    logger.record("figures", "jump_robustness.png", time.perf_counter() - t0)

    # 5. Misspecification --------------------------------------------------------
    misspec = experiment_misspecification(tables_dir, logger, **cfg_misspec)
    t0 = time.perf_counter()
    plot_specification(misspec, figures_dir / "specification_residuals.png")
    logger.record("figures", "specification_residuals.png", time.perf_counter() - t0)

    # 6. Euler discretisation table ---------------------------------------------
    euler = experiment_euler_discretisation(tables_dir, logger, **cfg_euler)

    total_runtime = logger.total()
    logger.record("run_all", "total", total_runtime, "quick mode" if quick else "full run")
    logger.save(tables_dir / "runtime_log.csv")

    # Manifest with key observed numbers used in REPORT.md ----------------------
    jump_keys = [
        "theta",
        "xi2_over_kappa",
        "alpha",
        "beta",
        "realized_variance_rate",
        "bipower_variation_rate",
    ]
    jump_sel = jumps["summary"][jumps["summary"]["parameter"].isin(jump_keys)]
    misspec_cols = [
        "dgp", "n_paths", "n_days", "j_reject_5pct", "j_reject_1pct",
        "j_stat_median", "j_pvalue_median", "mean_alpha_hat", "mean_beta_hat",
        "mean_theta_hat", "mean_xi2_over_kappa_hat", "mean_rmse_fit",
        "rms_mean_residual", "reference_rmse_fit",
    ]
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "total_runtime_seconds": total_runtime,
        "seed_offset": 0,
        "seeds": SEEDS,
        "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "tables": sorted(p.name for p in tables_dir.glob("*") if p.is_file()),
        "figures": sorted(p.name for p in figures_dir.glob("*.png")),
        "key_results": {
            "baseline_fit_mean": baseline["fit_mean"].to_dict(),
            "baseline_summary": baseline["summary"].to_dict(orient="records"),
            "baseline_lambda": baseline["lambda_stats"].to_dict(orient="records"),
            "baseline_inference": baseline["inference"],
            "baseline_bootstrap": baseline["bootstrap"],
            "convergence_slopes": convergence["slopes"].to_dict(orient="records"),
            "kernel_summary": convergence["kernel_summary"],
            "invariance_trends": invariance["trends"].to_dict(orient="records"),
            "invariance_summary": invariance["summary"].to_dict(orient="records"),
            "jumps_summary": jump_sel.to_dict(orient="records"),
            "jumps_lambda": jumps["lambda_table"].to_dict(orient="records"),
            "misspecification_summary": misspec["summary"][misspec_cols].to_dict(orient="records"),
            "specification_residuals": misspec["residuals"].to_dict(orient="records"),
            "euler_discretisation": euler["table"].to_dict(orient="records"),
            "runtime": logger.table().to_dict(orient="records"),
        },
    }
    _save_json(tables_dir / "run_manifest.json", manifest)

    print("\nRun complete.")
    print(f"  quick mode        : {quick}")
    print(f"  total runtime     : {total_runtime:.1f} s")
    print(f"  tables directory  : {tables_dir}")
    print(f"  figures directory : {figures_dir}")
    print("  baseline fit (mean RLT): "
          f"alpha={baseline['fit_mean'].alpha:.3f}, beta={baseline['fit_mean'].beta:.3f}, "
          f"theta={baseline['fit_mean'].theta:.3f}, xi2/kappa={baseline['fit_mean'].xi2_over_kappa:.3f}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs",
        help="directory for tables/ and figures/ (default: <repo>/outputs)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="run a small smoke-test configuration (not for reported results)",
    )
    args = parser.parse_args()
    run_all(args.output_dir, quick=args.quick)


if __name__ == "__main__":
    main()
