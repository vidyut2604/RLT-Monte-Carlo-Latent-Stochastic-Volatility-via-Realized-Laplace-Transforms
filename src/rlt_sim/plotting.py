"""Publication-style figures for the RLT Monte Carlo experiments.

Each function takes the result dictionary returned by the corresponding
``rlt_sim.experiments.experiment_*`` function and writes one PNG figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .rlt import gamma_laplace

__all__ = [
    "apply_style",
    "plot_transform_fit",
    "plot_convergence",
    "plot_invariance",
    "plot_jumps",
    "plot_specification",
]

C_NAVY = "#1f3b73"
C_ORANGE = "#d97706"
C_GREEN = "#2a9d8f"
C_RED = "#b23a48"
C_GRAY = "#6b7280"
C_PURPLE = "#6d597a"
C_GOLD = "#c9a227"
SERIES_COLORS = [C_NAVY, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_GOLD]


def apply_style() -> None:
    """Consistent, clean Matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _finish(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_transform_fit(baseline: dict, path: Path) -> None:
    """RLT points with MC confidence intervals vs true and fitted Gamma LTs."""
    apply_style()
    stats = baseline["lambda_stats"]
    fit = baseline["fit_mean"]
    params = baseline["params"]
    n_paths = int(baseline["estimates"].shape[0])

    u_dense = np.linspace(0.0, 4.3, 500)
    true_curve = gamma_laplace(u_dense, params.alpha, params.beta)
    fit_curve = gamma_laplace(u_dense, fit.alpha, fit.beta)

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    ax.plot(u_dense, true_curve, ls="--", lw=1.8, color=C_GRAY,
            label=r"True Gamma/CIR LT $L(u)$")
    ax.plot(u_dense, fit_curve, lw=2.3, color=C_NAVY,
            label=r"Fitted LT to mean $\hat\Lambda_T(u)$")
    ax.errorbar(
        stats["u"], stats["mean_lambda"], yerr=1.96 * stats["se_mean"],
        fmt="o", ms=6.5, color=C_ORANGE, ecolor=C_ORANGE, elinewidth=1.2,
        capsize=4, zorder=5, label=r"Mean RLT (95% MC CI across paths)",
    )
    ax.set_xlim(-0.08, 4.3)
    ax.set_ylim(0.14, 1.03)
    ax.set_xlabel(r"Laplace frequency $u$")
    ax.set_ylabel(r"$\hat\Lambda_T(u)$ and $L(u)$")
    n_days = int(baseline.get("n_days", 4000))
    steps = int(baseline.get("steps_per_day", 400))
    rho = float(baseline.get("rho", -0.7))
    ax.set_title(f"Baseline CIR calibration  ($T$={n_days} days, $n$={steps}, $\\rho$={rho:g}, R={n_paths})")
    ax.legend(loc="lower left", fontsize=8.5)
    text = (
        f"True:  α={params.alpha:.3f}, β={params.beta:.3f}, θ={params.theta:.3f}, ξ²/κ={params.xi2_over_kappa:.3f}\n"
        f"Fit:   α={fit.alpha:.3f}, β={fit.beta:.3f}, θ={fit.theta:.3f}, ξ²/κ={fit.xi2_over_kappa:.3f}"
    )
    ax.text(
        0.98, 0.97, text, transform=ax.transAxes, ha="right", va="top",
        fontsize=8.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d1d5db", alpha=0.92),
    )
    _finish(fig, path)


def plot_convergence(conv: dict, path: Path) -> None:
    """(a) paired RMSE vs Delta_n and sqrt law; (b) kernel check."""
    apply_style()
    table = conv["convergence"]
    slopes = conv["slopes"].set_index("u")
    kernel = conv["kernel"]
    u_values = conv["u_grid"]
    n_fine = int(table["n_steps_per_day"].max())

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax = axes[0]
    for j, u in enumerate(u_values):
        color = SERIES_COLORS[j % len(SERIES_COLORS)]
        sub = table[(table["u"] == u) & (table["n_steps_per_day"] < n_fine)].sort_values("delta_n")
        slope = slopes.loc[u, "slope_vs_delta_excess"]
        ax.loglog(sub["delta_n"], sub["rmse_paired"], "o-", ms=4.5, lw=1.5,
                  color=color, label=f"u={u:g}  (slope {slope:.2f})")
        ax.loglog(sub["delta_n"], sub["theory_paired_rmse"], "--", lw=1.1,
                  color=color, alpha=0.85)
    ax.plot([], [], "--", color=C_GRAY, lw=1.1,
            label=r"theory $\sqrt{v_{\mathrm{intra}}(u)(\Delta_n-\Delta_f)/T}$")
    ax.set_xlabel(r"Grid spacing $\Delta_n$ (days, log scale)")
    ax.set_ylabel(r"RMSE of $\hat\Lambda_n(u)-\hat\Lambda_{\mathrm{fine}}(u)$")
    ax.set_title(r"(a) Paired error vs. $\sqrt{\Delta_n-\Delta_f}$ theory (log-log)")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(True, which="both", alpha=0.18)

    ax = axes[1]
    diag = np.isclose(kernel["u"], kernel["v"])
    ax.scatter(kernel.loc[diag, "theory_F"], kernel.loc[diag, "empirical_F"],
               s=52, color=C_NAVY, marker="o", zorder=4, label="Diagonal (u = v)")
    ax.scatter(kernel.loc[~diag, "theory_F"], kernel.loc[~diag, "empirical_F"],
               s=60, color=C_ORANGE, marker="s", zorder=4, label="Off-diagonal (u ≠ v)")
    lo = min(kernel["theory_F"].min(), kernel["empirical_F"].min())
    hi = max(kernel["theory_F"].max(), kernel["empirical_F"].max())
    pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=1.2, color=C_GRAY,
            label="45° line")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Theoretical conditional-Gaussian kernel $F(u,v)$")
    ax.set_ylabel(r"Empirical kernel $\hat F(u,v)$")
    ax.set_title("(b) Covariance kernel at the fine grid")
    ks = conv["kernel_summary"]
    ax.text(
        0.03, 0.97,
        f"RMSE = {ks['rmse']:.2e}\nmax |diff| = {ks['max_abs_diff']:.2e}",
        transform=ax.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1d5db", alpha=0.92),
    )
    ax.legend(loc="lower right", fontsize=8)
    _finish(fig, path)


def plot_invariance(inv: dict, path: Path) -> None:
    """(a) RLT bias across c; (b) calibrated parameter ratios across c."""
    apply_style()
    lam = inv["lambda_table"]
    summary = inv["summary"]
    c_values = inv["c_values"]
    u_values = inv["u_grid"]
    x = np.arange(len(c_values))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax = axes[0]
    for j, u in enumerate(u_values):
        color = SERIES_COLORS[j % len(SERIES_COLORS)]
        sub = lam[lam["u"] == u].set_index("c").loc[c_values]
        ax.errorbar(
            x, 1e3 * sub["bias"], yerr=1.96 * 1e3 * sub["se_mean"],
            marker="o", ms=5, capsize=4, lw=1.3, color=color, label=f"u={u:g}",
        )
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" for c in c_values])
    ax.set_xlabel(r"Scaling factor $c$  in  $(c\kappa,\ \theta,\ \sqrt{c}\,\xi)$")
    ax.set_ylabel(r"Mean $\hat\Lambda_T(u) - L(u)$  ($\times 10^3$)")
    ax.set_title("(a) RLT bias is unchanged by the time-scale transformation")
    ax.legend(ncol=2, loc="best")

    ax = axes[1]
    param_specs = [
        ("alpha", "α"),
        ("beta", "β"),
        ("theta", "θ"),
        ("xi2_over_kappa", r"$\xi^2/\kappa$"),
    ]
    for j, (param, label) in enumerate(param_specs):
        color = SERIES_COLORS[j % len(SERIES_COLORS)]
        ratios, errs = [], []
        for c in c_values:
            row = summary[(summary["c"] == c) & (summary["parameter"] == param)].iloc[0]
            ratios.append(row["mean_estimate"] / row["true"])
            errs.append(1.96 * row["mc_se_bias"] / row["true"])
        ax.errorbar(
            x, ratios, yerr=errs, marker="o", ms=5, capsize=4, lw=1.3,
            color=color, label=label,
        )
    ax.axhline(1.0, color="#111827", lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:g}" for c in c_values])
    ax.set_xlabel(r"Scaling factor $c$  in  $(c\kappa,\ \theta,\ \sqrt{c}\,\xi)$")
    ax.set_ylabel("Mean estimate / true value")
    ax.set_title("(b) Identified quantities (α, β, θ, ξ²/κ) are invariant")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    _finish(fig, path)


def plot_jumps(jumps: dict, path: Path) -> None:
    """(a) Relative bias of parameters and RV/BV; (b) RLT bias by u."""
    apply_style()
    summary = jumps["summary"]
    lambda_table = jumps["lambda_table"]
    u_values = jumps["u_grid"]
    scenarios = ["diffusion", "symmetric", "asymmetric"]
    scenario_labels = {
        "diffusion": "No jumps",
        "symmetric": "Symmetric jumps",
        "asymmetric": "Asymmetric jumps",
    }
    scenario_colors = {
        "diffusion": C_NAVY,
        "symmetric": C_ORANGE,
        "asymmetric": C_RED,
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax = axes[0]
    metric_specs = [
        ("theta", r"$\hat\theta$"),
        ("xi2_over_kappa", r"$\widehat{\xi^2/\kappa}$"),
        ("realized_variance_rate", "RV rate"),
        ("bipower_variation_rate", "BV rate"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.25
    for i, scenario in enumerate(scenarios):
        vals = []
        for param, _ in metric_specs:
            row = summary[(summary["scenario"] == scenario) & (summary["parameter"] == param)]
            vals.append(float(row["rel_bias_pct"].iloc[0]))
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset, vals, width=width, color=scenario_colors[scenario],
            label=scenario_labels[scenario], edgecolor="white", linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            va = "bottom" if val >= 0 else "top"
            y_pos = val + (1.2 if val >= 0 else -1.2)
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:+.1f}",
                    ha="center", va=va, fontsize=6.8, color="#111827")
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_specs])
    ax.set_ylabel("Relative bias vs true value (%)")
    ax.set_title("(a) Calibration and variance-rate bias under jumps")
    ax.legend(loc="best")

    ax = axes[1]
    for scenario in scenarios:
        sub = lambda_table[lambda_table["scenario"] == scenario].sort_values("u")
        x_u = np.arange(len(u_values))
        ax.errorbar(
            x_u, 1e3 * sub["bias"], yerr=1.96 * 1e3 * sub["se_mean"],
            marker="o", ms=5, capsize=4, lw=1.4, color=scenario_colors[scenario],
            label=scenario_labels[scenario],
        )
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_xticks(np.arange(len(u_values)))
    ax.set_xticklabels([f"{u:g}" for u in u_values])
    ax.set_xlabel(r"Laplace frequency $u$")
    ax.set_ylabel(r"Mean $\hat\Lambda_T(u) - L(u)$  ($\times 10^3$)")
    ax.set_title("(b) RLT bias under jumps (95% MC CI)")
    ax.legend(loc="best")
    _finish(fig, path)


def plot_specification(misspec: dict, path: Path) -> None:
    """Mean residual from Gamma fits with theory references for two DGPs."""
    apply_style()
    summary = misspec["summary"]
    residuals = misspec["residuals"]
    specs = [
        ("regime_switching", "(a) Regime-switching CIR (non-Gamma mixture)"),
        ("lognormal_sv", "(b) Lognormal SV (heavy right tail)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for ax, (dgp, title) in zip(axes, specs):
        sub = residuals[residuals["dgp"] == dgp].sort_values("u")
        x = np.arange(len(sub))
        width = 0.36
        ax.bar(
            x - width / 2, 1e3 * sub["mean_residual"], width=width,
            yerr=1e3 * 1.96 * sub["se_residual"], capsize=4,
            color=C_NAVY, edgecolor="white", linewidth=0.5,
            label="Empirical mean residual (95% CI)",
        )
        ax.plot(
            x + width / 2, 1e3 * sub["reference_residual"], "D", ms=6.5,
            color=C_ORANGE, label="Theoretical residual (alt. LT − Gamma fit)",
        )
        ax.axhline(0.0, color="#111827", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{u:g}" for u in sub["u"]])
        ax.set_xlabel(r"Laplace frequency $u$")
        ax.set_ylabel(r"$\hat\Lambda_T(u)-L(u;\hat\alpha,\hat\beta)$  ($\times 10^3$)")
        ax.set_title(title)
        row = summary[summary["dgp"] == dgp].iloc[0]
        ax.text(
            0.02, 0.97,
            f"J reject @5%: {row['j_reject_5pct']:.0%}\nmedian p: {row['j_pvalue_median']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1d5db", alpha=0.92),
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False,
        bbox_to_anchor=(0.5, 0.0), fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.075, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)
