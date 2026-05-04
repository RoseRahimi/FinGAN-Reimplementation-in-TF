"""
plots.py

All matplotlib plotting helpers used by the FinGAN training pipeline.
Kept separate from the trainer so the training step logic stays readable.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_grad_norm_plots(ticker, seed, plots_dir, bce, pnl, mse, sr, std):
    plots_dir = Path(plots_dir)
    prefix = f"{ticker}_seed_{seed}_grad_norm"
    series = [
        ("bce", "BCE", bce),
        ("pnl", "PnL", pnl),
        ("mse", "MSE", mse),
        ("sr", "SR", sr),
        ("std", "STD", std),
    ]
    for slug, label, values in series:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(np.arange(len(values)), values)
        ax.set_title(f"{ticker} | {label} gradient norm")
        ax.set_xlabel("iteration")
        ax.set_ylabel(r"$L^2$ norm")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / f"{prefix}_{slug}.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for _slug, label, values in series:
        ax.plot(np.arange(len(values)), values, label=label, linewidth=1.0)
    ax.set_title(f"{ticker} | gradient norms")
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$L^2$ norm")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / f"{prefix}s_all.png", dpi=150)
    plt.close(fig)


def save_combo_plots(ticker, seed, combo_slug, combo_name, history, evaluation_outputs, dates_dt, paths):
    plots_dir = Path(paths["plots"])
    prefix = f"{ticker}_seed_{seed}_{combo_slug}"

    means_gen = np.asarray(evaluation_outputs["means_gen"], dtype=float)
    reals_test = np.asarray(evaluation_outputs["reals_test"], dtype=float)
    distcheck = np.asarray(evaluation_outputs["distcheck"], dtype=float)
    rl_test = float(evaluation_outputs["rl_test"])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(distcheck, bins=50, alpha=0.6, density=True, label="simulated")
    ax.axvline(rl_test, color="black", linestyle="--", linewidth=1.2, label="real")
    ax.set_title(f"{combo_name} | Sample Distribution Check")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_sample_dist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(reals_test, bins=100, alpha=0.6, density=True, label="real")
    ax.hist(means_gen, bins=100, alpha=0.5, density=True, label="generated mean")
    ax.set_title(f"{combo_name} | Mean Forecast Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_means.png", dpi=150)
    plt.close(fig)

    if len(means_gen) >= 2:
        mid = len(means_gen) // 2
        early = means_gen[:mid]
        late = means_gen[mid:]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(early, bins=80, alpha=0.55, density=True, label="generated mean (early)")
        ax.hist(late, bins=80, alpha=0.55, density=True, label="generated mean (late)")
        ax.set_title(f"{combo_name} | Mean Forecast Distribution: early vs late test")
        ax.set_xlabel("excess return")
        ax.set_ylabel("density")
        ax.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / f"{prefix}_means_split.png", dpi=150)
        plt.close(fig)


def save_overlay_plots(overlay_rows, reals_test, rl_test, dates_dt, paths, ticker, seed):
    """Overlay plots that combine every combo onto one figure."""
    if not overlay_rows:
        return

    plots_dir = Path(paths["plots"])
    prefix = f"{ticker}_seed_{seed}"

    def _x_axis(series_len):
        if dates_dt is not None and len(dates_dt) >= series_len and series_len > 0:
            return pd.to_datetime(dates_dt[-series_len:])
        return np.arange(series_len)

    fig, ax = plt.subplots(figsize=(12, 6))
    for row in overlay_rows:
        pnl = np.asarray(row["pnl"], dtype=float)
        if len(pnl) == 0:
            continue
        ax.plot(_x_axis(len(pnl)), np.cumsum(pnl), label=row["name"], linewidth=1.0)
    ax.set_title(f"Cumulative PnL {ticker}")
    ax.set_xlabel("date")
    ax.set_ylabel("bpts")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_cum_pnl_all.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for row in overlay_rows:
        dc = np.asarray(row["distcheck"], dtype=float)
        if len(dc) == 0:
            continue
        ax.hist(dc, bins=50, alpha=0.4, density=True, label=row["name"])
    ax.axvline(float(rl_test), color="k", linestyle="dashed", linewidth=1.5, label="real")
    ax.set_title(f"Simulated distribution {ticker}")
    ax.set_xlabel("excess return")
    ax.set_ylabel("density")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_sample_dist_all.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    reals_test = np.asarray(reals_test, dtype=float)
    if len(reals_test):
        ax.hist(reals_test, bins=100, alpha=0.6, density=True, label="True")
    for row in overlay_rows:
        mg = np.asarray(row["means_gen"], dtype=float)
        if len(mg) == 0:
            continue
        ax.hist(mg, bins=100, alpha=0.4, density=True, label=row["name"])
    ax.set_title(f"Simulated means {ticker}")
    ax.set_xlabel("excess return")
    ax.set_ylabel("density")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_means_all.png", dpi=150)
    plt.close(fig)


def save_intraday_overnight_plots(overlay_rows, dates_dt, paths, ticker, seed):
    """Two-panel cumulative-PnL figure: intraday (open-to-close) on top,
    overnight (close-to-open) on the bottom, one curve per loss combo on
    each panel.

    The interleaving in preprocessing is [open_t, close_t, open_{t+1}, ...],
    so after diff: even indices = open-to-close (intraday) and odd indices =
    close-to-open (overnight).
    """
    if not overlay_rows:
        return

    plots_dir = Path(paths["plots"])
    prefix = f"{ticker}_seed_{seed}"

    def _x_axis(series_len):
        if dates_dt is not None and len(dates_dt) >= series_len and series_len > 0:
            return pd.to_datetime(dates_dt[-series_len:])
        return np.arange(series_len)

    fig, (ax_intra, ax_over) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    for row in overlay_rows:
        intraday = np.asarray(row["pnl_even"], dtype=float)
        overnight = np.asarray(row["pnl_odd"], dtype=float)
        if len(intraday):
            ax_intra.plot(
                _x_axis(len(intraday)),
                np.cumsum(intraday),
                label=row["name"],
                linewidth=1.0,
            )
        if len(overnight):
            ax_over.plot(
                _x_axis(len(overnight)),
                np.cumsum(overnight),
                label=row["name"],
                linewidth=1.0,
            )

    ax_intra.set_title(f"{ticker} | Cumulative intraday PnL (open-to-close)")
    ax_intra.set_ylabel("bpts")
    ax_intra.grid(True)
    ax_intra.legend(loc="best", fontsize=8)

    ax_over.set_title(f"{ticker} | Cumulative overnight PnL (close-to-open)")
    ax_over.set_xlabel("date")
    ax_over.set_ylabel("bpts")
    ax_over.grid(True)
    ax_over.legend(loc="best", fontsize=8)

    for label in ax_over.get_xticklabels():
        label.set_rotation(45)

    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_cum_pnl_intraday_overnight.png", dpi=150)
    plt.close(fig)


def save_corr_heatmap(corr_df, out_path, title):
    if corr_df.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(corr_df.columns)))
    ax.set_yticks(np.arange(len(corr_df.index)))
    ax.set_xticklabels(corr_df.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr_df.index)
    ax.set_title(title)

    for row in range(corr_df.shape[0]):
        for col in range(corr_df.shape[1]):
            ax.text(
                col,
                row,
                f"{corr_df.iloc[row, col]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
