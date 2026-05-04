"""
fin_timegan_universal.py

FinTimeGAN universality driver. Pools training data across multiple
tickers, runs GradientCheck + loss combos via the same helpers as the
single-ticker pipeline, and evaluates each combo on the full ticker
universe with Evaluation3.

Step 0 : load per-ticker splits, concatenate training tensors along the
         batch axis; keep val/test as lists of per-ticker tensors aligned
         to a common length so the portfolio aggregation is well-defined.
         Unseen tickers (`other`) appear only in val/test lists.
Step 1 : GradientCheck on the pool produces alpha / beta / gamma / delta.
Step 2 : loss combos run independently, each starting from the
         post-GradientCheck snapshot of generator and discriminator.
Step 3 : Evaluation3 after each combo gives per-ticker metrics and
         portfolio-level PnL_test / PnL_val.
Step 4 : winner = combo with highest portfolio val SR.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from libraries.data.preprocessing import split_train_val_test, split_train_val_testraw
from utils.evaluation_fintimegan import Evaluation3

from .fin_timegan_trainer import (
    EPS,
    LOSS_SPECS,
    build_models,
    create_optimizers,
    gradient_check,
    print_kv_rows,
    print_stage,
    ref_stats,
    restore_model_weights,
    save_model_weights,
    set_all_seeds,
    snapshot_model_weights,
    train_combo,
)
from .plots import save_corr_heatmap


def load_ticker(ticker, tr, vl, l, pred, h):
    if ticker.upper().startswith("X"):
        return split_train_val_testraw(ticker, tr=tr, vl=vl, l=l, pred=pred, h=h)
    return split_train_val_test(ticker, tr=tr, vl=vl, l=l, pred=pred, h=h)


def to_tensor(arr):
    return tf.cast(arr[:, :, np.newaxis], tf.float32)


def portfolio_sr(pnl):
    pnl = np.asarray(pnl, dtype=float)
    std = float(np.std(pnl))
    return float(np.mean(pnl) / std * np.sqrt(252)) if std > EPS else 0.0


def load_universe(tickers1, other, tr, vl, l, pred, h):
    """Load per-ticker train/val/test windows.

    Pool training windows are concatenated along the batch axis (per-ticker
    counts may differ — that's fine for a shared training set). Val/test
    arrays are aligned to the smallest per-ticker length (most recent rows
    kept) so Evaluation3 can stack them into a portfolio PnL without shape
    mismatches.
    """
    n_tr1 = len(tickers1)
    n_other = len(other)

    print_stage("Universe | Loading per-ticker splits")
    print_kv_rows([
        ("training pool", n_tr1),
        ("unseen", n_other),
    ])

    train_arrays = []
    val_arrays = []
    test_arrays = []
    dates_dt = None

    for ticker in tickers1:
        train_i, val_i, test_i, dates_i = load_ticker(ticker, tr, vl, l, pred, h)
        if dates_dt is None:
            dates_dt = dates_i
        train_arrays.append(train_i)
        val_arrays.append(val_i)
        test_arrays.append(test_i)
        print(
            f"  loaded {ticker:<6} "
            f"ntr={train_i.shape[0]}  nval={val_i.shape[0]}  ntest={test_i.shape[0]}"
        )

    for ticker in other:
        _, val_j, test_j, _ = load_ticker(ticker, tr, vl, l, pred, h)
        val_arrays.append(val_j)
        test_arrays.append(test_j)
        print(
            f"  loaded unseen {ticker:<6} "
            f"nval={val_j.shape[0]}  ntest={test_j.shape[0]}"
        )

    n_val = min(arr.shape[0] for arr in val_arrays)
    n_test = min(arr.shape[0] for arr in test_arrays)
    val_list = [to_tensor(arr[-n_val:]) for arr in val_arrays]
    test_list = [to_tensor(arr[-n_test:]) for arr in test_arrays]

    train_pool = np.concatenate(train_arrays, axis=0).astype(np.float32)
    train_x = to_tensor(train_pool)

    tickers_all = list(tickers1) + list(other)
    print_kv_rows([
        ("pool train rows", train_x.shape[0]),
        ("aligned val rows", n_val),
        ("aligned test rows", n_test),
    ])
    return train_x, val_list, test_list, tickers_all, dates_dt


def save_universe_cum_pnl(pnls_test, labels, best_idx, dates_dt, out_path):
    fig, ax = plt.subplots(figsize=(12, 6))
    n_pairs = len(pnls_test[0])
    if dates_dt is not None and len(dates_dt) >= n_pairs:
        x_axis = pd.to_datetime(dates_dt[-n_pairs:])
    else:
        x_axis = np.arange(n_pairs)

    for i, name in enumerate(labels):
        ax.plot(
            x_axis,
            np.cumsum(pnls_test[i]),
            label=name,
            alpha=0.9 if i == best_idx else 0.4,
            linewidth=2.5 if i == best_idx else 1.0,
        )
    ax.set_title("Portfolio cumulative PnL — FinTimeGAN universality")
    ax.set_xlabel("date")
    ax.set_ylabel("bpts")
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_universal_pipeline(tickers1, other, paths, params):
    """Pool training across `tickers1`, evaluate on `tickers1 + other`.

    Args:
        tickers1 : list of training-pool tickers
        other    : list of unseen tickers (val/test only)
        paths    : dict with keys root / models / plots / results / pnls
        params   : dict mirroring run_seed_pipeline's params, plus
                   optional tr / vl / h (defaults 0.8 / 0.1 / 1)

    Returns:
        dict with results_df, PnLs_test, PnLs_val, means_test, means_val,
        best_combo, best_idx, val_sharpes, corr_df, coeffs
    """
    seed = params.get("seed", 42)
    label = params.get("ticker", "universal")
    tf.keras.backend.clear_session()
    set_all_seeds(seed)

    train_x, val_list, test_list, tickers_all, dates_dt = load_universe(
        tickers1,
        other,
        tr=params.get("tr", 0.8),
        vl=params.get("vl", 0.1),
        l=params["l"],
        pred=params["pred"],
        h=params.get("h", 1),
    )

    ref_mean, ref_std = ref_stats(train_x, params["batch_size"])
    generator, discriminator = build_models(
        hidden_dim=params["hidden_dim"],
        noise_dim=params["noise_dim"],
        ref_mean=ref_mean,
        ref_std=ref_std,
    )

    print_stage(f"Seed {seed} | Universe Snapshot")
    print_kv_rows([
        ("pool train", train_x.shape),
        ("ref mean", f"{ref_mean:.8f}"),
        ("ref std", f"{ref_std:.8f}"),
        ("tickers all", len(tickers_all)),
    ])

    coeffs = gradient_check(
        ticker=label,
        generator=generator,
        discriminator=discriminator,
        train_x=train_x,
        params=params,
        paths=paths,
    )

    baseline_weights = snapshot_model_weights(generator, discriminator)

    print_stage(f"Seed {seed} | Independent Combo Execution (universality)")
    print_kv_rows([
        ("alpha", f"{coeffs['alpha']:.4f}"),
        ("beta", f"{coeffs['beta']:.4f}"),
        ("gamma", f"{coeffs['gamma']:.4f}"),
        ("delta", f"{coeffs['delta']:.4f}"),
        ("combos", len(LOSS_SPECS)),
    ])

    pnls_dir = Path(paths["pnls"])
    PnLs_test = []
    PnLs_val = []
    means_test = []
    means_val = []
    val_sharpes = []
    results = []

    for idx, spec in enumerate(LOSS_SPECS, start=1):
        print(f"\n[{idx:02d}/{len(LOSS_SPECS):02d}] {spec['name']}")

        restore_model_weights(generator, discriminator, baseline_weights)
        gen_opt, disc_opt = create_optimizers(generator, discriminator, params["lr"])

        train_combo(
            combo_name=spec["name"],
            combo_config=spec["config"],
            train_x=train_x,
            generator=generator,
            discriminator=discriminator,
            gen_opt=gen_opt,
            disc_opt=disc_opt,
            params=params,
            coeffs=coeffs,
        )
        save_model_weights(paths, label, seed, generator, discriminator, spec["slug"])

        df_combo, pnl_t, pnl_v, mn_t, mn_v = Evaluation3(
            tickers=tickers_all,
            freq="half-day",
            generator=generator,
            test=test_list,
            val=val_list,
            l=params["l"],
            noise_dim=params["noise_dim"],
            n_epochs=params["n_epochs"],
            losstype=spec["name"],
            plotsloc=str(paths["plots"]),
            f_name=f"{label}_seed_{seed}_{spec['slug']}",
            plot=params.get("plot", False),
            seed=seed,
            n_samples=params.get("eval_samples", 1000),
        )
        df_combo["seed"] = seed
        results.append(df_combo)
        PnLs_test.append(pnl_t)
        PnLs_val.append(pnl_v)
        means_test.append(mn_t)
        means_val.append(mn_v)

        port_val_sr = portfolio_sr(pnl_v)
        port_test_sr = portfolio_sr(pnl_t)
        val_sharpes.append(port_val_sr)
        print(
            f"  {spec['name']} | portfolio test SR: {port_test_sr:.4f} | "
            f"portfolio val SR: {port_val_sr:.4f}"
        )

        pd.DataFrame({"portfolio_PnL": pnl_t}).to_csv(
            pnls_dir / f"{label}_seed_{seed}_{spec['slug']}_test.csv",
            index=False,
        )
        pd.DataFrame({"portfolio_PnL": pnl_v}).to_csv(
            pnls_dir / f"{label}_seed_{seed}_{spec['slug']}_val.csv",
            index=False,
        )

    results_df = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    best_idx = int(np.argmax(val_sharpes)) if val_sharpes else 0
    best_combo = LOSS_SPECS[best_idx]["name"]
    best_test_sr = portfolio_sr(PnLs_test[best_idx]) if PnLs_test else 0.0

    print_stage("Winning combo")
    print_kv_rows([
        ("name", best_combo),
        ("portfolio val SR", f"{val_sharpes[best_idx]:.4f}"),
        ("portfolio test SR", f"{best_test_sr:.4f}"),
    ])

    labels = [spec["name"] for spec in LOSS_SPECS]
    corr_df = pd.DataFrame()
    if len(PnLs_test) >= 2:
        pnl_matrix = np.stack(PnLs_test, axis=0)
        corr_df = pd.DataFrame(
            np.corrcoef(pnl_matrix), index=labels, columns=labels,
        )
        corr_df.to_csv(
            Path(paths["results"]) / f"{label}_seed_{seed}_combo_corr.csv"
        )
        if params.get("plot", False):
            save_corr_heatmap(
                corr_df,
                Path(paths["plots"]) / f"{label}_seed_{seed}_combo_corr.png",
                f"{label} | Seed {seed} Combo PnL Correlation",
            )

    if params.get("plot", False) and PnLs_test:
        save_universe_cum_pnl(
            PnLs_test,
            labels,
            best_idx,
            dates_dt,
            Path(paths["plots"]) / f"{label}_seed_{seed}_cum_pnl.png",
        )

    return {
        "results_df": results_df,
        "PnLs_test": PnLs_test,
        "PnLs_val": PnLs_val,
        "means_test": means_test,
        "means_val": means_val,
        "best_combo": best_combo,
        "best_idx": best_idx,
        "val_sharpes": val_sharpes,
        "corr_df": corr_df,
        "coeffs": coeffs,
    }
