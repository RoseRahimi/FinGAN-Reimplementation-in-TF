"""
lstm_fin_trainer.py

LSTM-Fin baseline trainer. Mirrors run_seed_pipeline's lifecycle (one
gradient-norm calibration step, then six independent loss combos
restored from a shared baseline) but uses the deterministic LSTM_Model
from models/LSTM.py (no noise, no discriminator, no BCE term).

Note: Vuletic's original `LSTM_combos` chains the combos in place
(each one inherits the previous combo's weights + optimizer state).
That coupling is a bug — combo results become path-dependent on the
loop order. We snapshot weights after calibration and restore before
each combo so every combo is evaluated independently from the same
MSE-pretrained starting point.
"""

import random
from pathlib import Path

import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import pandas as pd
import tensorflow as tf

from models import LSTM_Model
from utils.evaluation_fintimegan import build_result_row
from utils.lstm_eval import evaluate_lstm

EPS = 1e-8


def make_dataset(data, batch_size, seed):
    n = int(data.shape[0])
    return (
        tf.data.Dataset.from_tensor_slices(data)
        .shuffle(max(n, 1), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )


def grad_l2_norm(grads):
    sq = [tf.reduce_sum(tf.square(g)) for g in grads if g is not None]
    return tf.sqrt(tf.add_n(sq)) if sq else tf.constant(0.0)


def make_grad_norm_step(gen, gen_opt, tanh_coeff_t, jit_compile):
    """Single forward pass; returns (PnL, MSE, SR, STD) grad norms and
    applies the MSE step so this loop also acts as the MSE pre-train."""
    @tf.function(reduce_retracing=True, jit_compile=jit_compile)
    def step(condition, real):
        with tf.GradientTape(persistent=True) as tape:
            ft = tf.squeeze(gen(condition, training=True), axis=[1, 2])  # (batch,)
            rl = tf.cast(real, tf.float32)
            sa = tf.math.tanh(tanh_coeff_t * ft)
            ps = sa * rl

            pnl = tf.reduce_mean(ps)
            mse = tf.reduce_mean(tf.square(ft - rl))
            ps_std = tf.math.reduce_std(ps)
            sr  = tf.reduce_mean(ps) / (ps_std + EPS)
            std = ps_std

        params = gen.trainable_variables
        g_pnl = tape.gradient(pnl, params)
        g_mse = tape.gradient(mse, params)
        g_sr  = tape.gradient(sr,  params)
        g_std = tape.gradient(std, params)
        del tape

        norms = (grad_l2_norm(g_pnl), grad_l2_norm(g_mse),
                 grad_l2_norm(g_sr),  grad_l2_norm(g_std))
        gen_opt.apply_gradients(zip(g_mse, params))
        return norms
    return step


def GradientCheckLSTM(ticker, gen, gen_opt, n_epochs, train_data, batch_size,
                      l=10, pred=1, tanh_coeff=100.0, plot=False, plots_dir=None,
                      seed=42, jit_compile=True):
    """Calibrate alpha/gamma/delta by ratio-matching MSE gradient norm to
    PnL/SR/STD norms. Doubles as the MSE pre-train; the post-calibration
    weights become the shared baseline that every combo restores from.
    """
    if n_epochs <= 0:
        return gen, gen_opt, 1.0, 0.0, 1.0, 1.0

    tanh_coeff_t = tf.constant(tanh_coeff, dtype=tf.float32)
    step = make_grad_norm_step(gen, gen_opt, tanh_coeff_t, jit_compile)

    pnl_norms, mse_norms, sr_norms, std_norms = [], [], [], []

    for epoch in tqdm(range(n_epochs), desc="GradientCheckLSTM"):
        dataset = make_dataset(train_data, batch_size, seed + epoch)
        for batch in dataset:
            # Vuletic convention: window packed into feature axis → (batch, 1, l)
            condition = tf.expand_dims(batch[:, 0:l], axis=1)
            real = batch[:, l]
            n_pnl, n_mse, n_sr, n_std = step(condition, real)
            pnl_norms.append(n_pnl)
            mse_norms.append(n_mse)
            sr_norms.append(n_sr)
            std_norms.append(n_std)

    PnL_norm = tf.stack(pnl_norms).numpy().astype(np.float32)
    MSE_norm = tf.stack(mse_norms).numpy().astype(np.float32)
    SR_norm  = tf.stack(sr_norms).numpy().astype(np.float32)
    STD_norm = tf.stack(std_norms).numpy().astype(np.float32)

    def _safe_ratio(num, den):
        mask = den > 0
        return float(np.mean(num[mask] / den[mask])) if np.any(mask) else 0.0

    alpha = _safe_ratio(MSE_norm, PnL_norm)
    beta  = 0.0  # no BCE term in LSTM-Fin
    gamma = _safe_ratio(MSE_norm, SR_norm)
    delta = _safe_ratio(MSE_norm, STD_norm)

    print("GradientCheckLSTM complete.")
    print(f"  alpha (PnL): {alpha:.4f}")
    print(f"  gamma (SR) : {gamma:.4f}")
    print(f"  delta (STD): {delta:.4f}")

    if plot and plots_dir is not None:
        plots_dir = Path(plots_dir)
        for name, arr in [("PnL", PnL_norm), ("MSE", MSE_norm),
                          ("SR",  SR_norm),  ("STD", STD_norm)]:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(np.arange(len(arr)), arr)
            ax.set_title(f"{ticker} | LSTM-Fin {name} grad norm")
            ax.set_xlabel("iteration")
            ax.set_ylabel(r"$L^2$ norm")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plots_dir / f"{ticker}_lstm_grad_norm_{name.lower()}.png", dpi=150)
            plt.close(fig)

    return gen, gen_opt, alpha, beta, gamma, delta


# Per-combo training

_LSTM_COMBOS = [
    ("PnL LSTM",     "PnL",     "PnL"),
    ("PnL STD LSTM", "PnLSTD",  "PnLSTD"),
    ("PnL SR LSTM",  "PnLSR",   "PnLSR"),
    ("STD LSTM",     "STD",     "STD"),
    ("SR LSTM",      "SR",      "SR"),
    ("MSE LSTM",     "MSE",     "MSE"),
]


def _make_train_step(gen, gen_opt, loss_kind, tanh_coeff_t,
                     alpha_t, gamma_t, delta_t, jit_compile):
    """Return a compiled train step. `loss_kind` is a Python string
    captured at trace time, so each combo compiles to its own graph."""
    @tf.function(reduce_retracing=True, jit_compile=jit_compile)
    def step(condition, real):
        with tf.GradientTape() as tape:
            ft = tf.squeeze(gen(condition, training=True), axis=[1, 2])
            rl = tf.cast(real, tf.float32)
            sa = tf.math.tanh(tanh_coeff_t * ft)
            ps = sa * rl
            mse = tf.reduce_mean(tf.square(ft - rl))
            ps_mean = tf.reduce_mean(ps)
            ps_std = tf.math.reduce_std(ps)

            if loss_kind == "MSE":
                loss = mse
            elif loss_kind == "PnL":
                loss = mse - alpha_t * ps_mean
            elif loss_kind == "PnLSTD":
                loss = mse - alpha_t * ps_mean + delta_t * ps_std
            elif loss_kind == "PnLSR":
                loss = (mse - alpha_t * ps_mean
                        - gamma_t * ps_mean / (ps_std + EPS))
            elif loss_kind == "SR":
                loss = mse - gamma_t * ps_mean / (ps_std + EPS)
            elif loss_kind == "STD":
                loss = mse + delta_t * ps_std
            else:
                raise ValueError(f"Unknown loss_kind: {loss_kind}")

        grads = tape.gradient(loss, gen.trainable_variables)
        gen_opt.apply_gradients(zip(grads, gen.trainable_variables))
        return loss
    return step


def _train_combo(combo_name, loss_kind, gen, gen_opt, train_data,
                 n_epochs, batch_size, l, tanh_coeff,
                 alpha, gamma, delta, jit_compile,
                 plot=False, plots_dir=None, ticker=None, seed=None, slug=None):
    tanh_coeff_t = tf.constant(tanh_coeff, dtype=tf.float32)
    alpha_t      = tf.constant(alpha,      dtype=tf.float32)
    gamma_t      = tf.constant(gamma,      dtype=tf.float32)
    delta_t      = tf.constant(delta,      dtype=tf.float32)

    step = _make_train_step(gen, gen_opt, loss_kind, tanh_coeff_t,
                            alpha_t, gamma_t, delta_t, jit_compile)

    history = []
    for epoch in tqdm(range(n_epochs), desc=combo_name):
        dataset = make_dataset(train_data, batch_size, (seed if seed is not None else 0) + epoch)
        epoch_losses = []
        for batch in dataset:
            # Vuletic convention: window packed into feature axis → (batch, 1, l)
            condition = tf.expand_dims(batch[:, 0:l], axis=1)
            real = batch[:, l]
            epoch_losses.append(step(condition, real))
        if epoch_losses:
            history.extend(tf.stack(epoch_losses).numpy().tolist())

    if plot and plots_dir is not None:
        plots_dir = Path(plots_dir)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(np.arange(len(history)), history)
        ax.set_title(f"{ticker} | LSTM-Fin {combo_name}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("loss")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / f"{ticker}_lstm_{slug}_loss.png", dpi=150)
        plt.close(fig)

    return gen, gen_opt


# Orchestrator

def set_lstm_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def snapshot_weights(model):
    return [v.numpy() for v in model.trainable_variables]


def restore_weights(model, snapshot):
    for v, w in zip(model.trainable_variables, snapshot):
        v.assign(w)


def run_lstm_ticker_pipeline(ticker, train_x, val_x, test_x, dates_dt, paths, params):
    """Single-ticker LSTM-Fin pipeline. The LSTM is deterministic given a
    seed, so this runs once per ticker (no seed loop). Use a multi-ticker
    orchestrator (see main.run_lstm_multi) to iterate across tickers.

    Returns:
        {"results_df": DataFrame, "corr_df": DataFrame,
         "coeffs": {"alpha", "beta", "gamma", "delta"}}
    """
    seed = params.get("seed", 42)
    tf.keras.backend.clear_session()
    set_lstm_seeds(seed)

    l           = params["l"]
    pred        = params["pred"]
    hid_g       = params["hidden_dim"]
    hid_d       = params["hidden_dim"]
    n_epochs    = params["n_epochs"]
    ngrad       = params["ngrad"]
    batch_size  = params["batch_size"]
    lrg         = params["lr"]
    lrd         = params["lr"]
    tanh_coeff  = params["tanh_coeff"]
    plot        = params.get("plot", False)
    n_samples   = params.get("eval_samples", 1000)
    jit_compile = bool(params.get("jit_compile", True))

    train_data = tf.cast(tf.squeeze(train_x, axis=-1), tf.float32)
    val_data   = tf.cast(tf.squeeze(val_x,   axis=-1), tf.float32)
    test_data  = tf.cast(tf.squeeze(test_x,  axis=-1), tf.float32)

    ref_batch = train_data[:100]
    ref_mean  = float(tf.reduce_mean(ref_batch))
    ref_std   = float(tf.math.reduce_std(ref_batch))

    gen = LSTM_Model(
        cond_dim=l,
        hidden_dim=hid_g,
        output_dim=pred,
        mean=ref_mean,
        std=ref_std,
    )
    _ = gen(tf.expand_dims(train_data[:1, 0:l], axis=1), training=False)

    gen_opt = tf.keras.optimizers.RMSprop(learning_rate=lrg, rho=0.99, epsilon=1e-8)
    gen_opt.build(gen.trainable_variables)

    gen, gen_opt, alpha, beta, gamma, delta = GradientCheckLSTM(
        ticker, gen, gen_opt, ngrad, train_data, batch_size,
        l=l, pred=pred, tanh_coeff=tanh_coeff,
        plot=plot, plots_dir=paths.get("plots") if plot else None,
        seed=seed, jit_compile=jit_compile,
    )

    baseline_weights = snapshot_weights(gen)

    print(f"\n[LSTM | {ticker}] Independent combo execution")
    print(f"  alpha={alpha:.4f}  gamma={gamma:.4f}  delta={delta:.4f}")
    print(f"  combos: {len(_LSTM_COMBOS)}")

    results = []
    pnl_rows = []

    for idx, (combo_name, combo_slug, loss_kind) in enumerate(_LSTM_COMBOS, start=1):
        print(f"\n[{idx:02d}/{len(_LSTM_COMBOS):02d}] {combo_name}")

        # Reset weights and optimizer state so each combo is independent
        # (Vuletic's original chained them — that's a bug we deliberately fix).
        restore_weights(gen, baseline_weights)
        gen_opt = tf.keras.optimizers.RMSprop(learning_rate=lrg, rho=0.99, epsilon=1e-8)
        gen_opt.build(gen.trainable_variables)

        gen, _ = _train_combo(
            combo_name, loss_kind, gen, gen_opt, train_data,
            n_epochs, batch_size, l, tanh_coeff,
            alpha, gamma, delta, jit_compile,
            plot=plot, plots_dir=paths.get("plots") if plot else None,
            ticker=ticker, seed=seed, slug=combo_slug,
        )

        te, va = evaluate_lstm(gen, test_data, val_data, l, n_samples=n_samples)

        row = build_result_row(
            ticker=ticker, losstype=combo_name, te=te, va=va,
            lrd=lrd, lrg=lrg, n_epochs=n_epochs,
            hid_g=hid_g, hid_d=hid_d, scope="single",
        )
        results.append(pd.DataFrame([row]))

        weights_path = Path(paths["models"]) / f"{ticker}_lstm_{combo_slug}.weights.h5"
        gen.save_weights(weights_path)

        pnl_wd = np.asarray(te["weighted"]["pnl_wd"], dtype=float)
        pnl_rows.append(pnl_wd)
        pd.DataFrame({"PnL_wd": pnl_wd}).to_csv(
            Path(paths["pnls"]) / f"{ticker}_lstm_{combo_slug}.csv",
            index=False,
        )

        print(f"  test SR_w: {te['weighted']['sr_scaled']:+.4f}  |  "
              f"val SR_w: {va['weighted']['sr_scaled']:+.4f}  |  "
              f"Corr: {te['corr']:+.4f}")

    results_df = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    corr_df = pd.DataFrame()
    if len(pnl_rows) >= 2:
        min_len = min(len(p) for p in pnl_rows)
        if min_len > 0:
            stacked = np.stack([p[-min_len:] for p in pnl_rows])
            corr_df = pd.DataFrame(
                np.corrcoef(stacked),
                index=[c[0] for c in _LSTM_COMBOS],
                columns=[c[0] for c in _LSTM_COMBOS],
            )
            corr_df.to_csv(
                Path(paths["results"]) / f"{ticker}_lstm_combo_corr.csv"
            )

    return {
        "results_df": results_df,
        "corr_df":    corr_df,
        "coeffs":     {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta},
    }
