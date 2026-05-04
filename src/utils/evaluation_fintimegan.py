"""
evaluation_fintimegan.py

Evaluation helpers for the conditional FinGAN pipeline.
"""

import numpy as np
import pandas as pd
import tensorflow as tf


# Constants
ANNUALIZATION = 252
PNL_SCALE = 10000.0
COLLAPSE_THRESHOLD = 2e-4
# Number of shuffle draws used for the bootstrap null distribution in the
# LSTM-Fin eval. eval_split (TimeGAN) currently does a single shuffle for
# speed; bump this if you want a tighter null on that side too.
N_SHUFFLES = 200



# Sampling
def generate_samples(generator, condition, noise_dim, n_samples):
    n = tf.shape(condition)[0]

    # Repeat each condition n_samples times along the batch axis so every
    # noise draw has its own condition row.
    tiled_condition = tf.repeat(condition, repeats=n_samples, axis=0)
    noise = tf.random.normal(
        tf.stack([n * n_samples, tf.constant(noise_dim, dtype=n.dtype)])
    )
    fake = generator(noise=noise, condition=tiled_condition, training=False)
    fake = tf.reshape(fake, tf.stack([n, tf.constant(n_samples, dtype=n.dtype)]))
    return fake.numpy()



# Metrics
def safe_corr(x, y):
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def scaled_sr(arr):
    arr = np.asarray(arr, dtype=float)
    std = np.std(arr)
    sr1 = np.mean(arr) / std
    return float(np.sqrt(ANNUALIZATION) * sr1) if std > 1e-8 else 0.0


def directional_hit_rate(signal, real):
    signal = np.sign(np.asarray(signal, dtype=float))
    real = np.sign(np.asarray(real, dtype=float))
    return float(np.mean(signal == real)) if len(real) else 0.0


def paired_stats(pnl):
    pnl = np.asarray(pnl, dtype=float)

    if len(pnl) == 0:
        return {
            "pnl_mean": 0.0,
            "pnl_std": 0.0,
            "sr_scaled": 0.0,
            "c2o_sr": 0.0,
            "o2c_sr": 0.0,
            "pnl_wd": np.array([], dtype=float),
            "pnl_even": np.array([], dtype=float),
            "pnl_odd": np.array([], dtype=float),
        }

    n_pairs = len(pnl) // 2

    if n_pairs == 0:
        pnl_even = pnl.copy()
        pnl_odd = np.array([], dtype=float)
        pnl_wd = pnl.copy()
    else:
        pnl_even = pnl[0:2 * n_pairs:2]
        pnl_odd = pnl[1:2 * n_pairs:2]
        pnl_wd = pnl_even + pnl_odd

    pnl_mean = float(np.mean(pnl_wd)) if len(pnl_wd) else 0.0
    pnl_std = float(np.std(pnl_wd)) if len(pnl_wd) else 0.0

    # Vuletic flips the c2o/o2c labels based on ntest parity:
    #   ntest even → c2o = even,  o2c = odd
    #   ntest odd  → c2o = odd,   o2c = even
    if len(pnl) % 2 == 0:
        c2o_sr = scaled_sr(pnl_even)
        o2c_sr = scaled_sr(pnl_odd)
    else:
        c2o_sr = scaled_sr(pnl_odd)
        o2c_sr = scaled_sr(pnl_even)

    return {
        "pnl_mean": pnl_mean,
        "pnl_std": pnl_std,
        "sr_scaled": scaled_sr(pnl_wd),
        "c2o_sr": c2o_sr,
        "o2c_sr": o2c_sr,
        "pnl_wd": pnl_wd,
        "pnl_even": pnl_even,
        "pnl_odd": pnl_odd,
    }



# Evaluation per split
def eval_split(generator, data, l, noise_dim, n_samples, seed):
    data = tf.cast(data, tf.float32)

    # Vuletic convention: window packed into feature axis → (N, 1, l)
    condition = tf.transpose(data[:, :l, :], perm=[0, 2, 1])
    real = data[:, l, 0].numpy()

    samples = generate_samples( generator, condition, noise_dim, n_samples)
    mean_gen = np.mean(samples, axis=1)

    rmse = float(np.sqrt(np.mean((mean_gen - real) ** 2)))
    mae = float(np.mean(np.abs(mean_gen - real)))
    corr = safe_corr(mean_gen, real)

    p_up = np.mean(samples >= 0, axis=1)
    p_dn = 1.0 - p_up
    weighted_signal = p_up - p_dn
    hard_signal = np.sign(mean_gen)

    rng = np.random.default_rng(12345)
    shuffled_signal = weighted_signal[rng.permutation(len(weighted_signal))]

    weighted_pnl = PNL_SCALE * weighted_signal * real
    hard_pnl = PNL_SCALE * hard_signal * real
    shuffled_pnl = PNL_SCALE * shuffled_signal * real
    long_only_pnl = PNL_SCALE * real
    short_only_pnl = -PNL_SCALE * real

    weighted_stats = paired_stats(weighted_pnl)
    hard_stats = paired_stats(hard_pnl)
    shuffled_stats = paired_stats(shuffled_pnl)
    long_stats = paired_stats(long_only_pnl)
    short_stats = paired_stats(short_only_pnl)

    idx = min(1, len(samples) - 1) if len(samples) else 0
    distcheck = samples[idx, :] if len(samples) else np.array([], dtype=float)
    rl_one = float(real[idx]) if len(real) else 0.0

    return {
        "rmse": rmse,
        "mae": mae,
        "corr": corr,
        "hit_rate": directional_hit_rate(weighted_signal, real),
        "hit_rate_hard": directional_hit_rate(hard_signal, real),
        "hit_rate_shuffled": directional_hit_rate(shuffled_signal, real),
        "weighted": weighted_stats,
        "hard": hard_stats,
        "shuffled": shuffled_stats,
        "long_only": long_stats,
        "short_only": short_stats,
        "pos_mn": float(np.mean(mean_gen > 0)),
        "neg_mn": float(np.mean(mean_gen < 0)),
        "narrow_1": bool(np.std(distcheck) < COLLAPSE_THRESHOLD) if len(distcheck) else False,
        "narrow_m": bool(np.std(mean_gen) < COLLAPSE_THRESHOLD) if len(mean_gen) else False,
        "mean_gen": mean_gen,
        "real": real,
        "samples": samples,
        "distcheck": distcheck,
        "rl_one": rl_one,
    }



# Result-row schema (single source of truth for both eval functions and
# the LSTM baseline)
def build_result_row(
    ticker,
    losstype,
    te,
    va,
    *,
    lrd=None,
    lrg=None,
    n_epochs=None,
    hid_g=None,
    hid_d=None,
    scope="single",
):
    """Pack an eval_split() output (or eval_split-shaped dict from the LSTM
    baseline) into the dict that becomes a row in the results CSV.

    scope="single" : full TimeGAN single-ticker schema (with the shuffled,
        hard-sign, constant-+/-1 baselines and intraday/overnight SRs).
    scope="ticker" : per-ticker subset used by the universal pipeline.
    """
    if scope == "ticker":
        return {
            "type": losstype,
            "epochs": n_epochs,
            "ticker": ticker,
            "RMSE": te["rmse"],
            "MAE": te["mae"],
            "SR_w scaled": te["weighted"]["sr_scaled"],
            "PnL_w": te["weighted"]["pnl_mean"],
            "Corr": te["corr"],
            "Hit rate": te["hit_rate"],
            "Pos mn": te["pos_mn"],
            "Neg mn": te["neg_mn"],
            "narrow dist": te["narrow_1"],
            "narrow means dist": te["narrow_m"],
            "RMSE val": va["rmse"],
            "MAE val": va["mae"],
            "SR_w scaled val": va["weighted"]["sr_scaled"],
            "PnL_w val": va["weighted"]["pnl_mean"],
            "Corr val": va["corr"],
            "Hit rate val": va["hit_rate"],
            "Pos mn val": va["pos_mn"],
            "Neg mn val": va["neg_mn"],
        }
    return {
        "lrd": lrd,
        "lrg": lrg,
        "type": losstype,
        "epochs": n_epochs,
        "ticker": ticker,
        "hid_g": hid_g,
        "hid_d": hid_d,
        "RMSE": te["rmse"],
        "MAE": te["mae"],
        "SR_w scaled": te["weighted"]["sr_scaled"],
        "SR_w hard sign": te["hard"]["sr_scaled"],
        "SR_w scaled shuffled": te["shuffled"]["sr_scaled"],
        "SR_w constant +1": te["long_only"]["sr_scaled"],
        "SR_w constant -1": te["short_only"]["sr_scaled"],
        "PnL_w": te["weighted"]["pnl_mean"],
        "Close-to-Open SR_w": te["weighted"]["c2o_sr"],
        "Open-to-Close SR_w": te["weighted"]["o2c_sr"],
        "Corr": te["corr"],
        "Hit rate": te["hit_rate"],
        "Hit rate hard sign": te["hit_rate_hard"],
        "Hit rate shuffled": te["hit_rate_shuffled"],
        "Pos mn": te["pos_mn"],
        "Neg mn": te["neg_mn"],
        "narrow dist": te["narrow_1"],
        "narrow means dist": te["narrow_m"],
        "RMSE val": va["rmse"],
        "MAE val": va["mae"],
        "PnL_w val": va["weighted"]["pnl_mean"],
        "SR_w scaled val": va["weighted"]["sr_scaled"],
        "Corr val": va["corr"],
        "Hit rate val": va["hit_rate"],
        "Pos mn val": va["pos_mn"],
        "Neg mn val": va["neg_mn"],
    }


# Main evaluation
def Evaluation2(
    ticker,
    freq,
    generator,
    test_data,
    val_data,
    h,
    l,
    pred,
    hid_d,
    hid_g,
    z_dim,
    lrg,
    lrd,
    n_epochs,
    losstype,
    sr_val,
    plotsloc,
    f_name,
    plot=False,
    seed=42,
    n_samples=1000,
):
    te = eval_split(generator, test_data, l, z_dim, n_samples, seed)
    va = eval_split(generator, val_data, l, z_dim, n_samples, seed + 1)

    results = build_result_row(
        ticker=ticker,
        losstype=losstype,
        te=te,
        va=va,
        lrd=lrd,
        lrg=lrg,
        n_epochs=n_epochs,
        hid_g=hid_g,
        hid_d=hid_d,
        scope="single",
    )

    print(f"{losstype} | test SR_w: {te['weighted']['sr_scaled']:.4f}")
    print(f"{losstype} | test Corr: {te['corr']:.4f}")
    print(f"{losstype} | val SR_w: {va['weighted']['sr_scaled']:.4f}")

    df = pd.DataFrame(results, index=[0])

    return (
        df,
        te["weighted"]["pnl_wd"],
        te["weighted"]["pnl_even"],
        te["weighted"]["pnl_odd"],
        te["mean_gen"],
        te["real"],
        te["distcheck"],
        te["rl_one"],
    )



# Universality evaluation (multiple tickers, one shared generator)
def Evaluation3(
    tickers,
    freq,
    generator,
    test,
    val,
    l,
    noise_dim,
    n_epochs,
    losstype,
    plotsloc,
    f_name,
    plot=False,
    seed=42,
    n_samples=1000,
):
    per_ticker_rows = []
    pnl_test_per_ticker = []
    pnl_val_per_ticker = []
    means_test_list = []
    means_val_list = []

    for ii, ticker in enumerate(tickers):
        te = eval_split(generator, test[ii], l, noise_dim, n_samples, seed)
        va = eval_split(generator, val[ii], l, noise_dim, n_samples, seed + 1)

        per_ticker_rows.append(build_result_row(
            ticker=ticker,
            losstype=losstype,
            te=te,
            va=va,
            n_epochs=n_epochs,
            scope="ticker",
        ))

        pnl_test_per_ticker.append(te["weighted"]["pnl_wd"])
        pnl_val_per_ticker.append(va["weighted"]["pnl_wd"])
        means_test_list.append(te["mean_gen"])
        means_val_list.append(va["mean_gen"])

        print(
            f"{ticker} | {losstype} | "
            f"test SR_w: {te['weighted']['sr_scaled']:.4f} | "
            f"val SR_w: {va['weighted']['sr_scaled']:.4f}"
        )

    results_df = pd.DataFrame(per_ticker_rows)
    PnL_test = np.sum(np.stack(pnl_test_per_ticker, axis=0), axis=0)
    PnL_val = np.sum(np.stack(pnl_val_per_ticker, axis=0), axis=0)
    means_test = np.stack(means_test_list, axis=0)
    means_val = np.stack(means_val_list, axis=0)

    return results_df, PnL_test, PnL_val, means_test, means_val
