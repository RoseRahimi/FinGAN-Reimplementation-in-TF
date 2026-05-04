"""
lstm_eval.py

Evaluation for the LSTM-Fin baseline that emits the SAME columns as the
TimeGAN evaluation. The point forecast is wrapped as a degenerate MC
distribution (n_samples copies of the same number) so the machinery in
utils.evaluation_fintimegan — paired PnL stats, shuffled null, hit
rates, collapse flags — can be reused without duplication.
"""

import numpy as np
import tensorflow as tf

from utils.evaluation_fintimegan import (
    safe_corr,
    paired_stats,
    directional_hit_rate,
    PNL_SCALE,
    N_SHUFFLES,
    COLLAPSE_THRESHOLD,
)


def lstm_point_forecast(gen, data_2d, l):
    """Run the LSTM forward on a 2D (N, L+pred) tensor; return shape-(N,) forecast."""
    condition = tf.cast(data_2d[:, 0:l], tf.float32)
    condition = tf.expand_dims(condition, axis=1)         # (N, 1, L) — Vuletic convention
    fake = gen(condition, training=False)                 # (N, 1, output_dim)
    if fake.shape[-1] == 1:
        return tf.squeeze(fake, axis=[1, 2]).numpy()
    return fake[:, 0, 0].numpy()


def eval_from_point_forecast(mean_gen, real, n_samples=1000):
    """Mirror eval_split() using a degenerate predictive distribution.
    p_up collapses to {0, 1}, so weighted == hard for a point model, but
    every other metric (c2o/o2c SR, shuffled null, hit rates) is computed
    the same way the TimeGAN pipeline computes it."""
    mean_gen = np.asarray(mean_gen, dtype=float)
    real = np.asarray(real, dtype=float)
    samples = np.repeat(mean_gen[:, None], n_samples, axis=1)

    rmse = float(np.sqrt(np.mean((mean_gen - real) ** 2)))
    mae = float(np.mean(np.abs(mean_gen - real)))
    corr = safe_corr(mean_gen, real)

    p_up = np.mean(samples >= 0, axis=1)
    weighted_signal = p_up - (1.0 - p_up)
    hard_signal = np.sign(mean_gen)

    weighted_pnl   = PNL_SCALE * weighted_signal * real
    hard_pnl       = PNL_SCALE * hard_signal     * real
    long_only_pnl  = PNL_SCALE * real
    short_only_pnl = -PNL_SCALE * real

    weighted_stats = paired_stats(weighted_pnl)
    hard_stats     = paired_stats(hard_pnl)
    long_stats     = paired_stats(long_only_pnl)
    short_stats    = paired_stats(short_only_pnl)

    rng = np.random.default_rng(12345)
    shuffled_srs = np.empty(N_SHUFFLES, dtype=float)
    shuffled_hit_rates = np.empty(N_SHUFFLES, dtype=float)
    last_shuffled_pnl = np.array([], dtype=float)
    for i in range(N_SHUFFLES):
        shuffled_signal = weighted_signal[rng.permutation(len(weighted_signal))]
        shuffled_pnl = PNL_SCALE * shuffled_signal * real
        shuffled_srs[i] = paired_stats(shuffled_pnl)["sr_scaled"]
        shuffled_hit_rates[i] = directional_hit_rate(shuffled_signal, real)
        last_shuffled_pnl = shuffled_pnl

    shuffled_stats = paired_stats(last_shuffled_pnl)
    shuffled_stats["sr_scaled"]       = float(np.mean(shuffled_srs))
    shuffled_stats["sr_scaled_std"]   = float(np.std(shuffled_srs))
    shuffled_stats["p_value_vs_real"] = float(np.mean(shuffled_srs >= weighted_stats["sr_scaled"]))
    shuffled_hit_rate_mean = float(np.mean(shuffled_hit_rates))

    idx = min(1, len(samples) - 1) if len(samples) else 0
    distcheck = samples[idx, :] if len(samples) else np.array([], dtype=float)
    rl_one = float(real[idx]) if len(real) else 0.0

    return {
        "rmse": rmse,
        "mae": mae,
        "corr": corr,
        "hit_rate":          directional_hit_rate(weighted_signal, real),
        "hit_rate_hard":     directional_hit_rate(hard_signal,     real),
        "hit_rate_shuffled": shuffled_hit_rate_mean,
        "weighted":   weighted_stats,
        "hard":       hard_stats,
        "shuffled":   shuffled_stats,
        "long_only":  long_stats,
        "short_only": short_stats,
        "pos_mn": float(np.mean(mean_gen > 0)),
        "neg_mn": float(np.mean(mean_gen < 0)),
        "narrow_1": bool(np.std(distcheck) < COLLAPSE_THRESHOLD) if len(distcheck) else False,
        "narrow_m": bool(np.std(mean_gen)  < COLLAPSE_THRESHOLD) if len(mean_gen)  else False,
        "mean_gen":  mean_gen,
        "real":      real,
        "samples":   samples,
        "distcheck": distcheck,
        "rl_one":    rl_one,
    }


def evaluate_lstm(gen, test_data_2d, val_data_2d, l, n_samples=1000):
    """Run the LSTM forward once on test and once on val; return the two
    eval dicts in the same shape eval_split() returns. Feed straight into
    build_result_row() for a schema-matching results row."""
    real_test = tf.cast(test_data_2d[:, l], tf.float32).numpy().astype(float)
    real_val  = tf.cast(val_data_2d[:,  l], tf.float32).numpy().astype(float)
    mn_test = lstm_point_forecast(gen, test_data_2d, l)
    mn_val  = lstm_point_forecast(gen, val_data_2d,  l)
    te = eval_from_point_forecast(mn_test, real_test, n_samples)
    va = eval_from_point_forecast(mn_val,  real_val,  n_samples)
    return te, va
