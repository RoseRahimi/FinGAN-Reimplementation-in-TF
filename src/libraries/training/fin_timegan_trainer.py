"""
fin_timegan_trainer.py

Training utilities for the FinGAN translated in TensorFlow.
The PyTorch code bugs has been fixed.

"""

from pathlib import Path
import random
import os
from tqdm import tqdm
import numpy as np
import pandas as pd
import tensorflow as tf
from models.utils import combine_vectors
from models import Discriminator, Generator
from utils.evaluation_fintimegan import Evaluation2

from .plots import (
    save_combo_plots,
    save_corr_heatmap,
    save_grad_norm_plots,
    save_intraday_overnight_plots,
    save_overlay_plots,
)

EPS = 1e-8
N_REF = 100

LOSS_SPECS = [
    {"name": "PnL MSE STD", "slug": "PnLMSESTD", "config": {"pnl": True, "mse": True, "std": True}},
    {"name": "PnL", "slug": "PnL", "config": {"pnl": True}},
    {"name": "PnL MSE", "slug": "PnLMSE", "config": {"pnl": True, "mse": True}},
    {"name": "PnL MSE SR", "slug": "PnLMSESR", "config": {"pnl": True, "mse": True, "sr": True}},
    {"name": "PnL SR", "slug": "PnLSR", "config": {"pnl": True, "sr": True}},
    {"name": "PnL STD", "slug": "PnLSTD", "config": {"pnl": True, "std": True}},
    {"name": "SR", "slug": "SR", "config": {"sr": True}},
    {"name": "SR MSE", "slug": "SRMSE", "config": {"sr": True, "mse": True}},
    {"name": "MSE", "slug": "MSE", "config": {"mse": True}},
    {"name": "BCE", "slug": "BCE", "config": {"bce": True}},

]


def set_all_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except AttributeError:
        # Older TF versions do not expose this API; TF_DETERMINISTIC_OPS
        # alone provides the same guarantees there.
        pass


def format_float(value, digits=6):
    return f"{float(value):.{digits}f}"


def print_stage(title, width=72):
    print(f"\n{'=' * width}")
    print(title)
    print(f"{'=' * width}")


def print_kv_rows(rows, key_width=18):
    for key, value in rows:
        print(f"  {key:<{key_width}} : {value}")

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Weights and optimizer helpers
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def snapshot_model_weights(generator, discriminator):
    """Capture the current weights of all trainable model components."""
    return {
        "generator": generator.get_weights(),
        "discriminator": discriminator.get_weights(),
    }


def restore_model_weights(generator, discriminator, weights):
    """Restore a weight snapshot captured with snapshot_model_weights()."""
    generator.set_weights(weights["generator"])
    discriminator.set_weights(weights["discriminator"])


def build_optimizer_slots(optimizer, variables):
    if variables:
        optimizer.build(variables)


def create_optimizers(generator, discriminator, lr):
    """Create fresh RMSProp optimizers for adversarial fine-tuning."""
    gen_opt = tf.keras.optimizers.RMSprop(
        learning_rate=lr,
        rho=0.99,
        epsilon=1e-8,
    )
    disc_opt = tf.keras.optimizers.RMSprop(
        learning_rate=lr,
        rho=0.99,
        epsilon=1e-8,
    )
    build_optimizer_slots(gen_opt, generator.trainable_variables)
    build_optimizer_slots(disc_opt, discriminator.trainable_variables)
    return gen_opt, disc_opt


def save_model_weights(paths, ticker, seed, generator, discriminator, combo_slug):
    models_dir = Path(paths["models"])

    prefix = f"{ticker}_seed_{seed}_{combo_slug}"
    generator.save_weights(models_dir / f"{prefix}_generator.weights.h5")
    discriminator.save_weights(models_dir / f"{prefix}_discriminator.weights.h5")


#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Model construction
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def warmup_models(generator, discriminator, sample_batch, l, noise_dim):
    """Run one forward pass through every model so variables are created early."""
    # Vuletic convention: window is packed into the feature axis (B, 1, l)
    condition = tf.transpose(sample_batch[:, :l, :], perm=[0, 2, 1])
    real_return = tf.transpose(sample_batch[:, l:l+1, :], perm=[0, 2, 1])
    noise = tf.random.normal(shape=(condition.shape[0], noise_dim), dtype=tf.float32)

    fake = generator(noise, condition, training=False)
    discriminator(combine_vectors(condition, fake, axis=-1), training=False)
    discriminator(combine_vectors(condition, real_return, axis=-1), training=False)


def build_models(hidden_dim, noise_dim, ref_mean, ref_std):
    generator = Generator(
        noise_dim=noise_dim,
        hidden_dim=hidden_dim,
        output_dim=1,
        mean=ref_mean,
        std=ref_std,
    )
    discriminator = Discriminator(
        hidden_dim=hidden_dim,
        mean=ref_mean,
        std=ref_std,
    )
    return generator, discriminator


def ref_stats(train_x, n_ref=N_REF):
    ref_batch = train_x[:n_ref]
    ref_mean = float(tf.reduce_mean(ref_batch).numpy())
    ref_std = float(tf.math.reduce_std(ref_batch).numpy())
    return ref_mean, ref_std


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Data set and mini batch shuffling
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def make_dataset(data, batch_size, seed):
    n = int(data.shape[0]) if data.shape[0] is not None else 1
    return (
        tf.data.Dataset.from_tensor_slices(data)
        .shuffle(max(n, 1), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Loss Combo Helpers
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def nested_grad_norm(grads):
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(tf.norm(grad).numpy()) ** 2
            total = total ** 0.5
    return total


def SR_grad_norm(grads):
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(tf.norm(grad).numpy()) ** 2
    return total ** 0.5


def financial_pnl(x_fake, real_return, tanh_coeff):
    """Return the differentiable PnL objective used in generator training."""
    ft = tf.squeeze(x_fake, axis=-1)
    rl = tf.squeeze(real_return, axis=-1)
    sign_approx = tf.tanh(tanh_coeff * ft)
    PnLs= sign_approx * rl
    return tf.reduce_mean(PnLs)


def financial_mse(x_fake, real_return):
    """Return the pointwise MSE between generated and real next returns."""
    ft = tf.squeeze(x_fake, axis=-1)
    rl = tf.squeeze(real_return, axis=-1)
    batch_size = tf.cast(tf.shape(ft)[0], tf.float32)
    return tf.reduce_mean(tf.norm(ft - rl) ** 2) / batch_size


def financial_sr(x_fake, real_return, tanh_coeff):
    """Return the differentiable Sharpe-ratio objective."""
    ft = tf.squeeze(x_fake, axis=-1)
    rl = tf.squeeze(real_return, axis=-1)
    sign_approx = tf.tanh(tanh_coeff * ft)
    pnl = sign_approx * rl
    return tf.reduce_mean(pnl) / tf.math.reduce_std(pnl)


def financial_std(x_fake, real_return, tanh_coeff):
    """Return the standard deviation of the differentiable PnL series."""
    ft = tf.squeeze(x_fake, axis=-1)
    rl = tf.squeeze(real_return, axis=-1)
    sign_approx = tf.tanh(tanh_coeff * ft)
    return tf.math.reduce_std(sign_approx * rl)


#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Gradient Norm Matching
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def gradient_check(ticker, generator, discriminator, train_x, params, paths=None):
    """Calibrate alpha / beta / gamma / delta by comparing the BCE generator gradient
    norm against PnL / MSE / SR / STD generator gradient norms over `ngrad` epochs."""
    n_epochs = params["ngrad"]
    batch_size = params["batch_size"]
    z_dim = params["noise_dim"]
    l = params["l"]
    pred = params["pred"]
    tanh_coeff = tf.constant(params["tanh_coeff"], dtype=tf.float32)
    seed = params.get("seed", 42)
    jit_compile = bool(params.get("jit_compile", True))
    diter = max(int(params.get("diter", 1)), 1)

    if n_epochs <= 0:
        return {"alpha": 1.0, "beta": 1.0, "gamma": 1.0, "delta": 1.0}

    criterion = tf.keras.losses.BinaryCrossentropy()
    disc_opt = tf.keras.optimizers.RMSprop(
        learning_rate=params["lr"], rho=0.99, epsilon=1e-8,
    )
    gen_opt = tf.keras.optimizers.RMSprop(
        learning_rate=params["lr"], rho=0.99, epsilon=1e-8,
    )
    build_optimizer_slots(disc_opt, discriminator.trainable_variables)
    build_optimizer_slots(gen_opt, generator.trainable_variables)

    @tf.function(reduce_retracing=True, jit_compile=jit_compile)
    def disc_step(condition, real, noise):
        with tf.GradientTape() as disc_tape:
            fake = generator(noise, condition, training=True)
            fake_and_condition = combine_vectors(condition, fake, axis=-1)
            real_and_condition = combine_vectors(condition, real, axis=-1)
            disc_fake_pred = discriminator(tf.stop_gradient(fake_and_condition), training=True)
            disc_real_pred = discriminator(real_and_condition, training=True)
            disc_fake_loss = criterion(tf.zeros_like(disc_fake_pred), disc_fake_pred)
            disc_real_loss = criterion(tf.ones_like(disc_real_pred), disc_real_pred)
            disc_loss = (disc_fake_loss + disc_real_loss) / 2.0
        disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        disc_opt.apply_gradients(zip(disc_grads, discriminator.trainable_variables))
        return disc_grads

    @tf.function(reduce_retracing=True, jit_compile=jit_compile)
    def compute_generator_grads(kind, noise, condition, real):
        with tf.GradientTape() as tape:
            fake = generator(noise, condition, training=True)
            if kind == "bce":
                fake_and_condition = combine_vectors(condition, fake, axis=-1)
                disc_fake_pred = discriminator(fake_and_condition, training=False)
                loss = criterion(y_true=tf.ones_like(disc_fake_pred), y_pred=disc_fake_pred)
            elif kind == "pnl":
                loss = financial_pnl(fake, real, tanh_coeff)
            elif kind == "mse":
                loss = financial_mse(fake, real)
            elif kind == "sr":
                loss = financial_sr(fake, real, tanh_coeff)
            elif kind == "std":
                loss = financial_std(fake, real, tanh_coeff)
            else:
                raise ValueError(f"Unknown gradient-check kind: {kind}")
        grads = tape.gradient(loss, generator.trainable_variables)
        if kind == "bce":
            gen_opt.apply_gradients(zip(grads, generator.trainable_variables))
        return grads

    print_stage("GradientCheck | Calibrating alpha / beta / gamma / delta")
    print_kv_rows([
        ("ticker", ticker),
        ("epochs", n_epochs),
        ("batch size", batch_size),
        ("noise dim", z_dim),
    ])

    dataset = make_dataset(train_x, batch_size, seed)
    bce_norms = []
    pnl_norms = []
    mse_norms = []
    sr_norms = []
    std_norms = []

    for epoch in tqdm(range(n_epochs)):
        for batch in dataset:
            # Vuletic convention: pack window into feature axis → (batch, 1, l) / (batch, 1, pred)
            condition = tf.transpose(batch[:, :l, :], perm=[0, 2, 1])
            real = tf.transpose(batch[:, l:l+pred, :], perm=[0, 2, 1])

            for _ in range(diter):
                disc_noise = tf.random.normal(shape=(condition.shape[0], z_dim), dtype=tf.float32)
                disc_step(condition, real, disc_noise)

            noise = tf.random.normal(shape=(condition.shape[0], z_dim), dtype=tf.float32)
            sr_norms.append(SR_grad_norm(compute_generator_grads("sr", noise, condition, real)))
            pnl_norms.append(nested_grad_norm(compute_generator_grads("pnl", noise, condition, real)))
            mse_norms.append(nested_grad_norm(compute_generator_grads("mse", noise, condition, real)))
            std_norms.append(nested_grad_norm(compute_generator_grads("std", noise, condition, real)))
            bce_norms.append(nested_grad_norm(compute_generator_grads("bce", noise, condition, real)))

        #print(f"  epoch {epoch + 1:>3}/{n_epochs:<3} | collected {len(bce_norms)} gradient batches")

    def safe_ratio(numer, denom):
        numer = np.asarray(numer, dtype=float)
        denom = np.asarray(denom, dtype=float)
        return float(np.mean(numer / np.maximum(denom, EPS)))

    alpha = safe_ratio(bce_norms, pnl_norms)
    beta = safe_ratio(bce_norms, mse_norms)
    gamma = safe_ratio(bce_norms, sr_norms)
    delta = safe_ratio(bce_norms, std_norms)

    print("\nGradientCheck complete.")
    print_kv_rows([
        ("alpha (PnL)", f"{alpha:.4f}"),
        ("beta  (MSE)", f"{beta:.4f}"),
        ("gamma (SR)", f"{gamma:.4f}"),
        ("delta (STD)", f"{delta:.4f}"),
    ])

    if params.get("plot", False) and paths is not None:
        save_grad_norm_plots(
            ticker=ticker,
            seed=seed,
            plots_dir=paths["plots"],
            bce=bce_norms,
            pnl=pnl_norms,
            mse=mse_norms,
            sr=sr_norms,
            std=std_norms,
        )

    return {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta}


#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# train combo - Algorithm 2
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def train_combo(
    combo_name,
    combo_config,
    train_x,
    generator,
    discriminator,
    gen_opt,
    disc_opt,
    params,
    coeffs,
):
    """Training loop for all of the combos"""
    batch_size = params["batch_size"]
    noise_dim = params["noise_dim"]
    n_epochs = params["n_epochs"]
    l = params["l"]
    pred = params["pred"]
    diter = max(int(params.get("diter", 1)), 1)
    tanh_coeff = tf.constant(params["tanh_coeff"], dtype=tf.float32)
    seed = params.get("seed", 42)
    jit_compile = bool(params.get("jit_compile", True))
    criterion = tf.keras.losses.BinaryCrossentropy()

    @tf.function(reduce_retracing=True, jit_compile=jit_compile)
    def disc_step(condition, real_return, noise):
        with tf.GradientTape() as disc_tape:
            fake = generator(noise, condition, training=True)
            fake_and_condition = combine_vectors(condition, fake, axis=-1)
            real_and_condition = combine_vectors(condition, real_return, axis=-1)
            disc_fake_pred = discriminator(tf.stop_gradient(fake_and_condition), training=True)
            disc_real_pred = discriminator(real_and_condition, training=True)
            disc_fake_loss = criterion(y_true=tf.zeros_like(disc_fake_pred), y_pred=disc_fake_pred)
            disc_real_loss = criterion(y_true=tf.ones_like(disc_real_pred), y_pred=disc_real_pred)
            disc_loss = (disc_fake_loss + disc_real_loss) / 2.0
        disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        disc_opt.apply_gradients(zip(disc_grads, discriminator.trainable_variables))
        return disc_loss, disc_real_pred, disc_fake_pred

    @tf.function(reduce_retracing=True, jit_compile=jit_compile)
    def gen_step(condition, real_return, noise):
        with tf.GradientTape() as tape:
            # bce is the base for all loss combinations
            x_fake = generator(noise, condition, training=True)
            fake_and_condition = combine_vectors(condition, x_fake, axis=-1)
            disc_fake_pred = discriminator(fake_and_condition, training=False)
            loss = criterion(tf.ones_like(disc_fake_pred), disc_fake_pred)

            if combo_config.get("pnl"):
                loss -= coeffs["alpha"] * financial_pnl(x_fake, real_return, tanh_coeff)
            if combo_config.get("mse"):
                loss += coeffs["beta"] * financial_mse(x_fake, real_return)
            if combo_config.get("sr"):
                loss -= coeffs["gamma"] * financial_sr(x_fake, real_return, tanh_coeff)
            if combo_config.get("std"):
                loss += coeffs["delta"] * financial_std(x_fake, real_return, tanh_coeff)

        grads = tape.gradient(loss, generator.trainable_variables)
        gen_opt.apply_gradients(zip(grads, generator.trainable_variables))
        return loss

    dataset = make_dataset(train_x, batch_size, seed)
    history = {"disc_loss": [], "gen_loss": [], "disc_real": [], "disc_fake": []}

    print_stage(f"Phase 3 | {combo_name}")

    for epoch in tqdm(range(n_epochs)):
        epoch_disc = []
        epoch_gen = []
        epoch_real = []
        epoch_fake = []

        for batch in dataset:
            # Vuletic convention: pack window into feature axis → (batch, 1, l) / (batch, 1, pred)
            condition = tf.transpose(batch[:, :l, :], perm=[0, 2, 1])
            real_return = tf.transpose(batch[:, l:l+pred, :], perm=[0, 2, 1])

            for _ in range(diter):
                noise_d = tf.random.normal(shape=(condition.shape[0], noise_dim), dtype=tf.float32)
                disc_loss, disc_real, disc_fake = disc_step(condition, real_return, noise_d)

            noise_g = tf.random.normal((condition.shape[0], noise_dim), dtype=tf.float32)
            gen_loss = gen_step(condition, real_return, noise_g)

            epoch_disc.append(float(disc_loss.numpy()))
            epoch_gen.append(float(gen_loss.numpy()))
            epoch_real.append(float(tf.reduce_mean(disc_real).numpy()))
            epoch_fake.append(float(tf.reduce_mean(disc_fake).numpy()))

        history["disc_loss"].append(float(np.mean(epoch_disc)) if epoch_disc else 0.0)
        history["gen_loss"].append(float(np.mean(epoch_gen)) if epoch_gen else 0.0)
        history["disc_real"].append(float(np.mean(epoch_real)) if epoch_real else 0.0)
        history["disc_fake"].append(float(np.mean(epoch_fake)) if epoch_fake else 0.0)

    return history

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Run the pipeline for different seeds
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def run_seed_pipeline(
    ticker,
    train_x,
    val_x,
    test_x,
    dates_dt,
    paths,
    params,
):
    seed = params.get("seed", 42)
    tf.keras.backend.clear_session()
    set_all_seeds(seed)

    ref_mean, ref_std = ref_stats(train_x, N_REF)
    generator, discriminator = build_models(
        hidden_dim=params["hidden_dim"],
        noise_dim=params["noise_dim"],
        ref_mean=ref_mean,
        ref_std=ref_std,
    )

    warmup_models(generator, discriminator, train_x[:1], params["l"], params["noise_dim"])

    print_stage(f"Seed {seed} | Data Snapshot")
    print_kv_rows([
        ("train", train_x.shape),
        ("val", val_x.shape),
        ("test", test_x.shape),
        ("ref mean", format_float(ref_mean, 8)),
        ("ref std", format_float(ref_std, 8)),
    ])


    coeffs = gradient_check(
        ticker=ticker,
        generator=generator,
        discriminator=discriminator,
        train_x=train_x,
        params=params,
        paths=paths,
    )

    baseline_weights = snapshot_model_weights(
        generator,
        discriminator,
    )

    results = []
    pnl_rows = []
    overlay_rows = []
    overlay_reals = np.array([], dtype=float)
    overlay_rl = 0.0

    print_stage(f"Seed {seed} | Independent Combo Execution")
    print_kv_rows([
        ("alpha", f"{coeffs['alpha']:.4f}"),
        ("beta", f"{coeffs['beta']:.4f}"),
        ("gamma", f"{coeffs['gamma']:.4f}"),
        ("delta", f"{coeffs['delta']:.4f}"),
        ("combos", len(LOSS_SPECS)),
    ])


    for idx, spec in enumerate(LOSS_SPECS, start=1):
        print(f"\n[{idx:02d}/{len(LOSS_SPECS):02d}] {spec['name']}")

        restore_model_weights(
            generator,
            discriminator,
            baseline_weights,
        )

        gen_opt, disc_opt = create_optimizers(
            generator,
            discriminator,
            params["lr"],
        )

        history = train_combo(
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

        results_df, pnl, pnl_even, pnl_odd, means_gen, reals_test, distcheck_test, rl_test = Evaluation2(
            ticker=ticker,
            freq=2,
            generator=generator,
            test_data=test_x,
            val_data=val_x,
            h=1,
            l=params["l"],
            pred=params["pred"],
            hid_d=params["hidden_dim"],
            hid_g=params["hidden_dim"],
            z_dim=params["noise_dim"],
            lrg=params["lr"],
            lrd=params["lr"],
            n_epochs=params["n_epochs"],
            losstype=spec["name"],
            sr_val=0,
            plotsloc=str(paths["plots"]),
            f_name=f"{ticker}_seed_{seed}_{spec['slug']}",
            plot=params.get("plot", False),
            seed=seed,
            n_samples=params.get("eval_samples", 1000),
        )

        results_df["seed"] = seed
        results.append(results_df)
        pnl_rows.append(np.asarray(pnl, dtype=float))

        overlay_rows.append({
            "name": spec["name"],
            "pnl": np.asarray(pnl, dtype=float),
            "pnl_even": np.asarray(pnl_even, dtype=float),
            "pnl_odd": np.asarray(pnl_odd, dtype=float),
            "means_gen": np.asarray(means_gen, dtype=float),
            "distcheck": np.asarray(distcheck_test, dtype=float),
        })
        overlay_reals = np.asarray(reals_test, dtype=float)
        overlay_rl = float(rl_test)

        pd.DataFrame({"PnL_wd": np.asarray(pnl, dtype=float)}).to_csv(
            Path(paths["pnls"]) / f"{ticker}_seed_{seed}_{spec['slug']}.csv",
            index=False,
        )
        save_model_weights(paths, ticker, seed, generator, discriminator, spec["slug"])

        if params.get("plot", False):
            save_combo_plots(
                ticker=ticker,
                seed=seed,
                combo_slug=spec["slug"],
                combo_name=spec["name"],
                history=history,
                evaluation_outputs={
                    "pnl": pnl,
                    "pnl_even": pnl_even,
                    "pnl_odd": pnl_odd,
                    "means_gen": means_gen,
                    "reals_test": reals_test,
                    "distcheck": distcheck_test,
                    "rl_test": rl_test,
                },
                dates_dt=dates_dt,
                paths=paths,
            )

    results_df = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    if params.get("plot", False):
        save_overlay_plots(
            overlay_rows=overlay_rows,
            reals_test=overlay_reals,
            rl_test=overlay_rl,
            dates_dt=dates_dt,
            paths=paths,
            ticker=ticker,
            seed=seed,
        )
        save_intraday_overnight_plots(
            overlay_rows=overlay_rows,
            dates_dt=dates_dt,
            paths=paths,
            ticker=ticker,
            seed=seed,
        )


    corr_df = pd.DataFrame()
    if len(pnl_rows) >= 2:
        corr_matrix = np.corrcoef(np.asarray(pnl_rows, dtype=float))
        corr_df = pd.DataFrame(
            corr_matrix,
            index=[spec["name"] for spec in LOSS_SPECS],
            columns=[spec["name"] for spec in LOSS_SPECS],
        )
        corr_df.to_csv(Path(paths["results"]) / f"{ticker}_seed_{seed}_combo_corr.csv")
        if params.get("plot", False):
            save_corr_heatmap(
                corr_df,
                Path(paths["plots"]) / f"{ticker}_seed_{seed}_combo_corr.png",
                f"{ticker} | Seed {seed} Combo PnL Correlation",
            )

    return {
        "results_df": results_df,
        "corr_df": corr_df,
        "coeffs": coeffs,
    }
