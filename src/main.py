"""
main.py

Entry point for FinTimeGAN pipelines.

"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
tf.get_logger().setLevel("ERROR")

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from libraries.data.preprocessing import split_train_val_test, split_train_val_testraw
from libraries.training.fin_timegan_trainer import run_seed_pipeline
from libraries.training.fin_timegan_universal import run_universal_pipeline
from libraries.training.lstm_fin_trainer import run_lstm_ticker_pipeline


EXPERIMENTS = {
    "full": {
        "tickers1": [
            "AMZN", "HD", "NKE",
            "CL", "EL", "KO", "PEP",
            "APA", "OXY",
            "WFC", "GS", "BLK",
            "PFE", "HUM",
            "FDX", "GD",
            "IBM", "TER",
            "ECL", "IP",
            "DTE", "WEC",
            "XLY", "XLP", "XLE", "XLF", "XLV",
            "XLI", "XLK", "XLB", "XLU",
        ],
        "other": ["CCL", "EBAY", "TROW", "CERN"],
    },
    "xlp": {
        "tickers1": ["CL", "EL", "KO", "PEP"],
        "other": ["SYY", "TSN"],
    },
    "xlp_etf": {
        "tickers1": ["CL", "EL", "KO", "PEP", "XLP"],
        "other": ["SYY", "TSN"],
    },
}


#  shared helpers

def print_banner(title, width=76):
    print(f"\n{'=' * width}")
    print(title)
    print(f"{'=' * width}")


def print_rows(rows, key_width=18):
    for key, value in rows:
        print(f"  {key:<{key_width}} : {value}")


def make_paths(runs_dir):
    paths = {
        "root": runs_dir,
        "models": runs_dir / "models",
        "plots": runs_dir / "plots",
        "results": runs_dir / "results",
        "pnls": runs_dir / "pnl",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_run_notes(note_path, args, run_label, paths, plot_files, summary, results_all):
    """Write a human-readable snapshot of the run config and outputs."""
    note_path = Path(note_path)
    note_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"Run Timestamp : {datetime.now().isoformat(timespec='seconds')}",
        f"Run Label     : {run_label}",
        f"Model         : {args.model}",
    ]
    if args.model == "lstm":
        lines.append(f"Tickers       : {args.tickers}")
        lines.append(f"Seed          : {args.seed}")
    elif args.train_mode == "single":
        lines.append(f"Train Mode    : {args.train_mode}")
        lines.append(f"Tickers       : {args.tickers}")
        lines.append(f"Seeds         : {args.seeds}")
    else:
        lines.append(f"Train Mode    : {args.train_mode}")
        lines.append(f"Experiment    : {args.experiment}")
        lines.append(f"Seed          : {args.seed}")

    lines.extend([
        "",
        "Configuration",
        f"  l={args.l}, pred={args.pred}, tr={args.tr}, vl={args.vl}, h={args.h}",
        f"  hidden_dim={args.hidden_dim}, noise_dim={args.noise_dim}",
        f"  n_epochs={args.n_epochs}, ngrad={args.ngrad}, batch_size={args.batch_size}",
        f"  diter={args.diter}, lr={args.lr}, tanh_coeff={args.tanh_coeff}",
        f"  eval_samples={args.eval_samples}, jit_compile={args.jit_compile}",
        "",
        "Outputs",
        f"  root    = {paths['root']}",
        f"  models  = {paths['models']}",
        f"  plots   = {paths['plots']}  ({len(plot_files)} png files)",
        f"  results = {paths['results']}",
        f"  pnl     = {paths['pnls']}",
    ])

    if not results_all.empty and "type" in results_all.columns:
        combos = sorted(results_all["type"].dropna().unique().tolist())
        lines.extend([
            "",
            "Loss combinations evaluated",
            "  " + ", ".join(combos),
        ])

    if not summary.empty:
        lines.extend([
            "",
            "Summary across seeds (mean per combo)",
            summary.to_string(),
        ])

    note_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def common_params(args, ticker_label):
    return {
        "ticker": ticker_label,
        "l": args.l,
        "pred": args.pred,
        "hidden_dim": args.hidden_dim,
        "noise_dim": args.noise_dim,
        "n_epochs": args.n_epochs,
        "lr": args.lr,
        "ngrad": args.ngrad,
        "batch_size": args.batch_size,
        "tanh_coeff": args.tanh_coeff,
        "diter": args.diter,
        "plot": args.plot,
        "eval_samples": args.eval_samples,
        "jit_compile": args.jit_compile,
    }


def print_model_rows(args, extra):
    print_rows(extra + [
        ("condition length", args.l),
        ("prediction steps", args.pred),
        ("hidden dim", args.hidden_dim),
        ("noise dim", args.noise_dim),
        ("epochs", args.n_epochs),
        ("gradient check", args.ngrad),
        ("batch size", args.batch_size),
        ("lr", args.lr),
        ("tanh coeff", args.tanh_coeff),
        ("diter", args.diter),
        ("eval samples", args.eval_samples),
    ])


# single-ticker subcommand
def load_data_safe(ticker, l, pred):
    if ticker.upper().startswith("X"):
        return split_train_val_testraw(ticker, tr=0.8, vl=0.1, h=1, l=l, pred=pred)
    return split_train_val_test(ticker, tr=0.8, vl=0.1, h=1, l=l, pred=pred)


def prepare_tensors(train_data, val_data, test_data):
    train_x = tf.cast(tf.expand_dims(train_data, axis=-1), tf.float32)
    val_x = tf.cast(tf.expand_dims(val_data, axis=-1), tf.float32)
    test_x = tf.cast(tf.expand_dims(test_data, axis=-1), tf.float32)
    return train_x, val_x, test_x


def aggregate_summary(results_all):
    agg_cols = {
        "SR_w scaled": ["mean", "std"],
        "SR_w hard sign": ["mean", "std"],
        "SR_w scaled val": "mean",
        "Corr": "mean",
        "Hit rate": "mean",
        "Hit rate val": "mean",
        "SR_w scaled shuffled": "mean",
        "SR_w constant +1": "mean",
        "SR_w constant -1": "mean",
        "Hit rate shuffled": "mean",
    }
    agg_cols = {key: value for key, value in agg_cols.items() if key in results_all.columns}

    if results_all.empty or "type" not in results_all.columns:
        return pd.DataFrame()

    summary = (
        results_all.dropna(subset=["type"])
        .groupby(["ticker", "type"])
        .agg(agg_cols)
        .round(4)
    )
    summary.columns = [
        "_".join(column).rstrip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]

    if "SR_w scaled_mean" in summary.columns:
        summary = summary.sort_values("SR_w scaled_mean", ascending=False)

    return summary


def run_single(args):
    aggregate_paths = make_paths(BASE_DIR / "runs" / "fingan_multi")

    print_banner("Conditional FinGAN | multi-ticker")
    print_model_rows(args, [
        ("aggregate dir", aggregate_paths["root"]),
        ("tickers", f"{len(args.tickers)}: {args.tickers}"),
    ])
    print_rows([("seeds", args.seeds), ("plots", args.plot)])

    per_ticker_results = []

    for idx, ticker in enumerate(args.tickers, start=1):
        print_banner(f"[{idx}/{len(args.tickers)}] {ticker}")
        paths = make_paths(BASE_DIR / "runs" / ticker)

        print_banner(f"Loading Data | {ticker}")
        try:
            train_data, val_data, test_data, dates_dt = load_data_safe(ticker, args.l, args.pred)
        except Exception as exc:
            print(f"  SKIP {ticker}: data load failed ({exc})")
            continue
        train_x, val_x, test_x = prepare_tensors(train_data, val_data, test_data)

        print_rows([
            ("train shape", train_x.shape),
            ("val shape", val_x.shape),
            ("test shape", test_x.shape),
        ])

        if args.plot:
            print(f"\nPlot generation is enabled. Charts will be saved in: {paths['plots']}")
        else:
            print(f"\nPlot generation is disabled. Use --plot to save charts in: {paths['plots']}")

        all_results = []

        for seed in args.seeds:
            params = common_params(args, ticker)
            params["seed"] = seed

            seed_outputs = run_seed_pipeline(
                ticker=ticker,
                train_x=train_x,
                val_x=val_x,
                test_x=test_x,
                dates_dt=dates_dt,
                paths=paths,
                params=params,
            )
            seed_df = seed_outputs["results_df"].copy()
            seed_df["ticker"] = ticker
            seed_df["model"] = "fingan"
            seed_df.to_csv(
                paths["results"] / f"{ticker}_results_seed_{seed}.csv",
                index=False,
            )
            all_results.append(seed_df)

        results_all = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
        results_all.to_csv(paths["results"] / f"{ticker}_results_all_seeds.csv", index=False)
        results_all.to_csv(paths["results"] / f"{ticker}_results.csv", index=False)

        summary = aggregate_summary(results_all)
        summary.to_csv(paths["results"] / f"{ticker}_summary_across_seeds.csv")

        plot_files = sorted(paths["plots"].glob("*.png"))

        print_banner(f"Summary | {ticker} (Mean +/- Std Across Seeds)")
        if summary.empty:
            print("No summary rows were produced.")
        else:
            print(summary.to_string())

        print("\nSanity check: 'SR_w scaled shuffled_mean' should stay near 0.")
        print("If shuffled SR approaches real SR, the pipeline may be leaking information.")
        if args.plot:
            print(f"\nPNG plots saved: {len(plot_files)}")
            print(f"Plot folder    : {paths['plots']}")

        note_path = paths["root"] / "run_notes.txt"
        write_run_notes(note_path, args, ticker, paths, plot_files, summary, results_all)
        print(f"Run notes      : {note_path}")
        print(f"Saved outputs under: {paths['root']}")

        per_ticker_results.append(results_all)

    combined = (
        pd.concat(per_ticker_results, ignore_index=True)
        if per_ticker_results else pd.DataFrame()
    )
    combined.to_csv(aggregate_paths["results"] / "fingan_multi_results.csv", index=False)

    overall_summary = aggregate_summary(combined)
    overall_summary.to_csv(aggregate_paths["results"] / "fingan_multi_summary.csv")

    print_banner("Aggregate Summary | All Tickers")
    if overall_summary.empty:
        print("No summary rows were produced.")
    else:
        print(overall_summary.to_string())

    aggregate_plot_files = sorted(aggregate_paths["plots"].glob("*.png"))
    aggregate_note_path = (
        Path(args.notes_file) if args.notes_file
        else aggregate_paths["root"] / "run_notes.txt"
    )
    write_run_notes(
        aggregate_note_path, args, "fingan_multi",
        aggregate_paths, aggregate_plot_files, overall_summary, combined,
    )
    print(f"Run notes      : {aggregate_note_path}")
    print(f"\nSaved aggregate under: {aggregate_paths['root']}")


# multi-ticker LSTM subcommand
def run_lstm_multi(args):
    """Run the deterministic LSTM-Fin pipeline once per ticker in args.tickers,
    using a single fixed seed. Per-ticker outputs land under runs/<ticker>/;
    a combined results CSV lands under runs/lstm_multi/."""
    aggregate_paths = make_paths(BASE_DIR / "runs" / "lstm_multi")

    print_banner("LSTM-Fin | multi-ticker")
    print_model_rows(args, [
        ("aggregate dir", aggregate_paths["root"]),
        ("tickers", f"{len(args.tickers)}: {args.tickers}"),
        ("seed", args.seed),
    ])

    if args.plot:
        print(f"\nPlot generation enabled. Per-ticker charts under runs/<ticker>/plots/")
    else:
        print(f"\nPlot generation disabled. Use --plot to save charts.")

    per_ticker_results = []

    for idx, ticker in enumerate(args.tickers, start=1):
        print_banner(f"[{idx}/{len(args.tickers)}] {ticker}")
        ticker_paths = make_paths(BASE_DIR / "runs" / ticker)

        try:
            train_data, val_data, test_data, dates_dt = load_data_safe(ticker, args.l, args.pred)
        except Exception as exc:
            print(f"  SKIP {ticker}: data load failed ({exc})")
            continue

        train_x, val_x, test_x = prepare_tensors(train_data, val_data, test_data)
        print_rows([
            ("train shape", train_x.shape),
            ("val shape", val_x.shape),
            ("test shape", test_x.shape),
        ])

        params = common_params(args, ticker)
        params["seed"] = args.seed

        outputs = run_lstm_ticker_pipeline(
            ticker=ticker,
            train_x=train_x,
            val_x=val_x,
            test_x=test_x,
            dates_dt=dates_dt,
            paths=ticker_paths,
            params=params,
        )

        ticker_df = outputs["results_df"].copy()
        ticker_df["ticker"] = ticker
        ticker_df["model"] = "lstm"
        ticker_df.to_csv(
            ticker_paths["results"] / f"{ticker}_lstm_results.csv",
            index=False,
        )
        per_ticker_results.append(ticker_df)

    results_all = (
        pd.concat(per_ticker_results, ignore_index=True)
        if per_ticker_results else pd.DataFrame()
    )
    results_all.to_csv(
        aggregate_paths["results"] / "lstm_multi_results.csv",
        index=False,
    )

    summary = aggregate_summary(results_all)
    summary.to_csv(aggregate_paths["results"] / "lstm_multi_summary.csv")

    print_banner("Summary | Mean per (ticker, combo)")
    if summary.empty:
        print("No summary rows were produced.")
    else:
        print(summary.to_string())

    plot_files = sorted(aggregate_paths["plots"].glob("*.png"))
    note_path = (
        Path(args.notes_file) if args.notes_file
        else aggregate_paths["root"] / "run_notes.txt"
    )
    write_run_notes(
        note_path, args, "lstm_multi",
        aggregate_paths, plot_files, summary, results_all,
    )
    print(f"Run notes      : {note_path}")
    print(f"\nSaved aggregate under: {aggregate_paths['root']}")


# universal subcommand

def run_universal(args):
    preset = EXPERIMENTS[args.experiment]
    tickers1 = preset["tickers1"]
    other = preset["other"]
    paths = make_paths(BASE_DIR / "runs" / f"universal_{args.experiment}_seed{args.seed}")

    print_banner(f"FinGAN universality — experiment: {args.experiment}")
    print_model_rows(args, [
        ("run directory", paths["root"]),
        ("training pool", f"{len(tickers1)} tickers"),
        ("unseen", f"{len(other)} tickers: {other}"),
    ])
    print_rows([("seed", args.seed), ("plot", args.plot)])

    params = common_params(args, f"universal_{args.experiment}")
    params["seed"] = args.seed
    params["tr"] = args.tr
    params["vl"] = args.vl
    params["h"] = args.h

    out = run_universal_pipeline(tickers1=tickers1, other=other, paths=paths, params=params)

    results_df = out["results_df"]
    results_df["experiment"] = args.experiment
    results_df["seed"] = args.seed
    results_df.to_csv(
        paths["results"] / f"universal_{args.experiment}_seed{args.seed}.csv",
        index=False,
    )

    print_banner(f"Winning loss combination: {out['best_combo']}")
    winner_rows = results_df[results_df["type"] == out["best_combo"]]
    display_cols = [
        c for c in ("ticker", "SR_w scaled", "SR_w scaled val",
                    "Corr", "narrow dist", "narrow means dist")
        if c in winner_rows.columns
    ]
    if display_cols:
        print(winner_rows[display_cols].to_string(index=False))

    plot_files = sorted(paths["plots"].glob("*.png"))
    summary = aggregate_summary(results_df) if not results_df.empty else pd.DataFrame()
    note_path = (
        Path(args.notes_file) if args.notes_file
        else paths["root"] / "run_notes.txt"
    )
    write_run_notes(
        note_path, args, f"universal_{args.experiment}",
        paths, plot_files, summary, results_df,
    )
    print(f"Run notes      : {note_path}")
    print(f"\nSaved outputs under: {paths['root']}")
    print("DONE")


# argparse
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Conditional FinGAN training pipeline"
    )

    parser.add_argument(
        "--model",
        choices=["fingan", "lstm"],
        default="fingan",
        help="fingan: stochastic conditional GAN (uses --train_mode and --seeds). "
             "lstm: deterministic LSTM-Fin baseline (iterates over --tickers with --seed).",
    )
    parser.add_argument(
        "--train_mode",
        choices=["single", "universal"],
        default="single",
        help="Only used when --model fingan. single: per-ticker, multiple seeds. "
             "universal: shared model over a ticker pool.",
    )
    parser.add_argument("--experiment", choices=list(EXPERIMENTS), default="xlp")
    parser.add_argument("--ticker", default=["AMZN", "HD", "NKE", "CL", "EL", "KO", "PEP", "APA", "OXY", "WFC", "GS", "BLK", "PFE", "HUM", "FDX", "GD", "IBM", "TER", "ECL", "IP", "DTE", "WEC", "SYY", "TSN", "CCL", "EBAY", "TROW", "CERN"], type=str)
    parser.add_argument(
        "--tickers",
        default=["AMZN", "HD", "NKE", "CL", "EL", "KO", "PEP", "APA", "OXY", "WFC", "GS", "BLK", "PFE", "HUM", "FDX", "GD", "IBM", "TER", "ECL", "IP", "DTE", "WEC", "SYY", "TSN", "CCL", "EBAY", "TROW", "CERN"],
        type=str,
        nargs="+",
        help="Tickers to iterate over when --model lstm.",
    )
    parser.add_argument("--l", default=10, type=int, help="Condition window length")
    parser.add_argument("--pred", default=1, type=int)
    parser.add_argument("--tr", default=0.8, type=float)
    parser.add_argument("--vl", default=0.1, type=float)
    parser.add_argument("--h", default=1, type=int)
    parser.add_argument("--hidden_dim", default=8, type=int)
    parser.add_argument("--noise_dim", default=8, type=int)
    parser.add_argument(
        "--n_epochs",
        default=100,
        type=int,
        help="Epochs per loss combination",
    )
    parser.add_argument(
        "--ngrad",
        default=25,
        type=int,
        help="Epochs of GradientCheck calibration",
    )
    parser.add_argument("--batch_size", default=100, type=int)
    parser.add_argument("--lr", default=0.0001, type=float)
    parser.add_argument("--tanh_coeff", default=100.0, type=float)
    parser.add_argument("--diter", default=1, type=int)
    parser.add_argument("--eval_samples", default=1000, type=int)
    parser.add_argument("--jit_compile", action="store_true")
    parser.add_argument(
        "--notes_file",
        default=None,
        type=str,
        help="Optional path for the run notes file. Defaults to runs/<label>/run_notes.txt.",
    )

    parser.set_defaults(plot=True)
    parser.add_argument("--plot", dest="plot", action="store_true")
    parser.add_argument("--no-plot", dest="plot", action="store_false")
    parser.add_argument("--seeds", default=[10, 20, 40,67,87], type=int, nargs="+")
    parser.add_argument("--seed", default=42, type=int, help="Seed for universal mode")

    args = parser.parse_args()

    if args.model == "lstm":
        run_lstm_multi(args)
    elif args.train_mode == "single":
        run_single(args)
    else:
        run_universal(args)
