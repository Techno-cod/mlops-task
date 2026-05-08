"""
MLOps Batch Job: Rolling-mean signal pipeline on OHLCV data.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling-mean signal pipeline."
    )
    parser.add_argument("--input",    required=True, help="Path to input CSV file.")
    parser.add_argument("--config",   required=True, help="Path to YAML config file.")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON.")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log output.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure root logger to write to both a file and stdout."""
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler (stdout)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open() as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping (key: value pairs).")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(f"Config 'version' must be a non-empty string, got: {cfg['version']!r}")

    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV contains no data rows.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {list(df.columns)}"
        )

    # Ensure 'close' is numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    n_nan = df["close"].isna().sum()
    if n_nan == len(df):
        raise ValueError("Column 'close' contains no valid numeric values.")
    if n_nan > 0:
        # Warn but proceed; NaN rows will be excluded from signal computation
        pass

    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(close: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling mean with min_periods=window so the first (window-1) rows
    are NaN. Those rows are intentionally excluded from signal computation to
    avoid look-ahead bias artefacts.
    """
    return close.rolling(window=window, min_periods=window).mean()


def compute_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    signal = 1  if close > rolling_mean
    signal = 0  otherwise  (including NaN rolling-mean rows)
    Rows where rolling_mean is NaN are assigned signal = NaN (excluded from rate).
    """
    signal = pd.Series(np.nan, index=close.index)
    valid = rolling_mean.notna()
    signal[valid] = (close[valid] > rolling_mean[valid]).astype(int)
    return signal


# ---------------------------------------------------------------------------
# Metrics output
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict) -> None:
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    # Bootstrap logging before anything else
    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("MLOps batch job started")
    logger.info("  input  : %s", args.input)
    logger.info("  config : %s", args.config)
    logger.info("  output : %s", args.output)
    logger.info("  log    : %s", args.log_file)
    logger.info("=" * 60)

    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 1 – Load & validate config
    # ------------------------------------------------------------------
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        logger.error("Config validation failed: %s", exc)
        write_metrics(args.output, {
            "version": "unknown",
            "status": "error",
            "error_message": str(exc),
        })
        return 1

    seed    = cfg["seed"]
    window  = cfg["window"]
    version = cfg["version"]

    logger.info("Config loaded — seed=%d  window=%d  version=%s", seed, window, version)
    np.random.seed(seed)
    logger.info("Random seed set to %d", seed)

    # ------------------------------------------------------------------
    # Step 2 – Load & validate dataset
    # ------------------------------------------------------------------
    try:
        df = load_dataset(args.input)
    except Exception as exc:
        logger.error("Dataset validation failed: %s", exc)
        write_metrics(args.output, {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        })
        return 1

    n_rows_raw = len(df)
    logger.info("Dataset loaded — %d rows, columns: %s", n_rows_raw, list(df.columns))

    n_nan_close = df["close"].isna().sum()
    if n_nan_close:
        logger.warning("'close' column has %d NaN value(s); those rows skipped in metrics.", n_nan_close)

    # ------------------------------------------------------------------
    # Step 3 – Rolling mean
    # ------------------------------------------------------------------
    logger.info("Computing rolling mean (window=%d) on 'close' …", window)
    df["rolling_mean"] = compute_rolling_mean(df["close"], window)
    n_warm_up = window - 1
    logger.info(
        "Rolling mean computed — first %d row(s) are NaN (warm-up); "
        "%d rows have valid rolling mean.",
        n_warm_up, df["rolling_mean"].notna().sum(),
    )

    # ------------------------------------------------------------------
    # Step 4 – Signal
    # ------------------------------------------------------------------
    logger.info("Generating binary signal (close > rolling_mean) …")
    df["signal"] = compute_signal(df["close"], df["rolling_mean"])

    valid_signals = df["signal"].dropna()
    n_signal_rows = len(valid_signals)
    signal_rate   = float(valid_signals.mean()) if n_signal_rows else 0.0
    logger.info(
        "Signal generated — valid rows: %d  signal_rate: %.6f",
        n_signal_rows, signal_rate,
    )

    # ------------------------------------------------------------------
    # Step 5 – Metrics & timing
    # ------------------------------------------------------------------
    t_end      = time.perf_counter()
    latency_ms = round((t_end - t_start) * 1000)

    metrics = {
        "version":        version,
        "rows_processed": n_rows_raw,
        "metric":         "signal_rate",
        "value":          round(signal_rate, 4),
        "latency_ms":     latency_ms,
        "seed":           seed,
        "status":         "success",
    }

    write_metrics(args.output, metrics)

    logger.info("-" * 60)
    logger.info("Metrics summary:")
    for k, v in metrics.items():
        logger.info("  %-20s %s", k, v)
    logger.info("-" * 60)
    logger.info("Metrics written to: %s", args.output)
    logger.info("Job completed successfully in %d ms", latency_ms)
    logger.info("=" * 60)

    # Print final JSON to stdout (required by Docker spec)
    print(json.dumps(metrics, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
