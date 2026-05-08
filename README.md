# MLOps Batch Job — Rolling-Mean Signal Pipeline

A minimal, production-style batch pipeline that loads OHLCV market data,
computes a rolling-mean signal on the `close` price, and emits structured
metrics with full observability logging.

---

## Repository Layout

```
mlops-task/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # 10,000-row OHLCV dataset
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output — successful run
├── run.log           # Sample log   — successful run
└── README.md
```

---

## Local Run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Execute

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to **stdout** and also written to
`metrics.json`.  Detailed logs are written to `run.log`.

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml` at build time
- Runs the pipeline on startup
- Prints `metrics.json` to stdout
- Exits `0` on success, non-zero on failure

### Inspect outputs inside the container

```bash
# Override the entrypoint to get a shell
docker run --rm -it --entrypoint bash mlops-task
# Then inside: cat metrics.json / cat run.log
```

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                          |
|-----------|---------|--------------------------------------|
| `seed`    | int     | NumPy random seed (reproducibility)  |
| `window`  | int     | Rolling-mean window size (rows)      |
| `version` | string  | Pipeline version tag                 |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Processing Logic

1. **Config validation** — checks required keys and types; sets `numpy.random.seed`.
2. **Dataset validation** — guards against missing file, empty file, invalid CSV,
   missing `close` column.
3. **Rolling mean** — `pandas.Series.rolling(window, min_periods=window).mean()`.
   The first `window − 1` rows are `NaN` and are **excluded** from signal
   computation (no look-ahead, no fill).
4. **Signal** — `signal = 1 if close > rolling_mean else 0`.
5. **Metrics** — `signal_rate = mean(signal)` over valid rows; `latency_ms` = wall
   clock from process start to metrics-write.

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.5038,
  "latency_ms": 38,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['open', 'high']"
}
```

---

## Reproducibility

All runs with the same `config.yaml` and `data.csv` produce identical outputs.
The `seed` in the config sets `numpy.random.seed` before any computation,
ensuring deterministic results.

---

## Dependencies

| Package   | Version  | Purpose               |
|-----------|----------|-----------------------|
| numpy     | 1.26.4   | Seed + array ops      |
| pandas    | 2.2.2    | CSV I/O, rolling mean |
| PyYAML    | 6.0.1    | Config parsing        |
