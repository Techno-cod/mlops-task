# ── Base image ──────────────────────────────────────────────────────────────
FROM python:3.9-slim

# ── System setup ────────────────────────────────────────────────────────────
WORKDIR /app

# Install dependencies first (layer cache-friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ───────────────────────────────────────────────────────
COPY run.py       .
COPY config.yaml  .
COPY data.csv     .

# ── Default command ──────────────────────────────────────────────────────────
# Runs the pipeline with the bundled files; exits 0 on success, non-zero on failure.
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
