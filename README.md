# Liquidity Trend Predictor

[![CI](https://github.com/kaushal168/liquidity_trend_predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/kaushal168/liquidity_trend_predictor/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7)](https://liquidity-trend-predictor.onrender.com)

An **LSTM-only** multivariate time-series forecasting application for predicting daily cash and liquidity balance trajectories, directional trends (`upward` / `downward` / `stable`), and calibrated **P10–P90 liquidity risk bands** — trained with TensorFlow/Keras, exported to **ONNX Runtime** (~165 KB model, ~120–160 MB serving RAM), and served via a FastAPI REST API + zero-dependency interactive web dashboard.

---

## Dashboard Preview

![Liquidity Trend Predictor Web UI](docs/screenshots/dashboard.png)

### Synthetic Daily Liquidity Series (730 Days)

![Sample Liquidity Time Series](docs/screenshots/liquidity_sample.png)

---

## Architecture (100% LSTM-Only)

1. **Multivariate Feature Engineering (10 Causal Features):**
   * **Returns & Flow**: daily `log_return`, `flow_ratio` (`net_flow / prev_balance` or `(inflow - outflow) / prev_balance`).
   * **Momentum & Volatility**: 7-day & 14-day rolling mean returns, 7-day rolling volatility (`std`), and 14-day EMA distance `(balance - EMA_14) / EMA_14`.
   * **Cyclical Calendar Encodings**: `sin`/`cos` of `day_of_week` and `day_of_month` to capture payroll, settlement, and month-end cycles.
2. **Leakage-Free `RobustScaler` + Outlier Clipping (`[-5, 5]`):**
   * Continuous features and multi-horizon targets are scaled strictly on the training split using median/IQR (`RobustScaler`) so shock outliers do not distort normal variance.
3. **Stacked Attention-LSTM (`64 → 32`) + `LayerNormalization`:**
   * Two `tanh` LSTM layers with `LayerNormalization` + `Dropout(0.2)`, followed by additive `TemporalAttention` pooling concatenated with the final hidden state.
4. **Direct Multi-Horizon Quantile Forecasting (`P10 / P50 / P90`):**
   * Predicts cumulative log-returns directly across `H = 14` future days in a single pass (avoiding recursive error compounding), trained with a hybrid **Pinball Quantile + Huber + Soft Directional Alignment Loss**.
5. **Lightweight ONNX Serving (`onnxruntime`):**
   * `liquidity-predictor train` exports `best_model.onnx` (~165 KB) alongside `scaler.joblib` and `metadata.json`. The FastAPI service runs pure `onnxruntime` inference with **no TensorFlow runtime dependency**, keeping serving RAM around **~120–160 MB** (fits comfortably inside Render's 512 MB free tier).

---

## Benchmark Results (Verified on 730-Day Synthetic Dataset)

| Evaluation Regime | RMSE (Day +1) | MAE (Day +1) | MAPE | Accuracy (`100 - MAPE`) | Dir. Acc (Day +1) | Horizon Dir. Acc (Day +14) | P10–P90 Coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Chronological Test Split** (last 15% of 730 days) | `$25,468.05` | `$20,926.01` | `1.68%` | `98.32%` | `60.82%` | `70.10%` | `72.83%` |
| **Outlier Stress Test** (`10%` shock days, `$150k` std) | `$57,509.21` | `$31,734.51` | `2.28%` | `97.72%` | `62.84%` | — | `73.85%` |

---

## Project Structure

```text
liquidity_trend_predictor/
├── .github/workflows/ci.yml        # Ruff lint + Pytest CI on push/PR
├── artifacts/
│   ├── best_model.onnx             # Exported ONNX graph (~165 KB) for zero-TF serving
│   ├── scaler.joblib               # Fitted RobustScaler & feature config
│   └── metadata.json               # Hyperparameters & test-split metrics
├── data/
│   └── raw/sample_liquidity.csv    # 730-day synthetic liquidity sample
├── docs/screenshots/               # UI & dataset screenshots
├── src/liquidity_predictor/
│   ├── config.py                   # Validated LSTM, quantile & split hyperparameters
│   ├── cli.py                      # CLI: generate, train, predict, export-onnx
│   ├── data/
│   │   ├── generator.py            # Trend + weekly/monthly cycles + shock generator
│   │   └── preprocessing.py        # 10-feature builder, RobustScaler, direct-horizon windows
│   ├── model/
│   │   ├── lstm.py                 # Attention-LSTM, LayerNorm, MultiQuantileDirectionLoss, ONNX export
│   │   ├── evaluate.py             # RMSE, MAE, MAPE (%), Directional Acc, Band Coverage
│   │   └── predict.py              # ONNX Runtime / Keras multi-horizon P10/P50/P90 forecaster
│   ├── api/
│   │   ├── main.py                 # FastAPI app (/ , /health, /metrics, /sample, /predict, /predict-csv)
│   │   ├── schemas.py              # Pydantic v2 request/response models
│   │   ├── service.py              # Lightweight ONNX artifact loader (+ optional TF bootstrap)
│   │   └── static/index.html       # Interactive SVG dashboard with P10-P90 risk bands
│   └── utils/logger.py             # Deduplicated structured logging
├── tests/                          # Unit, ONNX parity, CLI, and FastAPI integration tests
├── Dockerfile                      # Slim ~180 MB serving image (requirements-serve.txt)
├── render.yaml                     # Free-tier Render Docker Blueprint
├── requirements-serve.txt          # Inference-only dependencies (no TensorFlow)
└── pyproject.toml                  # Package metadata, dependencies, ruff & pytest config
```

---

## Quickstart (Local)

```bash
# 1. Create virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

# Serving only (~180 MB, ONNX Runtime):
pip install -e .

# Full development (training with TensorFlow + ONNX export + tests/lint):
pip install -e ".[train,dev]"

# 2. (Optional) Generate synthetic liquidity CSV
liquidity-predictor generate --days 730 --output data/raw/sample_liquidity.csv

# 3. Train Multivariate Attention-LSTM & export ONNX -> saves artifacts/
liquidity-predictor train --data data/raw/sample_liquidity.csv --horizon 14 --epochs 60

# 4. Run CLI forecast (uses lightweight ONNX Runtime by default)
liquidity-predictor predict --data data/raw/sample_liquidity.csv --horizon 7

# 5. Start FastAPI server & Web Dashboard
uvicorn liquidity_predictor.api.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/** for the interactive dashboard or **http://127.0.0.1:8000/docs** for interactive OpenAPI/Swagger documentation.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive Web UI dashboard with P10–P90 risk bands |
| `GET` | `/health` | Service status, active `inference_backend` (`onnx`/`keras`), and lookback window |
| `GET` | `/metrics` | Saved model hyperparameters and test-split evaluation metrics |
| `GET` | `/sample?tail=60` | Returns recent sample dates and balances for quick testing |
| `POST` | `/predict` | JSON forecast: `{"balances": [...], "dates": [...], "horizon": 7}` |
| `POST` | `/predict-csv` | Multipart CSV upload (`date,balance`, optional `net_flow`/`inflow`/`outflow`) + `horizon` |

---

## Free Deployment (Render — 512 MB Free Tier)

Because production serving uses [`requirements-serve.txt`](requirements-serve.txt) + [`best_model.onnx`](artifacts/best_model.onnx) (no TensorFlow at runtime), the container runs in **~120–160 MB RAM**:

1. Push this repository to GitHub.
2. In [Render](https://render.com/), click **New → Blueprint** (or **New → Web Service** → connect your GitHub repo).
3. Render automatically reads [`render.yaml`](render.yaml) and [`Dockerfile`](Dockerfile), deploys on the **Free** plan, and monitors `/health`.

### Local Docker Run
```bash
docker build -t liquidity-trend-predictor .
docker run -p 10000:10000 liquidity-trend-predictor
```

---

## Testing & Linting

```bash
ruff check src tests
pytest
```
