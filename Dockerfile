FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=10000

WORKDIR /app

COPY pyproject.toml README.md requirements-serve.txt ./
COPY src ./src
COPY data ./data
COPY artifacts/best_model.onnx artifacts/scaler.joblib artifacts/metadata.json ./artifacts/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-serve.txt \
    && pip install --no-cache-dir -e . --no-deps

EXPOSE 10000

CMD ["sh", "-c", "uvicorn liquidity_predictor.api.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
