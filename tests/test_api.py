"""Integration tests for FastAPI endpoints and UI serving."""

import pytest
from fastapi.testclient import TestClient

from liquidity_predictor.api.main import create_app
from liquidity_predictor.config import LiquidityConfig
from liquidity_predictor.data.generator import LiquidityDataGenerator
from liquidity_predictor.data.preprocessing import LiquidityPreprocessor, load_liquidity_csv
from liquidity_predictor.model.lstm import LiquidityLSTM


@pytest.fixture(scope="module")
def api_client_and_csv(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("api_test")
    csv_path = tmp_dir / "sample.csv"
    artifacts_dir = tmp_dir / "artifacts"
    LiquidityDataGenerator(num_days=160, seed=42).save_csv(csv_path)

    cfg = LiquidityConfig(
        lookback_window=10,
        forecast_horizon=7,
        lstm_units=(16, 8),
        epochs=2,
        batch_size=16,
        patience=2,
        artifacts_dir=artifacts_dir,
    )
    df = load_liquidity_csv(csv_path)
    prep = LiquidityPreprocessor(
        lookback_window=cfg.lookback_window,
        forecast_horizon=cfg.forecast_horizon,
    )
    splits = prep.fit_transform_splits(df, train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio)
    LiquidityLSTM(config=cfg).train(
        splits=splits,
        preprocessor=prep,
        save_dir=artifacts_dir,
        verbose=0,
    )

    app = create_app(artifacts_dir=artifacts_dir, sample_data_path=csv_path, auto_bootstrap=False)
    with TestClient(app) as client:
        yield client, csv_path


def test_ui_health_metrics_and_sample(api_client_and_csv) -> None:
    client, _ = api_client_and_csv

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Liquidity Trend Predictor" in ui_resp.text
    assert "P10–P90 Risk Band" in ui_resp.text

    health = client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["model_loaded"] is True
    assert h_json["inference_backend"] == "onnx"
    assert h_json["lookback_window"] == 10

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    m_json = metrics.json()["metrics"]
    assert "rmse" in m_json
    assert "band_coverage_pct" in m_json

    sample = client.get("/sample?tail=30")
    assert sample.status_code == 200
    s_json = sample.json()
    assert len(s_json["balances"]) == 30
    assert len(s_json["dates"]) == 30


def test_predict_and_predict_csv_endpoints(api_client_and_csv) -> None:
    client, csv_path = api_client_and_csv
    sample = client.get("/sample?tail=25").json()

    pred_resp = client.post(
        "/predict",
        json={"balances": sample["balances"], "dates": sample["dates"], "horizon": 5},
    )
    assert pred_resp.status_code == 200
    pred_json = pred_resp.json()
    assert pred_json["horizon"] == 5
    assert len(pred_json["forecast_values"]) == 5
    assert len(pred_json["lower_band"]) == 5
    assert len(pred_json["upper_band"]) == 5
    assert len(pred_json["forecast_dates"]) == 5
    for lo, mid, hi in zip(
        pred_json["lower_band"],
        pred_json["forecast_values"],
        pred_json["upper_band"],
        strict=True,
    ):
        assert lo <= mid <= hi
    assert pred_json["trend"] in {"upward", "downward", "stable"}

    bad_resp = client.post("/predict", json={"balances": [100.0, 105.0], "horizon": 5})
    assert bad_resp.status_code == 422

    csv_bytes = csv_path.read_bytes()
    csv_resp = client.post(
        "/predict-csv",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
        data={"horizon": "4"},
    )
    assert csv_resp.status_code == 200
    csv_json = csv_resp.json()
    assert csv_json["horizon"] == 4
    assert len(csv_json["forecast_dates"]) == 4
    assert len(csv_json["lower_band"]) == 4
    assert len(csv_json["upper_band"]) == 4
