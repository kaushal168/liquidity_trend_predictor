"""End-to-end smoke tests for Multivariate Direct-Horizon Attention-LSTM & CLI."""

import json

import pytest

from liquidity_predictor.cli import main as cli_main
from liquidity_predictor.config import LiquidityConfig
from liquidity_predictor.data.generator import LiquidityDataGenerator
from liquidity_predictor.data.preprocessing import LiquidityPreprocessor, load_liquidity_csv
from liquidity_predictor.model.lstm import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    ONNX_FILENAME,
    SCALER_FILENAME,
    LiquidityLSTM,
)
from liquidity_predictor.model.predict import LiquidityPredictor


def test_end_to_end_attention_lstm_train_save_and_predict(tmp_path) -> None:
    csv_path = tmp_path / "liquidity.csv"
    artifacts_dir = tmp_path / "artifacts"

    LiquidityDataGenerator(num_days=160, initial_balance=1_000_000.0, seed=42).save_csv(csv_path)
    df = load_liquidity_csv(csv_path)

    cfg = LiquidityConfig(
        lookback_window=10,
        forecast_horizon=5,
        lstm_units=(16, 8),
        dropout_rate=0.1,
        epochs=2,
        batch_size=16,
        patience=2,
        artifacts_dir=artifacts_dir,
    )
    preprocessor = LiquidityPreprocessor(
        lookback_window=cfg.lookback_window,
        forecast_horizon=cfg.forecast_horizon,
    )
    splits = preprocessor.fit_transform_splits(
        df,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
    )

    lstm = LiquidityLSTM(config=cfg)
    result = lstm.train(splits=splits, preprocessor=preprocessor, save_dir=artifacts_dir, verbose=0)

    assert (artifacts_dir / MODEL_FILENAME).exists()
    assert (artifacts_dir / ONNX_FILENAME).exists()
    assert (artifacts_dir / SCALER_FILENAME).exists()
    assert (artifacts_dir / METADATA_FILENAME).exists()
    assert "rmse" in result["test_metrics"]
    assert "horizon_directional_accuracy_pct" in result["test_metrics"]
    assert "band_coverage_pct" in result["test_metrics"]

    onnx_predictor = LiquidityPredictor.from_artifacts(artifacts_dir, prefer_onnx=True)
    keras_predictor = LiquidityPredictor.from_artifacts(artifacts_dir, prefer_onnx=False)
    assert onnx_predictor.backend == "onnx"
    assert keras_predictor.backend == "keras"

    forecast = onnx_predictor.predict_next(
        df["balance"].to_numpy(),
        horizon=5,
        recent_dates=df["date"].to_numpy(),
    )
    keras_forecast = keras_predictor.predict_next(
        df["balance"].to_numpy(),
        horizon=5,
        recent_dates=df["date"].to_numpy(),
    )
    assert forecast.forecast_values == pytest.approx(keras_forecast.forecast_values, abs=1.0)
    assert forecast.lower_band == pytest.approx(keras_forecast.lower_band, abs=1.0)
    assert forecast.upper_band == pytest.approx(keras_forecast.upper_band, abs=1.0)
    predictor = onnx_predictor

    assert forecast.horizon == 5
    assert len(forecast.forecast_values) == 5
    assert len(forecast.lower_band) == 5
    assert len(forecast.upper_band) == 5
    for lo, mid, hi in zip(
        forecast.lower_band,
        forecast.forecast_values,
        forecast.upper_band,
        strict=True,
    ):
        assert lo <= mid <= hi
    assert forecast.trend in {"upward", "downward", "stable"}

    # Horizon > direct head (e.g. 9 > 5) extends blockwise cleanly
    extended = predictor.predict_next(df["balance"].to_numpy(), horizon=9)
    assert len(extended.forecast_values) == 9
    assert len(extended.lower_band) == 9
    assert len(extended.upper_band) == 9

    # Extreme outlier in input does not produce NaN or unbounded forecasts
    spiked = df["balance"].iloc[-20:].to_numpy().copy()
    spiked[-3] *= 5.0
    outlier_forecast = predictor.predict_next(spiked, horizon=3)
    assert len(outlier_forecast.forecast_values) == 3
    assert all(val > 0 for val in outlier_forecast.forecast_values)

    meta = json.loads((artifacts_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert meta["metrics"]["rmse"] == result["test_metrics"]["rmse"]


def test_cli_generate_train_predict_flow(tmp_path, capsys) -> None:
    csv_path = tmp_path / "cli_data.csv"
    artifacts_dir = tmp_path / "cli_artifacts"

    assert cli_main(["generate", "--days", "150", "--output", str(csv_path)]) == 0
    assert csv_path.exists()

    assert (
        cli_main(
            [
                "train",
                "--data",
                str(csv_path),
                "--artifacts-dir",
                str(artifacts_dir),
                "--lookback",
                "10",
                "--horizon",
                "5",
                "--epochs",
                "2",
                "--batch-size",
                "16",
            ]
        )
        == 0
    )

    assert (
        cli_main(
            [
                "predict",
                "--data",
                str(csv_path),
                "--artifacts-dir",
                str(artifacts_dir),
                "--horizon",
                "4",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert '"forecast_values"' in captured.out
    assert '"lower_band"' in captured.out
    assert '"upper_band"' in captured.out
