"""Unit tests for multivariate feature engineering and preprocessing."""

import numpy as np
import pandas as pd
import pytest

from liquidity_predictor.data.generator import LiquidityDataGenerator
from liquidity_predictor.data.preprocessing import (
    N_FEATURES,
    LiquidityPreprocessor,
    build_feature_matrix,
    chronological_split,
    create_sequences,
    load_liquidity_csv,
)


def test_generator_reproducible_and_bounded() -> None:
    g1 = LiquidityDataGenerator(num_days=60, min_balance=5_000.0, seed=7)
    g2 = LiquidityDataGenerator(num_days=60, min_balance=5_000.0, seed=7)

    df1 = g1.generate()
    df2 = g2.generate()

    assert list(df1.columns) == ["date", "balance", "net_flow"]
    assert len(df1) == 60
    assert (df1["balance"] >= 5_000.0).all()
    pd.testing.assert_frame_equal(df1, df2)


def test_save_and_load_csv_roundtrip(tmp_path) -> None:
    csv_path = tmp_path / "nested" / "liquidity.csv"
    gen = LiquidityDataGenerator(num_days=40, seed=99)
    saved = gen.save_csv(csv_path)

    loaded = load_liquidity_csv(saved)
    assert len(loaded) == 40
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])
    assert loaded["date"].is_monotonic_increasing


def test_load_csv_supports_legacy_columns(tmp_path) -> None:
    csv_path = tmp_path / "legacy.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-03", "2024-01-01", "2024-01-02"],
            "beginningLedgerBal": [120.0, 100.0, 110.0],
        }
    ).to_csv(csv_path, index=False)

    loaded = load_liquidity_csv(csv_path)
    assert list(loaded.columns) == ["date", "balance"]
    assert loaded["balance"].tolist() == [100.0, 110.0, 120.0]


def test_chronological_split_preserves_order(sample_df) -> None:
    sample_df["date"] = pd.to_datetime(sample_df["date"])
    train_df, val_df, test_df = chronological_split(sample_df, train_ratio=0.7, val_ratio=0.15)

    assert len(train_df) + len(val_df) + len(test_df) == len(sample_df)
    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < test_df["date"].min()


def test_create_sequences_shapes_and_values() -> None:
    arr = np.arange(10, dtype=np.float64).reshape(-1, 1)
    X, y = create_sequences(arr, lookback=3)

    assert X.shape == (7, 3, 1)
    assert y.shape == (7,)
    np.testing.assert_allclose(X[0, :, 0], [0.0, 1.0, 2.0])
    assert y[0] == pytest.approx(3.0)


def test_build_feature_matrix_shape_and_cyclical_bounds() -> None:
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "balance": np.linspace(100_000.0, 120_000.0, 30),
            "inflow": np.full(30, 5_000.0),
            "outflow": np.full(30, 4_200.0),
        }
    )
    feats = build_feature_matrix(df)
    assert feats.shape == (30, N_FEATURES)
    assert not np.isnan(feats).any()
    # Cyclical features (indices 6..9) must stay in [-1, 1]
    assert np.all(np.abs(feats[:, 6:]) <= 1.0 + 1e-9)


def test_preprocessor_multivariate_direct_horizon_and_roundtrip(tmp_path) -> None:
    dates = pd.date_range("2024-01-01", periods=140, freq="D")
    balances = 100_000.0 * (1.005 ** np.arange(140))
    df = pd.DataFrame({"date": dates, "balance": balances})

    prep = LiquidityPreprocessor(lookback_window=10, forecast_horizon=7, clip_z=5.0)
    splits = prep.fit_transform_splits(df, train_ratio=0.7, val_ratio=0.15)

    assert splits.X_train.ndim == 3
    assert splits.X_train.shape[1:] == (10, N_FEATURES)
    assert splits.y_train.shape == (len(splits.X_train), 7)
    assert splits.X_val.shape[1:] == (10, N_FEATURES)
    assert splits.X_test.shape[1:] == (10, N_FEATURES)
    assert splits.test_target_balances.shape == (len(splits.X_test), 7)

    # Inverse transform reconstructs exact multi-step test balances
    recovered_returns = prep.inverse_transform_returns(splits.y_test)
    recovered_balances = splits.test_base_balances.reshape(-1, 1) * np.exp(recovered_returns)
    np.testing.assert_allclose(recovered_balances, splits.test_target_balances, rtol=1e-4)

    # Extreme outlier inside inference window is clipped safely
    spiked = balances[-20:].copy()
    spiked[-2] *= 10.0
    window = prep.transform_window(spiked)
    assert window.shape == (1, 10, N_FEATURES)
    assert np.max(np.abs(window[0, :, :6])) <= 5.0 + 1e-6

    # Save / load roundtrip
    scaler_path = prep.save(tmp_path / "scaler.joblib")
    loaded_prep = LiquidityPreprocessor.load(scaler_path)
    exact_window = loaded_prep.transform_window(balances[-10:])
    assert exact_window.shape == (1, 10, N_FEATURES)
