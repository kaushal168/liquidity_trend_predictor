"""Evaluation metrics for liquidity forecasting models."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)


@dataclass
class EvaluationResult:
    """Forecast accuracy and uncertainty calibration metrics in original target units."""

    rmse: float
    mae: float
    mape_pct: float
    accuracy_pct: float
    directional_accuracy_pct: float
    horizon_directional_accuracy_pct: float | None = None
    band_coverage_pct: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def _validate_numeric_1d(arr: np.ndarray, name: str) -> np.ndarray:
    try:
        numeric = np.asarray(arr, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values only.") from exc

    if numeric.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if np.isnan(numeric).any() or np.isinf(numeric).any():
        raise ValueError(f"{name} must not contain NaN or infinite values.")
    return numeric


def evaluate_predictions(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    baseline_prev: np.ndarray | list[float] | None = None,
    lower_band: np.ndarray | list[float] | None = None,
    upper_band: np.ndarray | list[float] | None = None,
) -> EvaluationResult:
    """Compute RMSE, MAE, MAPE (%), accuracy (%), directional accuracy (%), and band coverage."""
    real = _validate_numeric_1d(np.asarray(y_true), "y_true")
    pred = _validate_numeric_1d(np.asarray(y_pred), "y_pred")

    if real.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {real.shape} != y_pred {pred.shape}.")

    rmse = math.sqrt(float(mean_squared_error(real, pred)))
    mae = float(mean_absolute_error(real, pred))
    mape_pct = float(mean_absolute_percentage_error(real, pred)) * 100.0
    accuracy_pct = max(0.0, 100.0 - mape_pct)

    if baseline_prev is not None:
        prev = _validate_numeric_1d(np.asarray(baseline_prev), "baseline_prev")
        if prev.shape != real.shape:
            raise ValueError(f"Shape mismatch: baseline_prev {prev.shape} != y_true {real.shape}.")
        true_dir = np.sign(real - prev)
        pred_dir = np.sign(pred - prev)
        directional_accuracy_pct = float(np.mean(true_dir == pred_dir) * 100.0)
    elif len(real) >= 2:
        true_dir = np.sign(np.diff(real))
        pred_dir = np.sign(np.diff(pred))
        directional_accuracy_pct = float(np.mean(true_dir == pred_dir) * 100.0)
    else:
        directional_accuracy_pct = 100.0 if np.isclose(real[0], pred[0]) else 0.0

    band_coverage_pct = None
    if lower_band is not None and upper_band is not None:
        lo = _validate_numeric_1d(np.asarray(lower_band), "lower_band")
        hi = _validate_numeric_1d(np.asarray(upper_band), "upper_band")
        if lo.shape != real.shape or hi.shape != real.shape:
            raise ValueError("Band shapes must match y_true shape.")
        inside = (real >= lo) & (real <= hi)
        band_coverage_pct = round(float(np.mean(inside) * 100.0), 2)

    return EvaluationResult(
        rmse=round(rmse, 4),
        mae=round(mae, 4),
        mape_pct=round(mape_pct, 4),
        accuracy_pct=round(accuracy_pct, 4),
        directional_accuracy_pct=round(directional_accuracy_pct, 2),
        band_coverage_pct=band_coverage_pct,
    )
