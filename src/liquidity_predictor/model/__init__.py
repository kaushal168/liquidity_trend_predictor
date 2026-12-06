"""LSTM model training, evaluation, and ONNX/Keras forecasting modules."""

from liquidity_predictor.model.evaluate import EvaluationResult, evaluate_predictions
from liquidity_predictor.model.predict import ForecastResult, LiquidityPredictor

__all__ = [
    "EvaluationResult",
    "ForecastResult",
    "LiquidityLSTM",
    "LiquidityPredictor",
    "evaluate_predictions",
]


def __getattr__(name: str):
    if name == "LiquidityLSTM":
        from liquidity_predictor.model.lstm import LiquidityLSTM

        return LiquidityLSTM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
