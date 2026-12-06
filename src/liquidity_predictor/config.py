"""Configuration dataclasses for the LSTM liquidity predictor."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LiquidityConfig:
    """Hyperparameters and artifact paths for multivariate direct-horizon LSTM."""

    lookback_window: int = 30
    forecast_horizon: int = 14
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    lstm_units: tuple[int, ...] = (64, 32)
    dropout_rate: float = 0.2
    learning_rate: float = 1e-3
    direction_loss_weight: float = 0.15
    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90)
    batch_size: int = 32
    epochs: int = 60
    patience: int = 12
    trend_threshold_pct: float = 0.25
    random_seed: int = 42
    target_col: str = "balance"
    date_col: str = "date"
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))

    def __post_init__(self) -> None:
        self.artifacts_dir = Path(self.artifacts_dir)
        if self.lookback_window < 2:
            raise ValueError("lookback_window must be at least 2.")
        if self.forecast_horizon < 1:
            raise ValueError("forecast_horizon must be at least 1.")
        if not (0.0 < self.train_ratio < 1.0) or not (0.0 < self.val_ratio < 1.0):
            raise ValueError("train_ratio and val_ratio must be in (0, 1).")
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be strictly less than 1.")
        if not self.lstm_units or any(u <= 0 for u in self.lstm_units):
            raise ValueError("lstm_units must contain positive integers.")
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0, 1).")
        if len(self.quantiles) != 3 or sorted(self.quantiles) != list(self.quantiles):
            raise ValueError(
                "quantiles must be 3 ascending probabilities, e.g. (0.10, 0.50, 0.90)."
            )
