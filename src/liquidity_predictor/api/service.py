"""Model lifecycle helper for serving LSTM predictions via ONNX Runtime or Keras."""

import json
from pathlib import Path

from liquidity_predictor.model.predict import (
    METADATA_FILENAME,
    ONNX_FILENAME,
    SCALER_FILENAME,
    LiquidityPredictor,
)
from liquidity_predictor.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SAMPLE_DATA = Path("data/raw/sample_liquidity.csv")


class PredictorService:
    """Manages loaded LSTM predictor, metadata, and optional first-run bootstrap."""

    def __init__(
        self,
        artifacts_dir: str | Path = Path("artifacts"),
        sample_data_path: str | Path = DEFAULT_SAMPLE_DATA,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.sample_data_path = Path(sample_data_path)
        self.predictor: LiquidityPredictor | None = None
        self.metadata: dict = {}

    def ensure_loaded(self, auto_bootstrap: bool = True) -> LiquidityPredictor:
        """Load ONNX/Keras artifacts from disk, bootstrapping via TF only if missing."""
        if self.predictor is not None:
            return self.predictor

        onnx_file = self.artifacts_dir / ONNX_FILENAME
        h5_file = self.artifacts_dir / "best_model.h5"
        scaler_file = self.artifacts_dir / SCALER_FILENAME
        meta_file = self.artifacts_dir / METADATA_FILENAME

        has_model = onnx_file.exists() or h5_file.exists()
        if not (has_model and scaler_file.exists()):
            if not auto_bootstrap:
                raise FileNotFoundError(
                    f"Trained LSTM artifacts not found in '{self.artifacts_dir}'."
                )
            logger.info(
                "No saved artifacts found in %s; bootstrapping baseline LSTM...",
                self.artifacts_dir,
            )
            self._bootstrap_baseline()

        self.predictor = LiquidityPredictor.from_artifacts(self.artifacts_dir)
        if meta_file.exists():
            self.metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        logger.info("Loaded LSTM predictor using backend=%s", self.predictor.backend)
        return self.predictor

    def _bootstrap_baseline(self) -> None:
        from liquidity_predictor.config import LiquidityConfig
        from liquidity_predictor.data.generator import LiquidityDataGenerator
        from liquidity_predictor.data.preprocessing import LiquidityPreprocessor, load_liquidity_csv
        from liquidity_predictor.model.lstm import LiquidityLSTM

        if not self.sample_data_path.exists():
            LiquidityDataGenerator(num_days=365, seed=42).save_csv(self.sample_data_path)

        cfg = LiquidityConfig(
            lookback_window=30,
            forecast_horizon=14,
            epochs=50,
            batch_size=32,
            patience=10,
            artifacts_dir=self.artifacts_dir,
        )
        df = load_liquidity_csv(self.sample_data_path)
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
        lstm.train(splits=splits, preprocessor=preprocessor, save_dir=self.artifacts_dir, verbose=0)
