"""Multivariate Direct-Horizon LSTM with Temporal Attention, LayerNorm, and Quantile Loss."""

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from liquidity_predictor.config import LiquidityConfig
from liquidity_predictor.data.preprocessing import LiquidityPreprocessor, PreparedSplits
from liquidity_predictor.model.evaluate import EvaluationResult, evaluate_predictions
from liquidity_predictor.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_FILENAME = "best_model.h5"
ONNX_FILENAME = "best_model.onnx"
SCALER_FILENAME = "scaler.joblib"
METADATA_FILENAME = "metadata.json"


class TemporalAttention(layers.Layer):
    """Additive temporal self-attention pooling concatenated with the final LSTM state."""

    def __init__(self, attn_units: int = 32, **kwargs) -> None:
        super().__init__(**kwargs)
        self.attn_units = int(attn_units)

    def build(self, input_shape) -> None:
        feature_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="attn_W",
            shape=(feature_dim, self.attn_units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attn_b",
            shape=(self.attn_units,),
            initializer="zeros",
            trainable=True,
        )
        self.v = self.add_weight(
            name="attn_v",
            shape=(self.attn_units, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        # inputs: (batch, time_steps, features)
        score = tf.tanh(tf.matmul(inputs, self.W) + self.b)
        logits = tf.matmul(score, self.v)  # (batch, time_steps, 1)
        weights = tf.nn.softmax(logits, axis=1)
        context = tf.reduce_sum(inputs * weights, axis=1)  # (batch, features)
        last_hidden = inputs[:, -1, :]
        return tf.concat([context, last_hidden], axis=-1)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"attn_units": self.attn_units})
        return cfg


class MultiQuantileDirectionLoss(keras.losses.Loss):
    """Pinball quantile loss (P10/P50/P90) + Huber smoothing + soft directional penalty."""

    def __init__(
        self,
        quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90),
        direction_weight: float = 0.15,
        direction_sharpness: float = 2.0,
        huber_delta: float = 1.0,
        name: str = "multi_quantile_direction_loss",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.direction_weight = float(direction_weight)
        self.direction_sharpness = float(direction_sharpness)
        self.huber_delta = float(huber_delta)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        # y_true: (batch, H), y_pred: (batch, H, 3)
        y_true_f = tf.cast(y_true, tf.float32)
        y_pred_f = tf.cast(y_pred, tf.float32)
        y_exp = tf.expand_dims(y_true_f, axis=-1)  # (batch, H, 1)

        errors = y_exp - y_pred_f
        q_tensor = tf.constant(self.quantiles, dtype=tf.float32)
        q_tensor = tf.reshape(q_tensor, (1, 1, len(self.quantiles)))

        pinball = tf.maximum(q_tensor * errors, (q_tensor - 1.0) * errors)
        pinball_loss = tf.reduce_mean(pinball)

        # Smooth Huber anchor on median head (index 1)
        median_pred = y_pred_f[:, :, 1]
        abs_err = tf.abs(y_true_f - median_pred)
        huber = tf.where(
            abs_err <= self.huber_delta,
            0.5 * tf.square(abs_err),
            self.huber_delta * (abs_err - 0.5 * self.huber_delta),
        )
        huber_loss = tf.reduce_mean(huber)

        # Differentiable soft-sign directional alignment penalty on median head
        dir_match = tf.tanh(self.direction_sharpness * y_true_f) * tf.tanh(
            self.direction_sharpness * median_pred
        )
        direction_loss = tf.reduce_mean(1.0 - dir_match)

        return pinball_loss + 0.5 * huber_loss + self.direction_weight * direction_loss

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update(
            {
                "quantiles": list(self.quantiles),
                "direction_weight": self.direction_weight,
                "direction_sharpness": self.direction_sharpness,
                "huber_delta": self.huber_delta,
            }
        )
        return cfg


CUSTOM_OBJECTS = {
    "TemporalAttention": TemporalAttention,
    "MultiQuantileDirectionLoss": MultiQuantileDirectionLoss,
}


class LiquidityLSTM:
    """Direct multi-horizon LSTM with attention, LayerNorm, and P10/P50/P90 outputs."""

    def __init__(self, config: LiquidityConfig | None = None) -> None:
        self.config = config or LiquidityConfig()
        self.model: keras.Model | None = None

    def build_model(self, n_steps: int, n_features: int, horizon: int) -> keras.Model:
        """Construct and compile stacked LSTM + LayerNorm + TemporalAttention network."""
        n_quantiles = len(self.config.quantiles)
        inputs = keras.Input(shape=(n_steps, n_features), name="sequence_input")
        x = inputs

        for idx, units in enumerate(self.config.lstm_units):
            x = layers.LSTM(
                units,
                activation="tanh",
                return_sequences=True,
                name=f"lstm_{idx + 1}",
            )(x)
            x = layers.LayerNormalization(name=f"layer_norm_{idx + 1}")(x)
            if self.config.dropout_rate > 0:
                x = layers.Dropout(self.config.dropout_rate, name=f"dropout_{idx + 1}")(x)

        x = TemporalAttention(attn_units=32, name="temporal_attention")(x)
        x = layers.Dense(32, activation="tanh", name="proj_dense")(x)
        x = layers.Dropout(0.1, name="proj_dropout")(x)
        x = layers.Dense(horizon * n_quantiles, name="quantile_head")(x)
        outputs = layers.Reshape((horizon, n_quantiles), name="quantile_output")(x)

        model = keras.Model(inputs=inputs, outputs=outputs, name="liquidity_attention_lstm")
        loss_fn = MultiQuantileDirectionLoss(
            quantiles=self.config.quantiles,
            direction_weight=self.config.direction_loss_weight,
        )
        optimizer = keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        model.compile(optimizer=optimizer, loss=loss_fn)
        self.model = model
        return model

    def train(
        self,
        splits: PreparedSplits,
        preprocessor: LiquidityPreprocessor,
        save_dir: str | Path | None = None,
        verbose: int = 1,
    ) -> dict:
        """Train the direct multi-horizon LSTM, evaluate on test split, and save artifacts."""
        tf.keras.utils.set_random_seed(self.config.random_seed)

        n_steps = splits.X_train.shape[1]
        n_features = splits.X_train.shape[2]
        horizon = splits.y_train.shape[1]
        model = self.build_model(n_steps=n_steps, n_features=n_features, horizon=horizon)

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=self.config.patience,
                restore_best_weights=True,
                verbose=verbose,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=0.5,
                patience=max(2, self.config.patience // 2),
                min_lr=1e-6,
                verbose=verbose,
            ),
        ]

        history = model.fit(
            splits.X_train,
            splits.y_train,
            validation_data=(splits.X_val, splits.y_val),
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callbacks,
            shuffle=False,
            verbose=verbose,
        )

        test_eval = self.evaluate_split(
            splits.X_test,
            splits.test_target_balances,
            splits.test_base_balances,
            preprocessor,
        )
        logger.info("Test evaluation: %s", test_eval.to_dict())

        target_dir = Path(save_dir) if save_dir is not None else self.config.artifacts_dir
        self.save_artifacts(target_dir, preprocessor=preprocessor, metrics=test_eval)

        return {
            "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
            "test_metrics": test_eval.to_dict(),
            "artifacts_dir": str(target_dir),
        }

    def evaluate_split(
        self,
        X: np.ndarray,
        target_balances: np.ndarray,
        base_balances: np.ndarray,
        preprocessor: LiquidityPreprocessor,
    ) -> EvaluationResult:
        """Evaluate Day +1 accuracy, full-horizon directional accuracy, and P10-P90 coverage."""
        if self.model is None:
            raise RuntimeError("Model has not been built or loaded.")

        preds_q_scaled = np.sort(self.model.predict(X, verbose=0), axis=-1)  # (N, H, 3)

        p10_r = preprocessor.inverse_transform_returns(preds_q_scaled[:, :, 0])
        p50_r = preprocessor.inverse_transform_returns(preds_q_scaled[:, :, 1])
        p90_r = preprocessor.inverse_transform_returns(preds_q_scaled[:, :, 2])

        base_col = base_balances.reshape(-1, 1)
        pred_p10 = base_col * np.exp(np.clip(p10_r, -0.5, 0.5))
        pred_p50 = base_col * np.exp(np.clip(p50_r, -0.5, 0.5))
        pred_p90 = base_col * np.exp(np.clip(p90_r, -0.5, 0.5))

        # Step +1 evaluation + uncertainty band coverage across all horizon steps
        step1_eval = evaluate_predictions(
            y_true=target_balances[:, 0],
            y_pred=pred_p50[:, 0],
            baseline_prev=base_balances,
            lower_band=pred_p10[:, 0],
            upper_band=pred_p90[:, 0],
        )

        # End-of-horizon (Day +H) directional accuracy & overall P10-P90 coverage across all steps
        true_end_dir = np.sign(target_balances[:, -1] - base_balances)
        pred_end_dir = np.sign(pred_p50[:, -1] - base_balances)
        horizon_dir_acc = float(np.mean(true_end_dir == pred_end_dir) * 100.0)
        full_coverage = float(
            np.mean((target_balances >= pred_p10) & (target_balances <= pred_p90)) * 100.0
        )

        return EvaluationResult(
            rmse=step1_eval.rmse,
            mae=step1_eval.mae,
            mape_pct=step1_eval.mape_pct,
            accuracy_pct=step1_eval.accuracy_pct,
            directional_accuracy_pct=step1_eval.directional_accuracy_pct,
            horizon_directional_accuracy_pct=round(horizon_dir_acc, 2),
            band_coverage_pct=round(full_coverage, 2),
        )

    def save_artifacts(
        self,
        artifacts_dir: str | Path,
        preprocessor: LiquidityPreprocessor,
        metrics: EvaluationResult | None = None,
        export_onnx: bool = True,
    ) -> Path:
        """Persist trained Keras model, optional ONNX graph, preprocessor, and metadata."""
        if self.model is None:
            raise RuntimeError("No trained model to save.")

        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.model.save(out_dir / MODEL_FILENAME)
        if export_onnx and importlib.util.find_spec("tf2onnx") is not None:
            self.export_onnx(out_dir / ONNX_FILENAME, n_features=self.model.input_shape[-1])
        preprocessor.save(out_dir / SCALER_FILENAME)

        cfg_dict = asdict(self.config)
        cfg_dict["artifacts_dir"] = str(self.config.artifacts_dir)
        cfg_dict["lstm_units"] = list(self.config.lstm_units)
        cfg_dict["quantiles"] = list(self.config.quantiles)
        metadata = {
            "config": cfg_dict,
            "metrics": metrics.to_dict() if metrics is not None else None,
        }
        (out_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return out_dir

    def export_onnx(
        self,
        output_path: str | Path,
        n_features: int = 10,
        opset: int = 15,
    ) -> Path:
        """Export the Keras Attention-LSTM model to a lightweight ONNX graph."""
        if self.model is None:
            raise RuntimeError("No trained or loaded model to export.")
        import tf2onnx

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_steps = int(self.model.input_shape[1] or self.config.lookback_window)
        spec = (
            tf.TensorSpec((None, n_steps, int(n_features)), tf.float32, name="sequence_input"),
        )
        tf2onnx.convert.from_keras(
            self.model,
            input_signature=spec,
            opset=opset,
            output_path=str(out),
        )
        return out

    @classmethod
    def load(cls, artifacts_dir: str | Path) -> tuple["LiquidityLSTM", LiquidityPreprocessor, dict]:
        """Load saved model, preprocessor, and metadata from disk."""
        src_dir = Path(artifacts_dir)
        model_path = src_dir / MODEL_FILENAME
        scaler_path = src_dir / SCALER_FILENAME
        meta_path = src_dir / METADATA_FILENAME

        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                f"Expected '{MODEL_FILENAME}' and '{SCALER_FILENAME}' in {src_dir}."
            )

        metadata = {}
        config = LiquidityConfig()
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            cfg_raw = metadata.get("config", {})
            if cfg_raw:
                cfg_raw["lstm_units"] = tuple(cfg_raw.get("lstm_units", config.lstm_units))
                cfg_raw["quantiles"] = tuple(cfg_raw.get("quantiles", config.quantiles))
                cfg_raw["artifacts_dir"] = Path(cfg_raw.get("artifacts_dir", config.artifacts_dir))
                config = LiquidityConfig(**cfg_raw)

        wrapper = cls(config=config)
        wrapper.model = keras.models.load_model(model_path, custom_objects=CUSTOM_OBJECTS)
        preprocessor = LiquidityPreprocessor.load(scaler_path)
        return wrapper, preprocessor, metadata
