"""Direct multi-horizon LSTM forecasting with ONNX Runtime (lightweight) and Keras support."""

import importlib.util
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from liquidity_predictor.data.preprocessing import LiquidityPreprocessor

ONNX_FILENAME = "best_model.onnx"
SCALER_FILENAME = "scaler.joblib"
METADATA_FILENAME = "metadata.json"


@dataclass
class ForecastResult:
    """Structured direct multi-horizon liquidity forecast with P10-P90 risk bands."""

    horizon: int
    last_observed: float
    forecast_values: list[float]
    lower_band: list[float]
    upper_band: list[float]
    pct_change: float
    trend: str

    def to_dict(self) -> dict:
        return asdict(self)


class LiquidityPredictor:
    """Runs direct multi-horizon quantile inference via ONNX Runtime (preferred) or Keras."""

    def __init__(
        self,
        lstm_wrapper=None,
        preprocessor: LiquidityPreprocessor | None = None,
        trend_threshold_pct: float = 0.25,
        forecast_horizon: int = 14,
        onnx_session=None,
    ) -> None:
        if preprocessor is None:
            raise ValueError("preprocessor is required.")
        if onnx_session is None and (lstm_wrapper is None or lstm_wrapper.model is None):
            raise ValueError("Provide either onnx_session or a loaded lstm_wrapper.")

        self.lstm = lstm_wrapper
        self.onnx_session = onnx_session
        self.preprocessor = preprocessor
        self.trend_threshold_pct = float(trend_threshold_pct)
        self.forecast_horizon = int(forecast_horizon)
        self.backend = "onnx" if onnx_session is not None else "keras"

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: str | Path,
        prefer_onnx: bool = True,
    ) -> "LiquidityPredictor":
        """Load predictor from saved artifacts, preferring lightweight ONNX Runtime."""
        src_dir = Path(artifacts_dir)
        onnx_path = src_dir / ONNX_FILENAME
        scaler_path = src_dir / SCALER_FILENAME
        meta_path = src_dir / METADATA_FILENAME

        if (
            prefer_onnx
            and onnx_path.exists()
            and scaler_path.exists()
            and importlib.util.find_spec("onnxruntime") is not None
        ):
            import onnxruntime as ort

            preprocessor = LiquidityPreprocessor.load(scaler_path)
            trend_threshold = 0.25
            horizon = preprocessor.forecast_horizon
            if meta_path.exists():
                cfg = json.loads(meta_path.read_text(encoding="utf-8")).get("config", {})
                trend_threshold = float(cfg.get("trend_threshold_pct", trend_threshold))
                horizon = int(cfg.get("forecast_horizon", horizon))

            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            return cls(
                preprocessor=preprocessor,
                trend_threshold_pct=trend_threshold,
                forecast_horizon=horizon,
                onnx_session=session,
            )

        from liquidity_predictor.model.lstm import LiquidityLSTM

        wrapper, preprocessor, _ = LiquidityLSTM.load(src_dir)
        return cls(
            lstm_wrapper=wrapper,
            preprocessor=preprocessor,
            trend_threshold_pct=wrapper.config.trend_threshold_pct,
            forecast_horizon=wrapper.config.forecast_horizon,
        )

    def _predict_raw(self, window: np.ndarray) -> np.ndarray:
        """Run raw forward pass returning sorted (H, 3) scaled quantile cumulative returns."""
        if self.onnx_session is not None:
            input_name = self.onnx_session.get_inputs()[0].name
            raw = self.onnx_session.run(None, {input_name: window.astype(np.float32)})[0]
        else:
            raw = self.lstm.model.predict(window, verbose=0)
        return np.sort(raw, axis=-1)[0]

    def _predict_block(
        self,
        balances: np.ndarray,
        dates: pd.DatetimeIndex,
        net_flows: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run one direct H-step forward pass returning (p10, p50, p90) balance arrays."""
        window = self.preprocessor.transform_window(
            balances,
            recent_dates=dates,
            recent_net_flow=net_flows,
        )
        preds_q_scaled = self._predict_raw(window)

        p10_r = self.preprocessor.inverse_transform_returns(preds_q_scaled[:, 0])
        p50_r = self.preprocessor.inverse_transform_returns(preds_q_scaled[:, 1])
        p90_r = self.preprocessor.inverse_transform_returns(preds_q_scaled[:, 2])

        base = max(float(balances[-1]), 1e-6)
        p10 = base * np.exp(np.clip(p10_r, -0.5, 0.5))
        p50 = base * np.exp(np.clip(p50_r, -0.5, 0.5))
        p90 = base * np.exp(np.clip(p90_r, -0.5, 0.5))
        return p10, p50, p90

    def predict_next(
        self,
        recent_balances: Sequence[float] | np.ndarray,
        horizon: int | None = None,
        recent_dates: Sequence[str] | np.ndarray | None = None,
        recent_net_flow: Sequence[float] | np.ndarray | None = None,
    ) -> ForecastResult:
        """Forecast `horizon` future steps directly (extending blockwise if horizon > H)."""
        steps = int(horizon if horizon is not None else self.forecast_horizon)
        if steps < 1:
            raise ValueError("horizon must be at least 1.")

        bal_history = np.asarray(recent_balances, dtype=np.float64).reshape(-1)
        if recent_dates is not None:
            date_history = pd.DatetimeIndex(pd.to_datetime(list(recent_dates)))
            if len(date_history) != len(bal_history):
                raise ValueError("recent_dates length must match recent_balances length.")
        else:
            date_history = pd.date_range(
                end=pd.Timestamp.today().normalize(),
                periods=len(bal_history),
                freq="D",
            )

        flow_history = (
            np.asarray(recent_net_flow, dtype=np.float64).reshape(-1)
            if recent_net_flow is not None
            else None
        )

        last_observed = float(bal_history[-1])
        p10_all: list[float] = []
        p50_all: list[float] = []
        p90_all: list[float] = []

        cur_bal = bal_history.copy()
        cur_dates = date_history
        cur_flows = flow_history.copy() if flow_history is not None else None

        while len(p50_all) < steps:
            p10_blk, p50_blk, p90_blk = self._predict_block(cur_bal, cur_dates, cur_flows)
            needed = min(len(p50_blk), steps - len(p50_all))

            p10_all.extend(round(float(v), 2) for v in p10_blk[:needed])
            p50_all.extend(round(float(v), 2) for v in p50_blk[:needed])
            p90_all.extend(round(float(v), 2) for v in p90_blk[:needed])

            if len(p50_all) < steps:
                next_dates = pd.date_range(
                    start=cur_dates[-1] + pd.Timedelta(days=1),
                    periods=needed,
                    freq="D",
                )
                prev_for_flow = np.concatenate([[cur_bal[-1]], p50_blk[: needed - 1]])
                ext_flows = p50_blk[:needed] - prev_for_flow
                cur_bal = np.concatenate([cur_bal, p50_blk[:needed]])
                cur_dates = cur_dates.append(next_dates)
                if cur_flows is not None:
                    cur_flows = np.concatenate([cur_flows, ext_flows])

        if abs(last_observed) > 1e-9:
            pct_change = ((p50_all[-1] - last_observed) / abs(last_observed)) * 100.0
        else:
            pct_change = 0.0

        if pct_change >= self.trend_threshold_pct:
            trend = "upward"
        elif pct_change <= -self.trend_threshold_pct:
            trend = "downward"
        else:
            trend = "stable"

        return ForecastResult(
            horizon=steps,
            last_observed=round(last_observed, 2),
            forecast_values=p50_all,
            lower_band=p10_all,
            upper_band=p90_all,
            pct_change=round(float(pct_change), 2),
            trend=trend,
        )
