"""Multivariate feature engineering, leakage-free scaling, and direct-horizon windowing."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

FEATURE_NAMES: tuple[str, ...] = (
    "log_return",
    "roll_mean_7",
    "roll_mean_14",
    "roll_std_7",
    "ema_dist_14",
    "flow_ratio",
    "dow_sin",
    "dow_cos",
    "dom_sin",
    "dom_cos",
)
CONTINUOUS_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
N_FEATURES: int = len(FEATURE_NAMES)


@dataclass
class PreparedSplits:
    """Container for multivariate LSTM sequences and direct multi-horizon targets."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_base_balances: np.ndarray
    val_base_balances: np.ndarray
    test_base_balances: np.ndarray
    train_target_balances: np.ndarray
    val_target_balances: np.ndarray
    test_target_balances: np.ndarray
    train_dates: np.ndarray
    val_dates: np.ndarray
    test_dates: np.ndarray


def load_liquidity_csv(
    csv_path: str | Path,
    date_col: str = "date",
    target_col: str = "balance",
) -> pd.DataFrame:
    """Load, validate, sort, and clean a liquidity CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    rename_map = {}
    if date_col not in df.columns and "Date" in df.columns:
        rename_map["Date"] = date_col
    if target_col not in df.columns and "beginningLedgerBal" in df.columns:
        rename_map["beginningLedgerBal"] = target_col
    if rename_map:
        df = df.rename(columns=rename_map)

    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(
            f"CSV must contain '{date_col}' and '{target_col}' columns. Found: {list(df.columns)}"
        )

    keep_cols = [date_col, target_col]
    for opt_col in ("net_flow", "inflow", "outflow"):
        if opt_col in df.columns:
            keep_cols.append(opt_col)

    cleaned = df[keep_cols].copy()
    cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="raise")
    cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="raise").astype(np.float64)
    for opt_col in ("net_flow", "inflow", "outflow"):
        if opt_col in cleaned.columns:
            cleaned[opt_col] = pd.to_numeric(cleaned[opt_col], errors="coerce").fillna(0.0)

    cleaned = (
        cleaned.sort_values(date_col)
        .drop_duplicates(subset=[date_col])
        .reset_index(drop=True)
    )

    if cleaned[target_col].isna().any():
        cleaned[target_col] = cleaned[target_col].interpolate(method="linear").bfill().ffill()

    return cleaned


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame chronologically into train, validation, and test sets."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1).")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0.")

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError(
            f"Dataset of length {n} is too small for split ratios ({train_ratio}, {val_ratio})."
        )

    return (
        df.iloc[:train_end].reset_index(drop=True),
        df.iloc[train_end:val_end].reset_index(drop=True),
        df.iloc[val_end:].reset_index(drop=True),
    )


def compute_log_returns(balances: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Compute 2D daily log-returns from a 1D balance array."""
    safe = np.maximum(np.asarray(balances, dtype=np.float64).reshape(-1), floor)
    return np.diff(np.log(safe)).reshape(-1, 1)


def build_feature_matrix(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "balance",
    floor: float = 1e-6,
) -> np.ndarray:
    """Build causal 10-feature matrix (N, 10) from chronological balances and dates."""
    bal = np.maximum(df[target_col].to_numpy(dtype=np.float64), floor)
    bal_series = pd.Series(bal)
    log_bal = np.log(bal)
    log_ret = pd.Series(np.concatenate([[0.0], np.diff(log_bal)]))

    roll_mean_7 = log_ret.rolling(window=7, min_periods=1).mean().to_numpy()
    roll_mean_14 = log_ret.rolling(window=14, min_periods=1).mean().to_numpy()
    roll_std_7 = log_ret.rolling(window=7, min_periods=1).std().fillna(0.0).to_numpy()

    ema_14 = bal_series.ewm(span=14, adjust=False).mean().to_numpy()
    ema_dist_14 = (bal - ema_14) / np.maximum(ema_14, floor)

    prev_bal = np.concatenate([[bal[0]], bal[:-1]])
    if "inflow" in df.columns and "outflow" in df.columns:
        net_flow = (
            df["inflow"].to_numpy(dtype=np.float64) - df["outflow"].to_numpy(dtype=np.float64)
        )
    elif "net_flow" in df.columns:
        net_flow = df["net_flow"].to_numpy(dtype=np.float64)
    else:
        net_flow = np.concatenate([[0.0], np.diff(bal)])
    flow_ratio = net_flow / np.maximum(prev_bal, floor)

    dates = pd.to_datetime(df[date_col])
    dow = dates.dt.dayofweek.to_numpy(dtype=np.float64)
    dom = (dates.dt.day.to_numpy(dtype=np.float64) - 1.0)

    dow_sin = np.sin(2.0 * np.pi * dow / 7.0)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0)
    dom_sin = np.sin(2.0 * np.pi * dom / 30.5)
    dom_cos = np.cos(2.0 * np.pi * dom / 30.5)

    return np.column_stack(
        [
            log_ret.to_numpy(),
            roll_mean_7,
            roll_mean_14,
            roll_std_7,
            ema_dist_14,
            flow_ratio,
            dow_sin,
            dow_cos,
            dom_sin,
            dom_cos,
        ]
    ).astype(np.float64)


def create_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2D array (N, n_features) into 1-step LSTM tensors (samples, lookback, n_features)."""
    if values.ndim != 2:
        raise ValueError(f"Expected 2D array (N, n_features), got shape {values.shape}.")
    if lookback < 1:
        raise ValueError("lookback must be >= 1.")
    if len(values) <= lookback:
        raise ValueError(
            f"Need strictly more than lookback ({lookback}) rows, got {len(values)}."
        )

    xs, ys = [], []
    for i in range(lookback, len(values)):
        xs.append(values[i - lookback : i])
        ys.append(values[i, 0])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def build_direct_windows(
    features_scaled: np.ndarray,
    balances: np.ndarray,
    lookback: int,
    horizon: int,
    start_t: int,
    end_t: int,
    floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, raw_cum_log_returns, base_balances, target_balances) for t in [start_t, end_t)."""
    if end_t <= start_t:
        raise ValueError(
            f"Insufficient rows for window range [{start_t}, {end_t}) with "
            f"lookback={lookback}, horizon={horizon}."
        )

    safe_bal = np.maximum(balances, floor)
    xs, ys, bases, target_bals = [], [], [], []
    for t in range(start_t, end_t):
        xs.append(features_scaled[t - lookback + 1 : t + 1])
        base = safe_bal[t]
        future = safe_bal[t + 1 : t + 1 + horizon]
        ys.append(np.log(future / base))
        bases.append(base)
        target_bals.append(future)

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float64),
        np.asarray(bases, dtype=np.float64),
        np.asarray(target_bals, dtype=np.float64),
    )


class LiquidityPreprocessor:
    """Fits RobustScaler on training features & multi-horizon returns with zero data leakage."""

    def __init__(
        self,
        lookback_window: int = 30,
        forecast_horizon: int = 14,
        clip_z: float = 5.0,
    ) -> None:
        self.lookback_window = int(lookback_window)
        self.forecast_horizon = int(forecast_horizon)
        self.clip_z = float(clip_z)
        self.feature_scaler = RobustScaler()
        self.target_scaler = RobustScaler()
        self.is_fitted = False

    def _transform_features(self, features: np.ndarray) -> np.ndarray:
        out = features.copy()
        cont = self.feature_scaler.transform(features[:, CONTINUOUS_INDICES])
        out[:, CONTINUOUS_INDICES] = np.clip(cont, -self.clip_z, self.clip_z)
        return out

    def fit_transform_splits(
        self,
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        date_col: str = "date",
        target_col: str = "balance",
    ) -> PreparedSplits:
        """Build causal multivariate features, fit scalers on train only, and create splits."""
        if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0):
            raise ValueError("train_ratio and val_ratio must be in (0, 1).")
        if train_ratio + val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be < 1.0.")

        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        L = self.lookback_window
        H = self.forecast_horizon
        if train_end - H <= L - 1:
            raise ValueError(
                f"Training split ({train_end} rows) is too small for "
                f"lookback={L} and horizon={H}."
            )
        if val_end - H <= train_end - 1 or n - H <= val_end - 1:
            raise ValueError(
                f"Dataset length ({n}) is too small for val/test windows with horizon={H}."
            )

        raw_features = build_feature_matrix(df, date_col=date_col, target_col=target_col)
        balances = df[target_col].to_numpy(dtype=np.float64)
        dates = pd.to_datetime(df[date_col]).to_numpy()

        # Fit feature scaler strictly on training rows [0 : train_end]
        self.feature_scaler.fit(raw_features[:train_end, CONTINUOUS_INDICES])
        scaled_features = self._transform_features(raw_features)

        X_tr, y_tr_raw, b_tr, tb_tr = build_direct_windows(
            scaled_features, balances, L, H, start_t=L - 1, end_t=train_end - H
        )
        X_va, y_va_raw, b_va, tb_va = build_direct_windows(
            scaled_features, balances, L, H, start_t=train_end - 1, end_t=val_end - H
        )
        X_te, y_te_raw, b_te, tb_te = build_direct_windows(
            scaled_features, balances, L, H, start_t=val_end - 1, end_t=n - H
        )

        # Fit target scaler strictly on training multi-horizon cumulative returns
        self.target_scaler.fit(y_tr_raw)
        self.is_fitted = True

        y_tr = np.clip(self.target_scaler.transform(y_tr_raw), -self.clip_z, self.clip_z).astype(
            np.float32
        )
        y_va = np.clip(self.target_scaler.transform(y_va_raw), -self.clip_z, self.clip_z).astype(
            np.float32
        )
        y_te = np.clip(self.target_scaler.transform(y_te_raw), -self.clip_z, self.clip_z).astype(
            np.float32
        )

        return PreparedSplits(
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            train_base_balances=b_tr,
            val_base_balances=b_va,
            test_base_balances=b_te,
            train_target_balances=tb_tr,
            val_target_balances=tb_va,
            test_target_balances=tb_te,
            train_dates=dates[L - 1 : train_end - H],
            val_dates=dates[train_end - 1 : val_end - H],
            test_dates=dates[val_end - 1 : n - H],
        )

    def transform_window(
        self,
        recent_balances: Sequence[float] | np.ndarray,
        recent_dates: Sequence[str] | np.ndarray | None = None,
        recent_net_flow: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert recent balances (and optional dates/flows) into shape (1, lookback, 10)."""
        if not self.is_fitted:
            raise RuntimeError(
                "LiquidityPreprocessor must be fitted or loaded before transforming."
            )

        arr = np.asarray(recent_balances, dtype=np.float64).reshape(-1)
        if len(arr) < self.lookback_window:
            raise ValueError(
                f"Need at least {self.lookback_window} historical observations, got {len(arr)}."
            )
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Input balances contain NaN or infinite values.")

        if recent_dates is not None:
            dates = pd.to_datetime(list(recent_dates))
            if len(dates) != len(arr):
                raise ValueError("recent_dates length must match recent_balances length.")
        else:
            dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(arr), freq="D")

        frame_dict: dict[str, object] = {"date": dates, "balance": arr}
        if recent_net_flow is not None:
            flows = np.asarray(recent_net_flow, dtype=np.float64).reshape(-1)
            if len(flows) != len(arr):
                raise ValueError("recent_net_flow length must match recent_balances length.")
            frame_dict["net_flow"] = flows

        df = pd.DataFrame(frame_dict)
        raw_features = build_feature_matrix(df)
        scaled = self._transform_features(raw_features)
        window = scaled[-self.lookback_window :]
        return window.reshape(1, self.lookback_window, N_FEATURES).astype(np.float32)

    def inverse_transform_returns(self, scaled_returns: np.ndarray) -> np.ndarray:
        """Map scaled cumulative log-returns of shape (N, H) or (H,) back to raw return space."""
        if not self.is_fitted:
            raise RuntimeError(
                "LiquidityPreprocessor must be fitted or loaded before inverse_transform."
            )
        arr = np.asarray(scaled_returns, dtype=np.float64)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr.reshape(1, -1)
        unscaled = self.target_scaler.inverse_transform(arr)
        return unscaled.reshape(-1) if was_1d else unscaled

    def save(self, path: str | Path) -> Path:
        """Persist fitted scaler arrays as plain NumPy state (sklearn-version-independent)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "lookback_window": self.lookback_window,
            "forecast_horizon": self.forecast_horizon,
            "clip_z": self.clip_z,
            "feature_center": np.asarray(self.feature_scaler.center_, dtype=np.float64),
            "feature_scale": np.asarray(self.feature_scaler.scale_, dtype=np.float64),
            "target_center": np.asarray(self.target_scaler.center_, dtype=np.float64),
            "target_scale": np.asarray(self.target_scaler.scale_, dtype=np.float64),
            "is_fitted": self.is_fitted,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "LiquidityPreprocessor":
        """Load a persisted preprocessor from disk."""
        payload = joblib.load(Path(path))
        obj = cls(
            lookback_window=payload["lookback_window"],
            forecast_horizon=payload.get("forecast_horizon", 14),
            clip_z=payload.get("clip_z", 5.0),
        )
        if "feature_center" in payload:
            obj.feature_scaler.center_ = np.asarray(payload["feature_center"], dtype=np.float64)
            obj.feature_scaler.scale_ = np.asarray(payload["feature_scale"], dtype=np.float64)
            obj.feature_scaler.n_features_in_ = len(obj.feature_scaler.center_)
            obj.target_scaler.center_ = np.asarray(payload["target_center"], dtype=np.float64)
            obj.target_scaler.scale_ = np.asarray(payload["target_scale"], dtype=np.float64)
            obj.target_scaler.n_features_in_ = len(obj.target_scaler.center_)
        else:
            obj.feature_scaler = payload["feature_scaler"]
            obj.target_scaler = payload["target_scaler"]
        obj.is_fitted = bool(payload["is_fitted"])
        return obj
