"""Pydantic request and response schemas for the FastAPI service."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    inference_backend: str | None = None
    lookback_window: int | None = None
    artifacts_dir: str


class PredictRequest(BaseModel):
    balances: list[float] = Field(
        ...,
        min_length=2,
        description="Chronologically ordered historical daily liquidity balances.",
    )
    dates: list[str] | None = Field(
        default=None,
        description="Optional ISO dates matching balances for calendar seasonality features.",
    )
    horizon: int = Field(
        default=7,
        ge=1,
        le=60,
        description="Number of future days to forecast.",
    )


class PredictResponse(BaseModel):
    horizon: int
    last_observed: float
    forecast_values: list[float]
    lower_band: list[float]
    upper_band: list[float]
    pct_change: float
    trend: str
    forecast_dates: list[str] | None = None


class SampleDataResponse(BaseModel):
    dates: list[str]
    balances: list[float]
    lookback_window: int
    total_points: int


class MetricsResponse(BaseModel):
    config: dict
    metrics: dict | None = None
