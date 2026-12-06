"""FastAPI application exposing LSTM liquidity forecasting endpoints and web UI."""

import io
import os
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from liquidity_predictor.api.schemas import (
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
    SampleDataResponse,
)
from liquidity_predictor.api.service import DEFAULT_SAMPLE_DATA, PredictorService
from liquidity_predictor.data.generator import LiquidityDataGenerator
from liquidity_predictor.data.preprocessing import load_liquidity_csv

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _compute_forecast_dates(last_date_str: str | None, horizon: int) -> list[str] | None:
    if not last_date_str:
        return None
    last_dt = pd.to_datetime(last_date_str)
    return [(last_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, horizon + 1)]


def create_app(
    artifacts_dir: str | Path | None = None,
    sample_data_path: str | Path | None = None,
    auto_bootstrap: bool = True,
) -> FastAPI:
    resolved_artifacts = Path(artifacts_dir or os.getenv("ARTIFACTS_DIR", "artifacts"))
    resolved_sample = Path(sample_data_path or os.getenv("SAMPLE_DATA_PATH", DEFAULT_SAMPLE_DATA))
    service = PredictorService(artifacts_dir=resolved_artifacts, sample_data_path=resolved_sample)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service.ensure_loaded(auto_bootstrap=auto_bootstrap)
        yield

    app = FastAPI(
        title="Liquidity Trend Predictor",
        description="LSTM-only daily cash/liquidity balance forecasting API and dashboard",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.predictor_service = service

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        loaded = service.predictor is not None
        lookback = service.predictor.preprocessor.lookback_window if loaded else None
        backend = service.predictor.backend if loaded else None
        return HealthResponse(
            status="ok",
            model_loaded=loaded,
            inference_backend=backend,
            lookback_window=lookback,
            artifacts_dir=str(service.artifacts_dir),
        )

    @app.get("/metrics", response_model=MetricsResponse)
    def get_metrics() -> MetricsResponse:
        service.ensure_loaded(auto_bootstrap=auto_bootstrap)
        return MetricsResponse(
            config=service.metadata.get("config", {}),
            metrics=service.metadata.get("metrics"),
        )

    @app.get("/sample", response_model=SampleDataResponse)
    def get_sample_data(tail: int = 90) -> SampleDataResponse:
        predictor = service.ensure_loaded(auto_bootstrap=auto_bootstrap)
        if not service.sample_data_path.exists():
            LiquidityDataGenerator(num_days=365, seed=42).save_csv(service.sample_data_path)
        df = load_liquidity_csv(service.sample_data_path)
        clamped_tail = max(predictor.preprocessor.lookback_window, min(tail, len(df)))
        subset = df.tail(clamped_tail)
        return SampleDataResponse(
            dates=subset["date"].dt.strftime("%Y-%m-%d").tolist(),
            balances=[round(float(x), 2) for x in subset["balance"].tolist()],
            lookback_window=predictor.preprocessor.lookback_window,
            total_points=len(df),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        predictor = service.ensure_loaded(auto_bootstrap=auto_bootstrap)
        lookback = predictor.preprocessor.lookback_window
        if len(request.balances) < lookback:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Need at least {lookback} historical balances, "
                    f"got {len(request.balances)}."
                ),
            )
        if request.dates is not None and len(request.dates) != len(request.balances):
            raise HTTPException(
                status_code=422,
                detail="dates length must match balances length when provided.",
            )
        try:
            result = predictor.predict_next(
                request.balances,
                horizon=request.horizon,
                recent_dates=request.dates,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        forecast_dates = (
            _compute_forecast_dates(request.dates[-1], request.horizon)
            if request.dates
            else None
        )
        return PredictResponse(**result.to_dict(), forecast_dates=forecast_dates)

    @app.post("/predict-csv", response_model=PredictResponse)
    async def predict_csv(
        file: Annotated[UploadFile, File(...)],
        horizon: Annotated[int, Form()] = 7,
    ) -> PredictResponse:
        if horizon < 1 or horizon > 60:
            raise HTTPException(status_code=422, detail="horizon must be between 1 and 60.")

        predictor = service.ensure_loaded(auto_bootstrap=auto_bootstrap)
        raw_bytes = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid CSV file: {exc}") from exc

        if "balance" not in df.columns and "beginningLedgerBal" in df.columns:
            df = df.rename(columns={"beginningLedgerBal": "balance"})
        if "date" not in df.columns and "Date" in df.columns:
            df = df.rename(columns={"Date": "date"})

        if "balance" not in df.columns:
            raise HTTPException(
                status_code=422,
                detail=f"CSV must contain a 'balance' column. Found: {list(df.columns)}",
            )

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date")

        df["balance"] = pd.to_numeric(df["balance"], errors="coerce")
        df = df.dropna(subset=["balance"])
        balances = df["balance"].to_numpy()
        lookback = predictor.preprocessor.lookback_window
        if len(balances) < lookback:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"CSV must contain at least {lookback} valid balance rows, "
                    f"got {len(balances)}."
                ),
            )

        dates_arg = df["date"].to_numpy() if "date" in df.columns and not df["date"].empty else None
        net_flow_arg = (
            pd.to_numeric(df["net_flow"], errors="coerce").fillna(0.0).to_numpy()
            if "net_flow" in df.columns
            else None
        )
        result = predictor.predict_next(
            balances,
            horizon=horizon,
            recent_dates=dates_arg,
            recent_net_flow=net_flow_arg,
        )
        last_date = None
        if "date" in df.columns and not df["date"].empty:
            last_date = df["date"].iloc[-1].strftime("%Y-%m-%d")

        return PredictResponse(
            **result.to_dict(),
            forecast_dates=_compute_forecast_dates(last_date, horizon),
        )

    return app


app = create_app()
