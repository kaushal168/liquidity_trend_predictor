"""Command-line interface for data generation, LSTM training, and forecasting."""

import argparse
import json
from pathlib import Path

from liquidity_predictor.config import LiquidityConfig
from liquidity_predictor.data.generator import LiquidityDataGenerator
from liquidity_predictor.data.preprocessing import LiquidityPreprocessor, load_liquidity_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liquidity-predictor",
        description="LSTM-only liquidity trend predictor CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate synthetic daily liquidity CSV")
    gen.add_argument("--days", type=int, default=730)
    gen.add_argument("--initial-balance", type=float, default=1_000_000.0)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--output", type=Path, default=Path("data/raw/sample_liquidity.csv"))

    trn = sub.add_parser("train", help="Train multivariate LSTM model and save artifacts")
    trn.add_argument("--data", type=Path, default=Path("data/raw/sample_liquidity.csv"))
    trn.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    trn.add_argument("--lookback", type=int, default=30)
    trn.add_argument("--horizon", type=int, default=14)
    trn.add_argument("--epochs", type=int, default=60)
    trn.add_argument("--batch-size", type=int, default=32)

    prd = sub.add_parser("predict", help="Predict future liquidity trend from recent CSV data")
    prd.add_argument("--data", type=Path, default=Path("data/raw/sample_liquidity.csv"))
    prd.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    prd.add_argument("--horizon", type=int, default=7)

    exp = sub.add_parser("export-onnx", help="Export saved Keras model to lightweight ONNX")
    exp.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        gen = LiquidityDataGenerator(
            initial_balance=args.initial_balance,
            num_days=args.days,
            seed=args.seed,
        )
        out = gen.save_csv(args.output)
        print(f"Generated {args.days} days of synthetic liquidity data -> {out}")
        return 0

    if args.command == "train":
        from liquidity_predictor.model.lstm import LiquidityLSTM

        cfg = LiquidityConfig(
            lookback_window=args.lookback,
            forecast_horizon=args.horizon,
            epochs=args.epochs,
            batch_size=args.batch_size,
            artifacts_dir=args.artifacts_dir,
        )
        df = load_liquidity_csv(args.data, date_col=cfg.date_col, target_col=cfg.target_col)
        preprocessor = LiquidityPreprocessor(
            lookback_window=cfg.lookback_window,
            forecast_horizon=cfg.forecast_horizon,
        )
        splits = preprocessor.fit_transform_splits(
            df,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            date_col=cfg.date_col,
            target_col=cfg.target_col,
        )
        lstm = LiquidityLSTM(config=cfg)
        result = lstm.train(splits=splits, preprocessor=preprocessor, save_dir=cfg.artifacts_dir)
        print(json.dumps(result["test_metrics"], indent=2))
        return 0

    if args.command == "predict":
        from liquidity_predictor.model.predict import LiquidityPredictor

        predictor = LiquidityPredictor.from_artifacts(args.artifacts_dir)
        df = load_liquidity_csv(args.data)
        net_flow = df["net_flow"].to_numpy() if "net_flow" in df.columns else None
        forecast = predictor.predict_next(
            df["balance"].to_numpy(),
            horizon=args.horizon,
            recent_dates=df["date"].to_numpy(),
            recent_net_flow=net_flow,
        )
        print(json.dumps(forecast.to_dict(), indent=2))
        return 0

    if args.command == "export-onnx":
        from liquidity_predictor.model.lstm import ONNX_FILENAME, LiquidityLSTM

        wrapper, _, _ = LiquidityLSTM.load(args.artifacts_dir)
        out = wrapper.export_onnx(
            Path(args.artifacts_dir) / ONNX_FILENAME,
            n_features=wrapper.model.input_shape[-1],
        )
        print(f"Exported ONNX model -> {out} ({out.stat().st_size} bytes)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
