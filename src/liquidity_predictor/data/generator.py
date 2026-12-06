"""Synthetic daily liquidity and cash-balance dataset generator."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


class LiquidityDataGenerator:
    """Generates realistic synthetic daily liquidity balances with trend, cycles, and shocks."""

    def __init__(
        self,
        initial_balance: float = 1_000_000.0,
        num_days: int = 730,
        daily_drift: float = 350.0,
        weekly_amplitude: float = 25_000.0,
        monthly_amplitude: float = 60_000.0,
        volatility: float = 18_000.0,
        shock_prob: float = 0.02,
        shock_scale: float = 90_000.0,
        min_balance: float = 10_000.0,
        start_date: str | date = "2024-01-01",
        seed: int | None = 42,
    ) -> None:
        if num_days < 2:
            raise ValueError("num_days must be at least 2.")
        if initial_balance <= 0:
            raise ValueError("initial_balance must be positive.")
        if not (0.0 <= shock_prob <= 1.0):
            raise ValueError("shock_prob must be in [0, 1].")

        self.initial_balance = float(initial_balance)
        self.num_days = int(num_days)
        self.daily_drift = float(daily_drift)
        self.weekly_amplitude = float(weekly_amplitude)
        self.monthly_amplitude = float(monthly_amplitude)
        self.volatility = float(volatility)
        self.shock_prob = float(shock_prob)
        self.shock_scale = float(shock_scale)
        self.min_balance = float(min_balance)
        self.start_date = pd.Timestamp(start_date)
        self.seed = seed

    def generate(self) -> pd.DataFrame:
        """Generate a DataFrame with columns: date, balance, net_flow."""
        rng = np.random.default_rng(self.seed)
        dates = pd.date_range(start=self.start_date, periods=self.num_days, freq="D")

        balances = np.empty(self.num_days, dtype=np.float64)
        net_flows = np.zeros(self.num_days, dtype=np.float64)
        balances[0] = max(self.initial_balance, self.min_balance)

        for idx in range(1, self.num_days):
            weekly_cycle = self.weekly_amplitude * np.sin(2.0 * np.pi * idx / 7.0)
            monthly_cycle = self.monthly_amplitude * np.cos(2.0 * np.pi * idx / 30.0)
            seasonal_delta = (
                weekly_cycle
                - self.weekly_amplitude * np.sin(2.0 * np.pi * (idx - 1) / 7.0)
                + monthly_cycle
                - self.monthly_amplitude * np.cos(2.0 * np.pi * (idx - 1) / 30.0)
            )
            noise = rng.normal(0.0, self.volatility)
            shock = rng.normal(0.0, self.shock_scale) if rng.random() < self.shock_prob else 0.0

            delta = self.daily_drift + seasonal_delta + noise + shock
            candidate = balances[idx - 1] + delta
            if candidate < self.min_balance:
                candidate = self.min_balance + abs(noise) * 0.25
            balances[idx] = candidate
            net_flows[idx] = balances[idx] - balances[idx - 1]

        return pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "balance": np.round(balances, 2),
                "net_flow": np.round(net_flows, 2),
            }
        )

    def save_csv(self, output_path: str | Path) -> Path:
        """Generate synthetic liquidity data and write it to CSV."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.generate()
        df.to_csv(out, index=False)
        return out

    @staticmethod
    def plot(
        df: pd.DataFrame | None = None,
        csv_path: str | Path | None = None,
        save_path: str | Path | None = None,
        show: bool = False,
    ) -> None:
        """Plot balance history from a DataFrame or CSV file."""
        import matplotlib.pyplot as plt

        if df is None:
            if csv_path is None:
                raise ValueError("Provide either df or csv_path to plot.")
            df = pd.read_csv(csv_path)

        plot_df = df.copy()
        plot_df["date"] = pd.to_datetime(plot_df["date"])

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(plot_df["date"], plot_df["balance"], linewidth=1.5)
        ax.set_title(f"Liquidity Balance Over {len(plot_df)} Days")
        ax.set_xlabel("Date")
        ax.set_ylabel("Balance")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
        if show:
            plt.show()
        plt.close(fig)
