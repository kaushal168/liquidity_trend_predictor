import numpy as np
import matplotlib.pyplot as plt
import pprint
import random
import pandas as pd


class DataGenerator:
    def __init__(
            self, initial_balance: float, num_days: int, mean: float, std_dev: float
    ):
        """
        Args:
            initial_balance (float): starting balance
            num_days (int): number of days to generate the data for
            mean (float): required mean of generated dataset
            std_dev (float): required standard deviation of generated dataset
        """
        self.initial_balance = initial_balance
        self.num_days = num_days
        self.mean = mean
        self.std_dev = std_dev

    def generate_balances(self, write_to_csv: bool) -> dict:
        """
        Generate data(len=self.num_days) with random fluctuations staying in limits of input mean and std dev
        Args:
            write_to_csv (bool): True if results are to be exported to a csv, False otherwise
        Returns:
            dict: Dict containing a list of balances of length equal to self.num_days
        """
        balances = [self.initial_balance]
        for _ in range(self.num_days - 1):
            random_fluctuation = np.random.normal(self.mean, self.std_dev)
            sign = random.choice([-1, 1])
            new_balance = (
                self.initial_balance
                if balances[-1] + sign * random_fluctuation < 0
                else balances[-1] + sign * random_fluctuation
            )
            balances.append(new_balance)
        self.plot_data(data=balances)
        if write_to_csv is True:
            self.write_to_csv()
        return {"balances": balances}
    
    def write_to_csv(self):
        """
        Write balances to src/data/dataset.csv
        """
        _balances = self.generate_balances(
            self.initial_balance, self.num_days, self.mean, self.std_dev
        ).get("balances")
        pprint.pprint(_balances)
        for bal in _balances:
            with open(
                r"..\data\dataset.csv", "a",
            ) as f:
                f.write(str(bal) + "\n")
    
    def plot_data(self, csv_file_path: str = None, data: list = None):
        """
        Utility for dataframe visualization
        Args:
            csv_file_path (str, optional): Input dataset location path (if plotting from file). Defaults to None.
            data (str, optional): List of balances. Defaults to None.
        """
        if csv_file_path:
            self.plot_from_csv(csv_file_path=csv_file_path)
        else:
            self.plot_from_datalist(data=data)

    def plot_from_datalist(self, data: list):
        """
        Visualizing the given data when a data list is given as an input

        Args:
            data (list): given list of dates and balances when input type is lsist
        """
        _days = range(1, self.num_days + 1)
        plt.plot(_days, data)
        plt.title(f"Client Balances over {self.num_days} days")
        plt.xlabel("No. of Days")
        plt.ylabel("Balance")
        plt.xticks(fontsize=6)
        plt.grid(True)
        plt.show()

def plot_from_csv(self, csv_file_path: str):
    """
    Visualizing the given data when csv path is given as an input

    Args:
        csv_file_path (str): given csv path when the input option is csv
    """
    df = pd.read_csv(csv_file_path, parse_dates=[0])
    df.index = df["Date"]
    plt.plot(df["Date"], df["beginningLedgerBal"])
    plt.title(f"Client Balances over {self.num_days} days")
    plt.xlabel("Date")
    plt.ylabel("Balance")
    plt.xticks(fontsize=6)
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    """
    Unit testing the application
    """
    _obj = DataGenerator(
        initial_balance=3897983571.76,
        num_days=365*3,
        mean=37422607.739231,
        std_dev=15171591.234363,
    )
    """
    _obj.generate_balances(write_to_csv=False)
    """
    _obj.plot_data(
        csv_file_path=r"..\data\dataset.csv"
    )
    