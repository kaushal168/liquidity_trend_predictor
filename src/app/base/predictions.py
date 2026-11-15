import numpy as np
import pandas as pd


class ModelPredictions:
    def __init__(self, n_steps: int, n_features: int):
        """
        Args:
            n_steps (int): list divided into sequence of length n_steps
            n_features (int): univariate, bivariate, etc
        """
        self.n_steps= n_steps
        self.n_features = n_features