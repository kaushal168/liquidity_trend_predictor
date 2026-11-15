import numpy as np
import pandas as pd
from keras.models import Sequential
from keras.layers import Dense
from keras.models import load_model
from keras.layers import LSTM
from keras.callbacks import EarlyStopping
from keras.callbacks import ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler


class Model:
    def __init__(self, n_features: int, n_steps: int):
        self.n_features = n_features
        self.n_steps = n_steps

    def train(self, epochs: int, X_train, y_train):
        """
        Train the selected model on the defined training dataset.

        Args:
            epochs (int): number of iterations for the training the model
            X_train (list): input of training dataset
            y_train (list): output of training dataset
        """

        model = Sequential()

        model.add(LSTM(8, activation="relu", input_shape=(self.n_steps, self.n_features), return_sequences=True,))
        model.add(LSTM(16, activation="relu", return_sequences=True))
        model.add(LSTM(32, activation="relu"))
        model.add(Dense(1))

        model.compile(optimizer="adam", loss="mse")

        es = EarlyStopping(monitor="val_loss", mode="min", verbose=1, patience=20)
        mc = ModelCheckpoint(
            r"data\processed\best_model.h5",
            monitor="val_loss",
            mode="min",
            verbose=1,
            save_best_only=True,
        )

        history = model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=32,
            verbose=1,
            callbacks=[es, mc],
        )

    def model_selection(self) -> dict:
        """
        Select the model prepared and stored in the directory.

        Returns:
            dict: trained model using dataset
        """

        model = load_model(r"data\processed\best_model.h5")

        return {"trained_model": model}