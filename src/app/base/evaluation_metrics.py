import numpy as np
from typing import Union
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import mean_squared_error
import math


class EvaluationMetrics:
    def __init__(self, real, predictions):
        """This class wraps the different metrics - RMSE, MAE, MAPE

        Args:
            real: test data obtained from splitting - specifically for model-evaluation purpose.
            predictions: values predicted by the model (trained on the training set obtained from splitting the initial dataset)
        """
        self.real = real
        self.predictions = predictions

    def make_call(self) -> dict:
        """
        Returns:
            dict: {[RMSE], [MAE], [ACCURACY], [ERROS]}
        """
        rmse = 0
        mae = 0
        accuracy_percentage = 0
        error = None
        check = True
        for i in range(len(self.real)):
            if(isinstance(self.real[i], str)):
                check = False
        
        if(len(self.real) != len(self.predictions)):
            error = "Inconsistent sample size."
        elif check == False:
            error = "Invalid input type. expected: float, found: string."
        else:
            rmse = self.calc_rmse()
            mae = self.calc_mae()
            accuracy_percentage = self.calc_accuracy()
        
        return {
            "rmse": rmse,
            "mae": mae,
            "accuracy_percentage": accuracy_percentage,
            "errors": error
        }
    
    def calc_rmse(self) -> float:
        mse_lstm = mean_squared_error(self.real, self.predictions)
        rmse_lstm = math.sqrt(mse_lstm)
        return float(rmse_lstm)
    
    def calc_mae(self) -> float:
        return float(mean_absolute_error(self.real, self.predictions))
    
    def calc_mape(self) -> float:
        return float(mean_absolute_percentage_error(self.real, self.predictions))
    
    def calc_accuracy(self) -> float:
        return float(100-self.calc_mape())
    

if __name__ == "__main__":
    obj = EvaluationMetrics(
        real = np.array([2,3,"4"]), predictions=np.arange(1,4).reshape(3,1)
    )
    print(obj.make_call())