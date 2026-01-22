import numpy as np


class MeanSquaredError:
    @staticmethod
    def compute(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        return np.mean((y_true - y_pred) ** 2)

    @staticmethod
    def total_squared_error_divided_by_count(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        n = y_true.size
        if n == 0:
            raise ValueError("y_true must not be empty")
        return np.sum((y_true - y_pred) ** 2) / n
    

class MeanSquaredErrorGD:
    @staticmethod
    def compute(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        return np.mean((y_true - y_pred) ** 2)

    @staticmethod
    def total_squared_error_divided_by_count(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same shape")
        n = y_true.size
        if n == 0:
            raise ValueError("y_true must not be empty")
        return np.sum((y_true - y_pred) ** 2) / n
