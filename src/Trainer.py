import numpy as np
from src.LinearModel import LinearModel
from src.GD import NormalEquation, FinalGradientDescent
from src.MSE import MeanSquaredErrorGD


class LinearRegressionTrainer:
    def __init__(self, method="auto", lr=0.01, epochs=1000):
        self.method = method
        self.lr = lr
        self.epochs = epochs
        self.method_used = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n_samples = X.shape[0]

        #Auto Decision
        if self.method == "normal" or (self.method == "auto" and n_samples < 10_000):
            W, B = NormalEquation.solve(X, y)
            self.method_used = "Normal Equation"
            return W, B

        #GRADIENT DESCENT
        self.method_used = "Gradient Descent"

        n_features = X.shape[1]
        W = np.zeros(n_features)
        B = 0.0

        for _ in range(self.epochs):
            y_pred = LinearModel.forward(X, W, B)
            dW, dB = GradientDescent.gradients(y, y_pred, X)
            W, B = GradientDescent.update(W, B, dW, dB, self.lr)

        return W, B

