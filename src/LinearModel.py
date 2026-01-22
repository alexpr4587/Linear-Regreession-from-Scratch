import numpy as np

class YHatPrediction:
    #YHAT = WX + B (Slope 1, Bias 1)
    @staticmethod
    def predict(W, X, B):
        W = 1
        B = 1
        return (W* X) + B
    
    @staticmethod
    def predicted(OptimalW, X, OptimalB):
        return (OptimalW* X) + OptimalB


class LinearModel: #this works with a dataset with several variables, ranging from 0 to infinite
    @staticmethod
    def forward(X, W, B):
        return X @ W + B

