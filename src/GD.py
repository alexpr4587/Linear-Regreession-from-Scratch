import numpy as np

class GradientDescent:
    @staticmethod
    def Gradients(y_true, y_pred, X):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        Error = y_pred - y_true

        dW = (2/len(y_true)) * np.sum(Error) * X
        dB = (2/len(y_true)) * np.sum(Error)
        return dW, dB

    @staticmethod
    def UpdateParameters(W, B, dW, dB, LR):
        W = 0
        B = 0
        LR = 0.01 #Learning Rate

        NewW = W - (LR * dW)
        NewB = B - (LR * dB)

        return NewW, NewB
    
    @staticmethod
    def Steps(NewW, NewB, X):
        while True:
            YHAT = (NewW * X) + NewB
            return YHAT

    @staticmethod
    def NormalEQ(y_true, X):
        TargetVector = np.asarray(y_true) #Y

        X = X.reshape(-1, 1)
        NewXMatrix = np.c_[np.ones(X.shape[0]), X]

        Theta = np.linalg.inv(np.transpose(NewXMatrix) @ NewXMatrix) @ np.transpose(NewXMatrix) @ TargetVector
        Optimal_B = Theta[0]
        Optimal_W = Theta[1]

        return Optimal_B, Optimal_W



class NormalEquation: #this uses NormalEquation for any dataset with n (infinite) amount of variables
    @staticmethod
    def solve(X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        X_bias = np.c_[np.ones(X.shape[0]), X]

        theta = np.linalg.inv(X_bias.T @ X_bias) @ X_bias.T @ y

        B = theta[0]
        W = theta[1:]

        return W, B


class FinalGradientDescent: #this uses GD for any dataset with n (infinite) amount of variables
    @staticmethod
    def gradients(y_true, y_pred, X):
        n = y_true.shape[0]
        error = y_pred - y_true

        dW = (2 / n) * (X.T @ error)
        dB = (2 / n) * np.sum(error)

        return dW, dB

    @staticmethod
    def update(W, B, dW, dB, lr):
        W -= lr * dW
        B -= lr * dB
        return W, B

