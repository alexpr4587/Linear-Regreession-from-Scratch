import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from src.Trainer import LinearRegressionTrainer
from src.LinearModel import LinearModel
from src.MSE import MeanSquaredErrorGD
from data.preprocessing import preprocess_data


#Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset_2_features.csv")
GRAPHS_DIR = os.path.join(BASE_DIR, "Graphs")
os.makedirs(GRAPHS_DIR, exist_ok=True)


#Prepare Data
data = preprocess_data(DATA_PATH, target_column="y")

y_true = np.asarray(data["y"])

feature_columns = [col for col in data.columns if col != "y"]
X = np.asarray(data[feature_columns])


#Train model
trainer = LinearRegressionTrainer(method="auto", lr=0.01, epochs=2000)
W, B = trainer.fit(X, y_true)

print(f"Method used: {trainer.method_used}")
print(f"W: {W}, B: {B}")


#Predictions and MSE
y_pred = LinearModel.forward(X, W, B)
mse = MeanSquaredErrorGD.compute(y_true, y_pred)

print(f"MSE: {mse}")


#Visualization
n_features = X.shape[1]

#Datasets with only 1 feature
if n_features == 1:
    X_1d = X.flatten()

    plt.figure(figsize=(8, 5))
    plt.scatter(X_1d, y_true, label="True values", alpha=0.6)
    plt.plot(X_1d, y_pred, color="red", label="Best fit line")
    plt.xlabel(feature_columns[0])
    plt.ylabel("y")
    plt.title("Linear Regression (1D)")
    plt.legend()

    save_path = os.path.join(GRAPHS_DIR, "linear_Regression.png")
    plt.savefig(save_path)
    plt.close()

    print(f"2D graph saved at: {save_path}")


#Datasets with 2 features
elif n_features == 2:
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")

    x1 = X[:, 0]
    x2 = X[:, 1]

    ax.scatter(x1, x2, y_true, label="True values", alpha=0.6)

    #Create regression plane
    x1_grid, x2_grid = np.meshgrid(
        np.linspace(x1.min(), x1.max(), 20),
        np.linspace(x2.min(), x2.max(), 20)
    )

    X_grid = np.c_[x1_grid.ravel(), x2_grid.ravel()]
    y_grid = LinearModel.forward(X_grid, W, B).reshape(x1_grid.shape)

    ax.plot_surface(x1_grid, x2_grid, y_grid, alpha=0.4)

    ax.set_xlabel(feature_columns[0])
    ax.set_ylabel(feature_columns[1])
    ax.set_zlabel("y")
    ax.set_title("Linear Regression Plane (3D)")

    save_path = os.path.join(GRAPHS_DIR, "linear_Regression.png")
    plt.savefig(save_path)
    plt.close()

    print(f"3D graph saved at: {save_path}")


#Datasets with more than 2 features
else:
    print("More than 2 features detected.")
    print("Skipping visualization (use residuals / metrics instead).")

