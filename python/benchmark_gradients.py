import numpy as np

from logistic_regression import stable_sigmoid


def calculate_gradients(X, y, weights, bias, l2):
    z = X @ weights + bias

    probabilities = stable_sigmoid(z)

    error = probabilities - y

    dw = X.T @ error / len(y)

    dw += l2 * weights

    db = np.mean(error)

    return dw, db