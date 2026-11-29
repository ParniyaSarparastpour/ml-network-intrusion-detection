import time
import numpy as np


def stable_sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    result = np.empty_like(z)
    positive = z >= 0
    negative = ~positive
    result[positive] = 1 / (1 + np.exp(-z[positive]))
    exp_z = np.exp(z[negative])
    result[negative] = exp_z / (1 + exp_z)
    return result


def stable_loss(y, z):
    losses = (np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z))))
    return np.mean(losses)


def loss_and_gradients(X, y, weights, bias, l2=0.0):
    z = X @ weights + bias
    probabilities = stable_sigmoid(z)
    loss = stable_loss(y, z)
    loss += (l2 / 2) * np.sum(weights ** 2)
    error = probabilities - y
    dw = X.T @ error / len(y) + l2 * weights
    db = error.mean()
    return loss, dw, db


class LogisticRegression:

    def __init__(
        self,
        learning_rate=0.5,
        epochs=100,
        batch_size=4096,
        l2=1e-6,
        random_seed=42,
        patience=20,
        lr_patience=8,
        min_delta=1e-5,
        min_lr=0.001
    ):

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.random_seed = random_seed
        self.patience = patience
        self.lr_patience = lr_patience
        self.min_delta = min_delta
        self.min_lr = min_lr
        self.weights = None
        self.bias = 0.0
        self.train_history = []
        self.val_history = []
        self.lr_history = []
        self.training_time = 0.0
        self.best_epoch = 0
        self.best_loss = float("inf")
        self.epochs_completed = 0

    def fit(self, X, y, X_val=None, y_val=None):

        n_samples, n_features = X.shape

        if n_samples == 0:
            raise ValueError("Empty training dataset")

        if len(y) != n_samples:
            raise ValueError("Invalid label count")

        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("Invalid training settings")

        if (X_val is None) != (y_val is None):
            raise ValueError("Incomplete validation data")

        if X_val is not None:
            if (len(y_val) == 0 or len(X_val) != len(y_val) or X_val.shape[1] != n_features):
                raise ValueError("Invalid validation data")

        self.weights = np.zeros(n_features, dtype=np.float64)

        self.bias = 0.0

        self.train_history = []
        self.val_history = []
        self.lr_history = []

        self.best_epoch = 0
        self.best_loss = float("inf")
        self.epochs_completed = 0

        rng = np.random.default_rng(self.random_seed)

        rate = self.learning_rate

        best_weights = self.weights.copy()
        best_bias = self.bias

        progress_loss = float("inf")

        wait = 0
        lr_wait = 0

        start = time.perf_counter()

        for epoch in range(self.epochs):
            indices = rng.permutation(n_samples)
            for i in range(0, n_samples, self.batch_size):
                idx = indices[i:i + self.batch_size]
                _, dw, db = loss_and_gradients(X[idx], y[idx], self.weights, self.bias, self.l2)
                self.weights -= rate * dw
                self.bias -= rate * db

            train_loss = self.evaluate_loss(X, y)
            self.train_history.append(train_loss)
            self.lr_history.append(rate)

            if X_val is not None:
                val_loss = self.evaluate_loss(X_val, y_val)
                self.val_history.append(val_loss)
                current_loss = val_loss
            else:
                current_loss = train_loss

            if not np.isfinite([train_loss, current_loss]).all():
                raise ValueError("Non-finite loss")

            if current_loss < self.best_loss:

                self.best_loss = current_loss
                self.best_epoch = epoch + 1

                best_weights = self.weights.copy()
                best_bias = self.bias

            if current_loss < progress_loss - self.min_delta:
                progress_loss = current_loss
                wait = 0
                lr_wait = 0

            else:

                wait += 1
                lr_wait += 1

            if lr_wait >= self.lr_patience:

                new_rate = max(rate * 0.5, self.min_lr)

                if new_rate < rate:
                    rate = new_rate
                    lr_wait = 0

            if wait >= self.patience:
                break

        self.weights = best_weights
        self.bias = best_bias
        self.epochs_completed = len(self.train_history)
        self.training_time = time.perf_counter() - start
        return self

    def evaluate_loss(self, X, y):
        total_loss = 0.0
        for i in range(0, len(y), self.batch_size):
            X_batch = X[i:i + self.batch_size]
            y_batch = y[i:i + self.batch_size]

            z = X_batch @ self.weights + self.bias

            total_loss += (stable_loss(y_batch, z) * len(y_batch))

        penalty = (self.l2 / 2 * np.sum(self.weights ** 2))

        return total_loss / len(y) + penalty

    def predict_proba(self, X):

        if self.weights is None:
            raise ValueError("Model is not trained")

        probabilities = np.empty(len(X), dtype=np.float64)

        for i in range(0, len(X), self.batch_size):
            batch = X[i:i + self.batch_size]
            z = batch @ self.weights + self.bias
            probabilities[i:i + len(batch)] = (stable_sigmoid(z))
        return probabilities

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(np.uint8)