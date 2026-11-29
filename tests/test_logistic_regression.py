import numpy as np
import pytest

from python.logistic_regression import (stable_sigmoid, stable_loss, loss_and_gradients, LogisticRegression)

X = np.array([
    [0.5, 1.2, -0.8],
    [0.3, -0.2, 0.7],
    [1.1, 0.4, -0.5],
    [-0.6, 0.9, 0.2]
])

y = np.array([1, 0, 1, 0])


def test_sigmoid_zero():
    assert stable_sigmoid(0) == 0.5


def test_sigmoid_extreme_values():
    z = np.array([-1000.0, 0.0, 1000.0])
    result = stable_sigmoid(z)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, [0.0, 0.5, 1.0])

def test_sigmoid_symmetry():
    z = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
    np.testing.assert_allclose(stable_sigmoid(z) + stable_sigmoid(-z), np.ones(len(z)))


def test_loss_initial_value():
    z = np.zeros(len(y))
    assert np.isclose(stable_loss(y, z), np.log(2))


def test_loss_extreme_values():
    assert stable_loss(1, -1000.0) == 1000.0
    assert stable_loss(0, 1000.0) == 1000.0
    assert stable_loss(1, 1000.0) == 0.0
    assert stable_loss(0, -1000.0) == 0.0


def test_known_gradients():
    weights = np.zeros(3)
    loss, dw, db = loss_and_gradients(X, y, weights, 0.0)

    np.testing.assert_allclose(dw, [-0.2375, -0.1125, 0.275])

    assert db == 0.0
    assert np.isclose(loss, np.log(2))


def test_numerical_gradients():
    weights = np.array([0.4, -0.3, 0.7])
    bias = 0.1
    epsilon = 1e-5
    l2 = 0.01
    _, dw, db = loss_and_gradients(X, y, weights, bias, l2)
    numerical_dw = np.zeros_like(weights)

    for j in range(len(weights)):

        plus = weights.copy()
        minus = weights.copy()

        plus[j] += epsilon
        minus[j] -= epsilon

        loss_plus = loss_and_gradients(X, y, plus, bias, l2)[0]
        loss_minus = loss_and_gradients(X, y, minus, bias, l2)[0]
        numerical_dw[j] = (loss_plus - loss_minus) / (2 * epsilon)

    loss_plus = loss_and_gradients(X, y, weights, bias + epsilon, l2)[0]
    loss_minus = loss_and_gradients(X, y, weights, bias - epsilon, l2)[0]

    numerical_db = (loss_plus - loss_minus) / (2 * epsilon)

    np.testing.assert_allclose(dw, numerical_dw, atol=1e-7, rtol=0)

    assert abs(db - numerical_db) < 1e-7


def test_training():
    model = LogisticRegression(learning_rate=0.1, epochs=1000, batch_size=4, l2=0.001)

    model.fit(X, y)

    assert model.train_history[-1] < np.log(2)
    np.testing.assert_array_equal(model.predict(X), y)


def test_reproducibility():
    settings = {"learning_rate": 0.1, "epochs": 20, "batch_size": 2, "random_seed": 42}

    model_a = LogisticRegression(**settings)
    model_b = LogisticRegression(**settings)

    model_a.fit(X, y)
    model_b.fit(X, y)

    np.testing.assert_array_equal(model_a.weights, model_b.weights)

    assert model_a.bias == model_b.bias

    np.testing.assert_array_equal(model_a.train_history, model_b.train_history)


def test_adaptive_training():
    model = LogisticRegression(learning_rate=0.1, epochs=50, batch_size=4, patience=6, lr_patience=2, min_delta=1.0)

    model.fit(X, y, X, y)

    assert model.epochs_completed < model.epochs

    assert min(model.lr_history) < model.learning_rate

    assert np.isclose(model.evaluate_loss(X, y), model.best_loss, atol=1e-12, rtol=0)


def test_prediction_probabilities():
    model = LogisticRegression(epochs=20, batch_size=2)
    model.fit(X, y)

    probabilities = model.predict_proba(X)
    assert probabilities.shape == (len(X),)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_untrained_prediction():
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.predict(X)


def test_invalid_label_count():
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(X, y[:2])


def test_empty_training_data():
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(X[:0], y[:0])

def test_restore_earlier_parameters():
    model = LogisticRegression(learning_rate=0.1, epochs=20, batch_size=4, patience=5, lr_patience=2, random_seed=42)

    model.fit(X, y, X, 1 - y)

    assert model.best_epoch < model.epochs_completed
    reference = LogisticRegression(learning_rate=0.1, epochs=model.best_epoch, batch_size=4, random_seed=42)

    reference.fit(X, y)

    np.testing.assert_allclose(model.weights, reference.weights, atol=1e-12, rtol=0)
    assert abs(model.bias - reference.bias) < 1e-12


def test_partial_batch():

    model = LogisticRegression(learning_rate=0.1, epochs=1, batch_size=3, random_seed=42, l2=0.001)

    model.fit(X, y)

    weights = np.zeros(X.shape[1])
    bias = 0.0

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(y))

    for idx in [indices[:3], indices[3:]]:
        _, dw, db = loss_and_gradients(X[idx], y[idx], weights, bias, 0.001)

        weights -= 0.1 * dw
        bias -= 0.1 * db

    np.testing.assert_allclose(model.weights, weights, atol=1e-12, rtol=0)

    assert abs(model.bias - bias) < 1e-12