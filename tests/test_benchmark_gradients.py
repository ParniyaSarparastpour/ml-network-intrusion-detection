from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "python"))

from logistic_regression import loss_and_gradients
from benchmark_gradients import calculate_gradients


def test_known_gradients():
    X = np.array([
        [0.5, 1.2, -0.8],
        [0.3, -0.2, 0.7],
        [1.1, 0.4, -0.5],
        [-0.6, 0.9, 0.2]
    ])

    y = np.array([1, 0, 1, 0])

    weights = np.array([0.4, -0.3, 0.7])

    bias = 0.1
    l2 = 0.01

    _, expected_dw, expected_db = loss_and_gradients(
        X, y, weights, bias, l2
    )

    dw, db = calculate_gradients(
        X, y, weights, bias, l2
    )

    np.testing.assert_allclose(
        dw, expected_dw,
        rtol=1e-12,
        atol=1e-12
    )

    np.testing.assert_allclose(
        db, expected_db,
        rtol=1e-12,
        atol=1e-12
    )


def test_random_gradients():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(4096, 69))

    y = rng.integers(0, 2, size=4096)

    weights = rng.normal(size=69)

    bias = -0.5
    l2 = 0.000001

    _, expected_dw, expected_db = loss_and_gradients(
        X, y, weights, bias, l2
    )

    dw, db = calculate_gradients(
        X, y, weights, bias, l2
    )

    np.testing.assert_allclose(
        dw, expected_dw,
        rtol=1e-12,
        atol=1e-12
    )

    np.testing.assert_allclose(
        db, expected_db,
        rtol=1e-12,
        atol=1e-12
    )


def test_partial_batch():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(7, 69))

    y = rng.integers(0, 2, size=7)

    weights = rng.normal(size=69)

    _, expected_dw, expected_db = loss_and_gradients(
        X, y, weights, 0.2, 0.001
    )

    dw, db = calculate_gradients(
        X, y, weights, 0.2, 0.001
    )

    np.testing.assert_allclose(
        dw, expected_dw,
        rtol=1e-12,
        atol=1e-12
    )

    np.testing.assert_allclose(
        db, expected_db,
        rtol=1e-12,
        atol=1e-12
    )