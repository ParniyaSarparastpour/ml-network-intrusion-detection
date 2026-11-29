# Python Logistic Regression Implementation

## Overview

Logistic regression was implemented from scratch using Python and NumPy without relying on a prebuilt machine learning estimator for training.

## Implemented Components

- Numerically stable sigmoid function.
- Binary cross-entropy loss.
- Analytical gradient calculation.
- Mini-batch gradient descent.
- L2 regularization.
- Reproducible sample shuffling.
- Adaptive learning rate.
- Early stopping.
- Best parameter restoration.
- Model serialization.
- Runtime and memory monitoring.

## Mathematical Verification

The analytical gradients were verified using central finite differences.

Maximum absolute gradient error: 7.575884e-12.

The standalone module produced identical weights, bias, probabilities, and predictions to the notebook implementation under identical experimental conditions.

## Full Dataset Configuration

| Parameter | Value |
|---|---:|
| Training samples | 1,207,247 |
| Validation samples | 258,696 |
| Input features | 69 |
| Learning rate | 0.5 |
| Epochs | 100 |
| Batch size | 4096 |
| L2 regularization | 0.000001 |
| Random seed | 42 |
| Classification threshold | 0.5 |

## Validation Results

| Metric | Value |
|---|---:|
| Accuracy | 0.988388 |
| Precision | 0.973698 |
| Recall | 0.999166 |
| F1 score | 0.986268 |
| ROC-AUC | 0.998812 |
| False positive rate | 0.019333 |
| False positives | 2914 |
| False negatives | 90 |

## Computational Performance

- Training duration: 73.744753 seconds.
- Baseline process memory: 767.96 MiB.
- Sampled peak process memory: 1143.74 MiB.
- Additional sampled peak memory: 375.78 MiB.
- Serialized model size: 19,018 bytes.

These measurements were collected inside a Jupyter environment and are preliminary rather than standardized benchmark results.

## Limitations

- The optimizer has not reached complete mathematical convergence.
- Internal validation performance does not establish cross-day generalization.
- Correlated and redundant features require further investigation.
- Runtime and memory measurements require controlled benchmarking.
- Both test partitions remain reserved for final evaluation.

## Next Step

Implement an equivalent logistic regression algorithm in C++17 and compare numerical consistency, classification performance, runtime, memory consumption, and development complexity.