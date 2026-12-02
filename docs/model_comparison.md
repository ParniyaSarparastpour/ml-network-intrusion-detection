# Comparative Model Evaluation

## Methodology

Five model implementations were evaluated using the same development validation partition containing 258,696 samples and 69 processed features.

The reference logistic regression was trained on 1,207,247 samples using the L-BFGS solver and an equivalent L2 regularization coefficient.

The reference model converged after 1,392 iterations.

## Validation Performance

| Model | Accuracy | F1 | False Positives | False Negatives |
|---|---:|---:|---:|---:|
| Python LR | 0.988388 | 0.986268 | 2914 | 90 |
| C++ LR | 0.988403 | 0.986286 | 2910 | 90 |
| Sklearn LR | 0.990773 | 0.989047 | 2189 | 198 |
| Random Forest | 0.999745 | 0.999694 | 46 | 20 |
| XGBoost | 0.999818 | 0.999782 | 35 | 12 |

All baseline results use a classification threshold of 0.5.

## Optimization Comparison

| Model | Regularized Objective | Gradient Norm |
|---|---:|---:|
| Python LR | 0.035359 | 1.662125e-03 |
| C++ LR | 0.035361 | 1.692250e-03 |
| Sklearn LR | 0.028108 | 1.350879e-08 |

The reference solver achieved a lower objective and gradient norm. The independent implementations remained numerically similar but had not reached the same degree of convergence.

## Prediction Performance

Prediction time was measured using three repetitions following a warm-up prediction.

| Model | Median Prediction Time (ms) |
|---|---:|
| Python LR | 22.315 |
| Sklearn LR | 29.899 |
| Random Forest | 474.691 |
| XGBoost | 325.780 |

The C++ implementation was excluded from this experiment because its native execution performance was measured separately in the controlled cross-language benchmark.

## Threshold Analysis

| Model | Best Validation F1 Threshold |
|---|---:|
| Python LR | 0.60 |
| C++ LR | 0.60 |
| Sklearn LR | 0.65 |
| Random Forest | 0.60 |
| XGBoost | 0.65 |

Increasing the classification threshold generally reduced false positives while increasing false negatives.

The default threshold of 0.5 was retained for standardized baseline comparisons.

## Main Findings

- The independent logistic regression implementations achieved similar numerical and classification performance.
- The reference solver achieved better optimization convergence.
- Tree-based classifiers substantially reduced internal validation errors.
- Logistic regression achieved higher prediction throughput than the tree-based classifiers in the notebook benchmark.
- Aggregate accuracy does not fully describe attack-specific detection performance.

## Limitations

The results describe internal validation performance rather than independent test performance.

The prediction benchmark used only three repetitions. Training time and memory measurements from earlier experiments were obtained under different conditions and should not be interpreted as fully controlled cross-model comparisons.

Serialized model sizes are descriptive because the storage formats, compression methods, and included metadata differ.

The C++ classification results were reproduced using its saved parameters in Python.

Independent cross-day evaluation, unseen attack evaluation, feature ablation, robustness analysis, and final test evaluation remain pending.

## Conclusion

The observed results demonstrate trade-offs between optimization quality, classification performance, computational efficiency, and attack detection sensitivity.

Further independent evaluation is required before determining which model generalizes most effectively.