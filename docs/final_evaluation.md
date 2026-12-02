# Final Evaluation and Generalization

## Evaluation Protocol

Eight frozen model implementations were evaluated without retraining or refitting preprocessing parameters.

The primary classification threshold was 0.5. Previously selected validation thresholds were evaluated separately.

Model integrity was verified using SHA-256 hashes.

## Evaluation Datasets

| Dataset | Original Samples | Evaluated Non-overlapping Samples |
|---|---:|---:|
| Internal Test | 258696 | 258696 |
| Independent DDoS | 561396 | 561387 |
| Independent Brute Force | 619346 | 606760 |

Nine matching feature hashes were identified in the independent DDoS dataset, while 12,586 matching rows were identified in the independent Brute Force dataset relative to the development partitions.

Both complete and non-overlapping external evaluation results were retained.

## Final F1 Results

| Model | Internal Test | Independent DDoS | Independent Brute Force |
|---|---:|---:|---:|
| Python LR | 0.986889 | 0.016913 | 0.000095 |
| C++ LR | 0.986889 | 0.016913 | 0.000095 |
| Sklearn LR | 0.989606 | 0.016994 | 0 |
| Random Forest | 0.999768 | 0.017102 | 0 |
| XGBoost | 0.999852 | 0.019549 | 0 |
| RF No TCP Window | 0.994572 | 0.073777 | 0 |
| XGB No TCP Window | 0.994970 | 0.420693 | 0 |
| XGB Top 10 | 0.999810 | 0.019549 | 0 |

## Internal Evaluation

XGBoost achieved the strongest internal classification performance, with an accuracy of 99.9876% and 32 classification errors.

The ten-feature XGBoost variant retained near-baseline performance, producing 41 classification errors.

Seven of the eight models achieved slightly higher F1 scores on the internal test partition than on the validation partition.

## Independent DDoS Evaluation

The independent dataset contained HOIC and LOIC-UDP attacks, neither of which appeared in the training data.

All models demonstrated substantial generalization limitations.

Removing initial TCP window features increased XGBoost attack recall from approximately 0.99% to 26.64%.

Logistic regression models retained high ROC-AUC values despite low recall at the fixed classification threshold.

## Independent Brute Force Evaluation

The independent dataset contained 94,048 SSH-Bruteforce observations and 53 FTP-BruteForce observations.

The independent Python and C++ logistic regression implementations each detected five attack observations.

The remaining models detected no attack observations at the evaluated classification thresholds.

These results demonstrate substantial limitations in generalization to unseen attack families.

## Threshold Evaluation

Validation-selected classification thresholds produced minor improvements in internal F1 scores.

However, they did not meaningfully improve independent attack detection.

No thresholds were optimized using the independent test results.

## Main Findings

- Strong internal classification performance does not guarantee cross-day generalization.
- Feature ablation can improve generalization under particular distribution shifts.
- Reduced-feature models can preserve strong internal performance.
- Ranking performance and fixed-threshold classification performance can differ substantially.
- Training data diversity is important for network intrusion detection.

## Limitations

- Training data contained only two attack types.
- Independent capture days originated from the same redistributed benchmark dataset.
- Capture-day differences and attack-type differences cannot be fully separated.
- Feature hash comparisons do not establish session-level independence.
- FTP attack observations were limited.
- The C++ model was evaluated using its exported parameters in Python.
- Observed generalization failures cannot be attributed exclusively to classical overfitting.

## Conclusion

The project demonstrates the importance of evaluating machine learning classifiers beyond random internal dataset partitions.

Although the models achieved strong internal performance, their limitations under independent evaluation prevent claims of production readiness.

Future work should investigate diverse training environments, capture-day-based validation, independent threshold selection, and methods for detecting previously unseen attacks.