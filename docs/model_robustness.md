# Model Robustness Analysis

## Methodology

Eight trained model implementations were evaluated using 30,000 stratified validation observations without retraining.

Three perturbation protocols were investigated using random seeds 7, 42, and 123:

- Gaussian noise applied to 66 standardized numerical features.
- Random feature masking using training mean replacement.
- Relative timing perturbations applied to 23 timing-related features.

A total of 240 perturbed evaluations and eight clean baseline evaluations were completed.

## Results at Maximum Tested Perturbation Levels

| Model | Clean F1 | Gaussian Noise | Feature Masking | Relative Timing Noise |
|---|---:|---:|---:|---:|
| Python LR | 0.985853 | 0.976236 | 0.921789 | 0.985866 |
| C++ LR | 0.985853 | 0.976236 | 0.921532 | 0.985840 |
| Sklearn LR | 0.988729 | 0.900151 | 0.777070 | 0.988703 |
| Random Forest | 0.999681 | 0.150842 | 0.845961 | 0.995147 |
| XGBoost | 0.999800 | 0.137550 | 0.898471 | 0.999654 |
| RF No TCP Window | 0.994889 | 0.163699 | 0.897455 | 0.973929 |
| XGB No TCP Window | 0.995283 | 0.091117 | 0.869752 | 0.991883 |
| XGB Top 10 | 0.999760 | 0.082081 | 0.865321 | 0.999641 |

## Main Findings

- The independent logistic regression implementations demonstrated greater resistance to Gaussian noise and feature masking under the tested conditions.
- Tree-based classifiers exhibited substantial sensitivity to independent additive numerical perturbations.
- Relative timing perturbations produced substantially smaller performance degradation.
- The ten-feature XGBoost variant retained near-baseline performance under relative timing perturbations.
- Robustness rankings depended on the perturbation protocol.

## Limitations

Independent additive noise can produce unrealistic feature values and disrupt relationships between correlated network statistics.

Relative timing perturbations preserve some relationships between timing features but do not reproduce complete network behavior. Dependent traffic rate features were not recomputed.

The C++ model was evaluated using its saved parameters in Python.

These experiments do not establish adversarial robustness, real-world reliability, or the presence of overfitting.

## Conclusion

Clean validation accuracy alone is insufficient to characterize model robustness. The experimental results demonstrate the importance of perturbation design and complementary independent generalization evaluations.