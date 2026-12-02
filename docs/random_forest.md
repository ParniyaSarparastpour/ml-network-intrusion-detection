# Random Forest for Network Intrusion Detection

## 1. Objective

This experiment investigates Random Forest as a nonlinear machine learning model for binary network intrusion detection and compares its performance with the previously implemented logistic regression models.

The implementation uses the RandomForestClassifier provided by scikit-learn.

## 2. Dataset

The experiment uses the existing cleaned and preprocessed development dataset.

| Partition | Samples | Features |
|---|---:|---:|
| Training | 1,207,247 | 69 |
| Validation | 258,696 | 69 |
| Sample training | 100,000 | 69 |
| Sample validation | 30,000 | 69 |

Sample selection was stratified using the original attack labels.

The final test partition and external cross-day holdout were not accessed during model development.

## 3. Hyperparameter Analysis

The following hyperparameters were investigated:

- Number of trees: 25, 50, 100, 150.
- Maximum depth: 5, 10, 15, 20, unlimited.
- Minimum samples per leaf: 1, 2, 5, 10.
- Maximum candidate features: sqrt, log2, 0.5.
- Class weighting: unweighted and balanced.

Eighteen individual hyperparameter runs and eight combined configurations were evaluated.

Four selected configurations were subsequently evaluated using five random seeds, resulting in twenty stability experiments.

## 4. Random Seed Stability

| Configuration | Mean F1 | Standard deviation | Mean false negatives | Mean tree nodes |
|---|---:|---:|---:|---:|
| A | 0.999209 | 0.000150 | 8.4 | 16,448.0 |
| B | 0.999585 | 0.000022 | 3.4 | 8,624.4 |
| C | 0.999545 | 0.000036 | 4.0 | 8,275.2 |
| G | 0.999561 | 0.000049 | 3.0 | 4,289.8 |

Configuration B was selected because it achieved the highest mean validation F1-score and the lowest observed F1 variability.

Configuration G remains a lightweight alternative.

These comparisons are descriptive and do not establish statistical superiority.

## 5. Selected Hyperparameters

| Parameter | Value |
|---|---|
| n_estimators | 50 |
| max_depth | 15 |
| min_samples_leaf | 1 |
| max_features | 0.5 |
| criterion | gini |
| bootstrap | True |
| class_weight | None |
| random_state | 42 |
| n_jobs | 2 |
| Classification threshold | 0.5 |

## 6. Full Validation Performance

| Metric | Value |
|---|---:|
| Accuracy | 0.9997448743 |
| Precision | 0.9995740425 |
| Recall | 0.9998147565 |
| F1-score | 0.9996943850 |
| ROC-AUC | 0.9999996803 |
| Average precision | 0.9999995533 |
| False positive rate | 0.0003051815 |
| False negative rate | 0.0001852435 |

### Confusion Matrix

| Actual / Predicted | Benign | Attack |
|---|---:|---:|
| Benign | 150,684 | 46 |
| Attack | 20 | 107,946 |

## 7. Attack-Specific Performance

| Attack | Total | Detected | Missed |
|---|---:|---:|---:|
| Bot | 21,661 | 21,644 | 17 |
| DDoS attacks-LOIC-HTTP | 86,305 | 86,302 | 3 |

Bot traffic accounted for 85% of the false negatives.

This finding demonstrates the importance of attack-specific evaluation alongside aggregate classification metrics.

## 8. Training and Validation Gap

Training accuracy was approximately 0.999863.

Validation accuracy was approximately 0.999745.

The accuracy gap was approximately 0.0001184511.

The small internal performance gap does not establish generalization to independent capture days or unseen attack types.

## 9. Threshold Analysis

Nineteen classification thresholds between 0.05 and 0.95 were evaluated.

| Threshold | False positives | False negatives | Total errors |
|---|---:|---:|---:|
| 0.30 | 70 | 8 | 78 |
| 0.40 | 58 | 10 | 68 |
| 0.50 | 46 | 20 | 66 |
| 0.60 | 33 | 23 | 56 |
| 0.70 | 28 | 35 | 63 |

A threshold of 0.6 produced the highest F1-score among the evaluated thresholds.

The default threshold of 0.5 was retained for standardized model comparisons.

## 10. Computational Performance

| Metric | Value |
|---|---:|
| Full training time | 358.8511 seconds |
| Validation prediction time | 1.5905 seconds |
| Initial process memory | 274.74 MiB |
| Observed peak memory | 1,356.91 MiB |
| Additional observed peak memory | 1,082.17 MiB |
| Total tree nodes | 17,730 |
| Total leaves | 8,890 |
| Mean tree depth | 15 |

Memory was measured through periodic process working-set sampling within the notebook environment.

These measurements are descriptive and are not directly comparable with the controlled standalone Python and C++ benchmark.

## 11. Feature Importance

Impurity-based feature importance was calculated across all 69 processed features.

The most important features were:

- Subflow Fwd Bytes.
- Fwd Packets Length Total.
- Init Fwd Win Bytes.
- Avg Bwd Segment Size.
- Flow Duration.

Ten features accounted for approximately 80.9967% of total importance.

Fourteen features were sufficient to reach 90% cumulative importance, while nineteen were sufficient to reach 95%.

Several highly ranked features potentially contain redundant information. Correlation analysis, feature ablation, permutation importance, and SHAP interpretation are required for further investigation.

Impurity-based importance does not establish causal relationships or demonstrate the absence of data leakage.

## 12. Model Persistence

The trained model and its metadata are stored in:

- results/models/random_forest.joblib
- results/models/random_forest_metadata.json

| Metric | Value |
|---|---:|
| Compressed model size | 0.409708 MiB |
| Saving time | 1.839667 seconds |
| Loading time | 0.028031 seconds |
| Maximum probability difference | 2.2204460492503131e-16 |
| Different predicted classes | 0 |

Model reload verification preserved all validation classification decisions.

Joblib files should only be loaded from trusted sources.

## 13. Limitations

- Hyperparameters were selected using a shared internal validation sample.
- Random seed stability does not establish cross-day generalization.
- Related network flows may remain statistically dependent despite exact duplicate removal.
- Impurity-based feature importance is sensitive to feature characteristics and correlation.
- Scikit-learn internally converts tree input features to Float32.
- Notebook memory measurements include runtime overhead and previously allocated objects.
- Final test evaluation and external cross-day experiments remain pending.

## 14. Conclusion

Random Forest substantially reduced internal validation classification errors relative to logistic regression.

However, the near-perfect internal validation performance requires further investigation through independent datasets, unseen attack types, feature ablation, robustness experiments, and explainability analysis.

The model is retained for subsequent comparison with XGBoost and other project baselines.