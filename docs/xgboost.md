# XGBoost for Network Intrusion Detection

## Objective

XGBoost was evaluated as a gradient-boosted tree classifier for binary network intrusion detection using the same development partitions as the previous models.

## Experimental Methodology

Eight hyperparameter configurations were evaluated using 100,000 training samples and 30,000 validation samples.

The two highest-ranked configurations were evaluated using three random seeds. Configuration C achieved the highest mean validation F1-score and was selected for full training.

The identical F1-scores across seeds indicate limited observed variability under this protocol, rather than independent generalization.

## Selected Hyperparameters

| Parameter | Value |
|---|---|
| Number of trees | 100 |
| Maximum depth | 7 |
| Learning rate | 0.1 |
| Subsample | 1.0 |
| Column sampling | 1.0 |
| Minimum child weight | 1 |
| L2 regularization | 1.0 |
| L1 regularization | 0.0 |
| Objective | binary:logistic |
| Tree method | hist |
| Device | CPU |
| Random seed | 42 |
| Computational threads | 2 |
| Classification threshold | 0.5 |

## Full Validation Results

The selected classifier was trained on 1,207,247 samples with 69 processed features and evaluated on 258,696 validation samples.

| Metric | Value |
|---|---:|
| Accuracy | 0.999818 |
| Precision | 0.999676 |
| Recall | 0.999889 |
| F1-score | 0.999782 |
| True negatives | 150,695 |
| False positives | 35 |
| False negatives | 12 |
| True positives | 107,954 |

## Attack-Specific Evaluation

| Attack | Total | Detected | Missed |
|---|---:|---:|---:|
| Bot | 21,661 | 21,652 | 9 |
| DDoS attacks-LOIC-HTTP | 86,305 | 86,302 | 3 |

## Computational Performance

| Metric | Value |
|---|---:|
| Training time | 25.7501 seconds |
| Validation prediction time | 0.3940 seconds |
| Initial process memory | 836.33 MiB |
| Observed peak process memory | 1,386.34 MiB |
| Additional observed peak memory | 550.02 MiB |
| Serialized model size | 0.281760 MiB |

These measurements were obtained within a notebook environment and should not be interpreted as controlled cross-model benchmarks.

## Feature Importance

The three highest-ranked features were:

- Fwd Packets Length Total.
- Bwd Packet Length Mean.
- Fwd IAT Std.

Together, these features accounted for approximately 80.45% of normalized gain-based importance.

Further correlation, feature ablation, and SHAP analyses are required to investigate model dependencies.

## Model Persistence

The trained model and metadata are stored in:

- `results/models/xgboost.ubj`
- `results/models/xgboost_metadata.json`

Reload verification produced zero probability differences and zero classification differences.

## Limitations and Conclusion

XGBoost achieved the highest internal validation performance among the models evaluated so far, while requiring substantially less observed training time than Random Forest.

However, hyperparameter selection used a shared validation partition, and the timing measurements were not obtained through a controlled repeated benchmark.

Independent cross-day evaluation, unseen attack evaluation, robustness analysis, and final test evaluation remain pending.

Near-perfect internal validation performance does not establish real-world generalization.