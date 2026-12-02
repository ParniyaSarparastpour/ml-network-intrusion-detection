# Feature Correlation and Ablation Analysis

## Objective

This experiment investigates feature redundancy, model dependencies, and the feasibility of reduced-feature network intrusion detection models.

## Correlation Analysis

Pearson correlation analysis was performed using 100,000 stratified training samples.

Fifty feature pairs exhibited absolute correlations of at least 0.95.

Seven redundant features were confirmed through exact equality checks across the complete training partition:

- Subflow Fwd Packets
- Subflow Bwd Packets
- Subflow Fwd Bytes
- Avg Fwd Segment Size
- Avg Bwd Segment Size
- SYN Flag Count
- ECE Flag Count

## Sample Ablation Experiments

Six feature configurations were evaluated for Random Forest and XGBoost, resulting in twelve experiments.

Removing exact duplicate features preserved the observed classification metrics of both models.

Removing initial TCP window features increased classification errors from 10 to 172 for Random Forest and from 7 to 124 for XGBoost.

## Full Dataset Experiments

Three supplementary models were trained using all 1,207,247 development training samples.

| Model | Features | Accuracy | F1 | Total Errors |
|---|---:|---:|---:|---:|
| Random Forest baseline | 69 | 0.999745 | 0.999694 | 66 |
| XGBoost baseline | 69 | 0.999818 | 0.999782 | 47 |
| Random Forest without TCP window | 67 | 0.995419 | 0.994511 | 1185 |
| XGBoost without TCP window | 67 | 0.995887 | 0.995066 | 1064 |
| XGBoost Top 10 | 10 | 0.999795 | 0.999755 | 53 |

## Reduced-Feature XGBoost

The ten-feature XGBoost model reduced the input feature count by approximately 85.51%.

Observed training time decreased from 25.7501 seconds to 7.0978 seconds.

Only six additional classification errors were observed relative to the full-feature baseline.

These results demonstrate the potential for feature reduction while maintaining strong internal validation performance.

## Model Persistence

All three supplementary models were serialized and successfully verified after reloading.

Their metadata records the selected feature names, feature indices, preprocessing parameters, and classification threshold.

## Limitations

- Feature selection was informed by previous validation-based SHAP analysis.
- Exact feature equality was verified on the training partition, not independent capture days.
- Training times represent individual runs rather than controlled repeated benchmarks.
- Feature dependence does not establish data leakage.
- Reduced feature count does not necessarily imply equivalent reductions in raw traffic feature extraction costs.
- Independent generalization remains unverified.

## Conclusion

Feature ablation confirmed substantial dependence on initial TCP window features while demonstrating that reduced-feature models can preserve strong internal validation performance.

All baseline and supplementary models are retained for independent evaluation.