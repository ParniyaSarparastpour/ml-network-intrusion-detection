# Model Explainability

## Methodology

Random Forest and XGBoost were investigated using three feature importance methods:

- Native feature importance (MDI and Gain).
- SHAP.
- Permutation importance.

Global SHAP explanations were calculated using 1,000 stratified validation samples. Permutation importance was evaluated using 10,000 validation samples, three repetitions, and ROC-AUC scoring.

## SHAP Verification

| Model | Maximum reconstruction error |
|---|---:|
| Random Forest | 2.220446e-15 |
| XGBoost | 4.768372e-06 |

Both models passed the numerical additivity checks.

Random Forest explanations represent probability contributions, while XGBoost explanations represent raw log-odds contributions.

## Permutation Importance

| Feature | Random Forest | XGBoost |
|---|---:|---:|
| Init Fwd Win Bytes | 0.067598 | 0.029907 |
| Fwd Packets Length Total | 0.000076 | 0.049693 |
| RST Flag Count | 0.000065 | 0.034769 |
| Init Bwd Win Bytes | 0.002262 | 0.000022 |

Values represent the mean decrease in ROC-AUC following feature permutation.

## Local Explanations

Eight validation observations were selected using a reproducible random procedure covering true positives, true negatives, false positives, and false negatives.

Four waterfall plots were generated to investigate incorrect predictions.

## Main Findings

- Both models demonstrated substantial dependence on packet length statistics and initial TCP window features.
- XGBoost exhibited agreement between its highest-ranked SHAP and permutation importance features.
- Random Forest showed differences between importance methods, potentially reflecting correlated or substitutable features.
- Initial forward TCP window size warrants further investigation through feature ablation.

## Limitations

Feature importance does not establish causality or prove data leakage.

Permutation may disrupt realistic relationships between correlated network features.

Local explanations describe individual observations rather than the entire dataset.

Normalized SHAP importance represents relative attribution within each model, not directly equivalent output effects across models.

Independent cross-day evaluation and feature ablation remain pending.