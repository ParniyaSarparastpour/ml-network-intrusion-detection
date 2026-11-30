# Logistic Regression from Scratch in C++

## 1. Overview

This component implements binary logistic regression from scratch using C++17 for network intrusion detection.

The implementation provides an independent alternative to the Python implementation and supports numerical verification, performance benchmarking, model persistence, and software testing.

The core algorithm uses the C++ standard library without external machine learning libraries.

## 2. Implementation

The implementation includes:

- Numerically stable sigmoid function.
- Binary cross-entropy loss.
- Analytical gradient calculation.
- L2 regularization.
- Mini-batch gradient descent.
- Reproducible random shuffling.
- Adaptive learning rate reduction.
- Early stopping.
- Best parameter restoration.
- Probability estimation and binary classification.
- Input validation and exception handling.
- Shared training orders for cross-language experiments.

## 3. Project Components

| Component | Responsibility |
|---|---|
| matrix.hpp / matrix.cpp | Contiguous matrix storage and access |
| dataset.hpp / dataset.cpp | Binary dataset loading and validation |
| logistic_regression.hpp / logistic_regression.cpp | Core learning algorithm |
| shared_orders.hpp / shared_orders.cpp | Shared training permutation loading |
| saved_model.hpp / saved_model.cpp | Model persistence and inference |
| train_sample.cpp | Sample-based training |
| train_full.cpp | Full development training |
| benchmark_memory.cpp | Windows process memory measurement |
| benchmark_shared.cpp | Controlled cross-language benchmark |

## 4. Dataset Representation

The processed datasets are exported from Python into a little-endian binary format.

Feature files contain two unsigned 64-bit integers representing the number of rows and columns, followed by row-major Float64 feature values.

Label files contain an unsigned 64-bit sample count followed by unsigned 8-bit binary labels.

The C++ loader converts labels to double-precision values for training.

| Split | Samples | Features |
|---|---:|---:|
| Training | 1,207,247 | 69 |
| Validation | 258,696 | 69 |

Cross-language roundtrip verification confirmed exact agreement for 101,150,067 feature values and 1,465,943 labels.

No numerical differences were detected, and the feature payloads were byte-identical.

The test partition and the external cross-day holdout were not used during these experiments.

## 5. Full Training Configuration

| Parameter | Value |
|---|---:|
| Learning rate | 0.5 |
| Maximum epochs | 100 |
| Batch size | 4096 |
| L2 regularization | 0.000001 |
| Random seed | 42 |
| Early stopping patience | 20 |
| Learning rate patience | 8 |
| Minimum improvement | 0.00001 |
| Minimum learning rate | 0.001 |
| Classification threshold | 0.5 |

The full training experiment completed 100 epochs and 29,500 parameter updates.

## 6. Validation Performance

| Metric | Value |
|---|---:|
| Accuracy | 0.98840338 |
| Precision | 0.97373314 |
| Recall | 0.99916640 |
| F1-score | 0.98628584 |
| ROC-AUC | 0.99881064 |
| Average precision | 0.99725371 |
| False positive rate | 0.01930604 |

### Confusion Matrix

| Actual / Predicted | Benign | Attack |
|---|---:|---:|
| Benign | 147,820 | 2,910 |
| Attack | 90 | 107,876 |

### Attack-Specific Recall

| Attack | Detected | Total | Recall |
|---|---:|---:|---:|
| Bot | 21,585 | 21,661 | 0.99649139 |
| DDoS attacks-LOIC-HTTP | 86,291 | 86,305 | 0.99983778 |

These results describe validation performance rather than final test performance.

## 7. Training and Validation Gap

Training accuracy was approximately 0.98880262, while validation accuracy was approximately 0.98840338.

The observed accuracy gap was approximately 0.00039925.

The small gap indicates similar performance across the cleaned development partitions. However, it does not establish generalization to unseen attack types or independent capture days.

## 8. Threshold Analysis

Classification thresholds between 0.1 and 0.9 were evaluated using the validation partition.

Among the evaluated thresholds, 0.6 produced the highest validation F1-score.

The threshold of 0.5 was retained for the baseline experiments and controlled language comparison.

Threshold selection and operational trade-offs require additional evaluation.

## 9. Model Persistence

The trained model is stored in:

- results/models/logistic_regression_cpp.txt
- results/models/logistic_regression_cpp.json

The text format stores the format identifier, feature count, bias, classification threshold, and model weights.

The JSON metadata preserves additional model information and preprocessing parameters.

Model roundtrip testing confirmed:

- Identical saved and restored parameters.
- Zero probability differences.
- Zero classification differences.
- Unchanged validation accuracy.

The C++ inference implementation currently requires preprocessed feature vectors. Raw network traffic preprocessing is not independently implemented in C++.

## 10. Build Instructions

The project supports CMake and requires a C++17-compatible compiler.

From the repository root:

```
cmake -S . -B build
cmake --build build --config Release
```

Run the independent unit tests:

```
ctest --test-dir build -C Release -L unit --output-on-failure
```

Run local integration tests after preparing the required dataset and model artifacts:

```
ctest --test-dir build -C Release -L integration --output-on-failure
```

Programs using Windows process memory APIs are available only on Windows.

## 11. Software Testing

Local verification completed successfully:

- 14 C++ unit test executables.
- 4 C++ integration test executables.
- 19 Python unit tests.
- 36 supplementary file-validation cases within the C++ test suite.

Tests cover numerical calculations, gradient correctness, training behavior, reproducibility, partial batches, adaptive training, parameter restoration, matrix storage, dataset loading, invalid inputs, shared training orders, and model persistence.

The supplementary validation cases are included within the unit test executables and are not counted as additional CTest executables.

## 12. Continuous Integration

A GitHub Actions workflow is configured to build and test the project on Windows and Linux.

Dataset-dependent integration tests are excluded from the automated workflow to avoid downloading large local datasets.

Successful remote execution has not yet been verified.

## 13. Limitations

- Performance results are based on cleaned development data.
- Final test and independent cross-day evaluation remain pending.
- High validation accuracy does not establish real-world deployment reliability.
- The model requires externally preprocessed features.
- Shared training permutations require separate content verification.
- Binary dataset portability assumes the supported representation and architecture.
- Windows-specific memory benchmarking is not portable to Linux.

## 14. Conclusion

The independent C++ implementation successfully reproduces logistic regression training and inference while providing explicit memory management, validated binary data handling, model persistence, and automated software testing.

Controlled comparison with the Python implementation is documented separately in the cross-language benchmark report.