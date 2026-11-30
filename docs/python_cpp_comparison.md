# Controlled Comparison of Python and C++ Logistic Regression

## 1. Research Objective

The objective of this experiment is to compare independent Python and C++ implementations of logistic regression for binary network intrusion detection.

The comparison considers:

- Numerical equivalence.
- Classification performance.
- Training time.
- Prediction time.
- Peak process memory.
- Training throughput.
- Source code size and development considerations.

## 2. Experimental Environment

| Component | Specification |
|---|---|
| Operating system | Windows 11, 64-bit |
| Processor | Intel Core i3-1005G1 |
| Physical cores | 2 |
| Logical cores | 4 |
| Available system RAM | 19.745 GiB |
| Python | 3.14.8 |
| NumPy | 2.5.5 |
| OpenBLAS | 0.3.34.237.2 |
| C++ compiler | MSVC 19.51.36260 |
| C++ standard | C++17 |
| Compiler optimization | /O2 /fp:precise |

The Python numerical backend was restricted to one computational thread. The C++ training implementation uses a single-threaded calculation loop.

## 3. Experimental Protocol

Both implementations use the same:

- Training and validation samples.
- Feature representation.
- Float64 numerical precision.
- Initial weights and bias.
- Learning rate.
- L2 regularization coefficient.
- Mini-batch size.
- Number of epochs.
- Training sample permutations.
- Classification threshold.

| Parameter | Value |
|---|---:|
| Epochs | 100 |
| Learning rate | 0.5 |
| Batch size | 4096 |
| L2 regularization | 0.000001 |
| Threshold | 0.5 |
| Repetitions per condition | 5 |
| Cooldown interval | 10 seconds |

Adaptive learning rate reduction and early stopping were disabled for the controlled experiment.

Both implementations restored the parameters associated with the lowest recorded validation objective.

Each experiment was executed in a separate process. Language execution order alternated between repetitions.

## 4. Dataset Sizes

| Condition | Training samples | Validation samples |
|---|---:|---:|
| Sample | 100,000 | 30,000 |
| Full | 1,207,247 | 258,696 |

Both conditions use 69 processed features.

Twenty training runs and ten paired numerical comparisons were completed successfully.

## 5. Numerical Equivalence

| Quantity | Maximum absolute difference |
|---|---:|
| Model parameters | 1.021405182655e-14 |
| Training history | 3.104461132608e-14 |
| Predicted probabilities | 6.827871601445e-15 |
| Predicted class differences | 0 |

The small floating-point differences are consistent with differences in numerical operation ordering.

Both implementations produced identical binary predictions in all ten paired comparisons.

## 6. Classification Performance

| Dataset | Python accuracy | C++ accuracy |
|---|---:|---:|
| Sample | 0.98220000 | 0.98220000 |
| Full | 0.98838791 | 0.98838791 |

The final full-condition validation objective was approximately 0.0355102662 in both implementations.

These results demonstrate numerical agreement under the selected experimental conditions.

## 7. Training Time

All values are measured in seconds.

| Dataset | Language | Mean | Median | Standard deviation |
|---|---|---:|---:|---:|
| Sample | Python | 6.124168 | 4.784746 | 2.558237 |
| Sample | C++ | 5.623801 | 4.571743 | 2.214570 |
| Full | Python | 84.022112 | 69.295742 | 35.220094 |
| Full | C++ | 68.561279 | 67.741133 | 7.884594 |

The C++ implementation reduced mean training time by 8.17% in the sample condition and 18.40% in the full condition.

Median training time reductions were 4.45% and 2.24%, respectively.

The first Python full-condition run required approximately 146.79 seconds, substantially longer than subsequent runs.

This observation was retained because no exclusion criterion was established before the experiment and its cause was not independently verified.

## 8. Prediction Time

All values are measured in milliseconds.

| Dataset | Python mean | C++ mean |
|---|---:|---:|
| Sample | 2.234 | 3.330 |
| Full | 28.964 | 23.494 |

Python achieved a lower mean prediction time in the sample condition.

C++ achieved a lower mean prediction time in the full condition.

Prediction performance therefore depends on workload size and implementation characteristics.

## 9. Peak Process Memory

All values are measured in MiB.

| Dataset | Python mean | C++ mean |
|---|---:|---:|
| Sample | 107.384380 | 73.378900 |
| Full | 893.881240 | 790.988300 |

The C++ implementation reduced average peak working-set memory by approximately 31.67% in the sample condition and 11.51% in the full condition.

Peak working-set measurements include process initialization, loaded datasets, training allocations, and prediction allocations up to the measurement point.

They do not represent isolated model parameter memory.

## 10. Source Code Size

| Language | Total lines | Non-empty lines |
|---|---:|---:|
| Python | 198 | 146 |
| C++ | 896 | 697 |

The C++ core implementation contains approximately 4.77 times as many non-empty source lines.

The measurement includes the primary Python implementation and the C++ logistic regression header and implementation files.

Supporting matrix, dataset, benchmark, testing, and persistence files are excluded.

The selected files do not provide perfectly equivalent functionality. Consequently, source line counts are descriptive measurements rather than direct measures of developer productivity.

## 11. Development Considerations

Python provides concise numerical operations through NumPy, automatic memory management, and convenient integration with data analysis tools.

C++ provides more explicit control over data representation, memory allocation, type checking, and compiled execution.

The C++ implementation required additional infrastructure for matrix storage, binary data loading, error handling, and build configuration.

Actual development time was not systematically recorded and is therefore not reported as a quantitative research result.

## 12. Generated Results

Numerical reports are available in results/metrics:

- benchmark_environment.json
- benchmark_configuration.json
- benchmark_raw_results.csv
- benchmark_summary.csv
- benchmark_verification.csv
- benchmark_language_comparison.csv
- development_code_size_details.csv
- development_code_size_summary.csv

Figures are available in results/figures:

- benchmark_training_time.png
- benchmark_prediction_time.png
- benchmark_peak_memory.png
- benchmark_training_variability.png
- benchmark_training_throughput.png
- benchmark_code_size.png

## 13. Experimental Limitations

The results compare two specific implementations rather than the programming languages in isolation.

Python delegates numerical operations to compiled and optimized NumPy and OpenBLAS routines, while the C++ implementation uses manually written computational loops.

Memory allocation strategies and input validation procedures are not completely identical.

Operating system scheduling, filesystem caching, CPU frequency, temperature, and background activity were not fully controlled.

Only five repetitions were performed for each experimental condition. Reported comparisons are descriptive, and no statistical significance claim is made.

The training throughput metric counts training sample visits per second, although the measured training time also includes validation and objective evaluation.

Prediction measurements describe batch inference on preprocessed features, not end-to-end live network intrusion detection latency.

Validation results were obtained from cleaned development partitions. Final test performance and cross-day generalization remain to be evaluated.

## 14. Conclusion

The two implementations demonstrated strong numerical equivalence and identical classification decisions under a controlled experimental protocol.

C++ exhibited lower peak process memory in both dataset conditions.

Training time measurements favored C++ on average, although median improvements were substantially smaller and timing variability was considerable.

Prediction speed depended on dataset size.

Python required fewer core source lines, while C++ offered more explicit control over implementation details.

The results support a workload-dependent engineering trade-off rather than universal superiority of either programming language.