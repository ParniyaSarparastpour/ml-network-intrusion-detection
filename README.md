# ML-Based Network Attack Detection: A Comparative Implementation

![Python](https://img.shields.io/badge/Python-3.14-blue)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Project Overview

This academic project investigates machine learning-based network intrusion detection through a comparative implementation of Python and C++ using the CSE-CIC-IDS2018 dataset.

The primary objective is to examine the trade-offs between computational performance, predictive accuracy, memory consumption, implementation robustness, and development productivity.

Both implementations will use an equivalent Logistic Regression algorithm under controlled experimental conditions to support a fair and reproducible comparison.

## Research Questions

- **RQ1:** Can independent Python and C++ implementations produce numerically equivalent predictions?
- **RQ2:** How do the implementations differ in execution time, memory consumption, and inference throughput?
- **RQ3:** How effectively does the model detect different categories of network attacks?
- **RQ4:** How well does the model generalize to previously unseen network traffic?
- **RQ5:** What trade-offs exist between computational efficiency and development productivity?

## Dataset

The project uses the CSE-CIC-IDS2018 network intrusion detection dataset, developed through a collaboration between the Communications Security Establishment (CSE) and the Canadian Institute for Cybersecurity (CIC).

The initial experiments will focus on benign network traffic, DDoS attacks, and botnet activity.

Official dataset sources:

- https://www.unb.ca/cic/datasets/ids-2018.html
- https://registry.opendata.aws/cse-cic-ids2018/

Raw and processed datasets are excluded from version control.

### Dataset Acquisition and Verification

The experiments use three redistributed Parquet files
from the CSE-CIC-IDS2018 dataset.

All downloaded files were verified using SHA256 checksums.

Detailed source information, acquisition limitations,
and integrity verification results are documented in
[Dataset Provenance](docs/dataset_provenance.md).

### Automated Dataset Acquisition

To download missing dataset files or verify existing files,
run the following command from the project root:

```bash
python python/download_dataset.py
```

The script provides:

- Automatic dataset directory creation.
- SHA256 checksum verification.
- File size validation.
- Skipping already verified files.
- Temporary file handling for incomplete downloads.
- Error reporting and exit status codes.

Local verification has been successfully tested for all
three dataset files. Fresh automated downloads have not
yet been independently tested.

### Exploratory Data Analysis

The initial exploratory analysis has been completed.

- 2,287,829 selected network flows.
- 1,726,433 development samples.
- 561,396 independent holdout samples.
- 77 numerical input features.
- 10 constant features in the development dataset.
- 129 confirmed binary label conflict groups.

The analysis is available in
[EDA Notebook](notebooks/01_exploratory_data_analysis.ipynb).

Statistical reports and figures are available in
the `results/` directory.

## Planned Methodology

1. Exploratory data analysis.
2. Data cleaning and feature selection.
3. Leakage-aware dataset splitting and feature standardization.
4. Logistic Regression implementation from scratch in Python and C++.
5. Validation against a scikit-learn reference model.
6. Predictive performance evaluation.
7. Computational benchmarking and scalability analysis.
8. Attack-specific evaluation and cross-day generalization.
9. Random Forest and XGBoost baseline comparisons.
10. Explainable AI analysis using SHAP.
11. Implementation robustness testing.
12. Supplementary network traffic analysis using Wireshark.

## Evaluation Metrics

### Machine Learning Performance

- Accuracy
- Precision
- Recall
- F1-score
- PR-AUC
- Confusion matrix
- False positive rate
- False negative rate

### Computational Performance

- Training time
- Inference time
- Peak memory consumption
- Inference throughput
- Scalability

### Development Productivity

- Development effort
- Source lines of code
- Dependency complexity
- Maintainability
- Implementation robustness

## Repository Structure

```
ml-network-intrusion-detection/
├── .github/workflows/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── python/
├── cpp/
│   ├── src/
│   ├── include/
│   └── tests/
├── experiments/
├── tests/
├── results/
│   ├── metrics/
│   └── figures/
├── network/
├── docs/
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Technologies

### Python

- Python 3.14
- NumPy
- Pandas
- PyArrow
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn
- Jupyter Notebook
- pytest

### C++

- C++17
- Microsoft Visual C++ (MSVC)
- CMake
- Standard Template Library (STL)

### Development Tools

- Git and GitHub
- Visual Studio Code
- Visual Studio

## Experimental Environment

Both implementations will be benchmarked on the same computer:

| Component | Specification |
|---|---|
| Operating System | Windows 11 (64-bit) |
| CPU | Intel Core i3-1005G1 |
| Physical Cores | 2 |
| Logical Processors | 4 |
| RAM | 16 GB |
| Python | 3.14.8 |
| C++ Compiler | MSVC 19.51.36260 |

## Contributors

### Parniya Sarparastpour

- Python implementation
- Data preprocessing
- Machine learning and statistical analysis
- Model evaluation

GitHub: [ParniyaSarparastpour](https://github.com/ParniyaSarparastpour)

###  Amirhossein Goudarzi

- C++ implementation
- Computational performance analysis
- Software robustness
- Network security analysis

GitHub: [Amirgz-83](https://github.com/Amirgz-83)

## Project Status

- [x] Development environment configuration
- [x] Repository initialization
- [x] Python dependency installation
- [x] Dataset acquisition and exploration
- [x] Data preprocessing
- [ ] Python model implementation
- [ ] C++ model implementation
- [ ] Numerical equivalence testing
- [ ] Performance benchmarking
- [ ] Security and generalization analysis
- [ ] Explainable AI analysis
- [ ] Network traffic analysis
- [ ] Continuous integration
- [ ] Final technical report

## Results

Experimental results will be published upon completion of the evaluation process.

No performance claims are made at the current development stage.

## License

The original source code of this project is distributed under the MIT License.

Third-party datasets, libraries, and external resources remain subject to their respective licenses and terms.

## Acknowledgments

We acknowledge the Communications Security Establishment and the Canadian Institute for Cybersecurity for providing the CSE-CIC-IDS2018 dataset.



## C++ Implementation

An independent implementation of binary logistic regression using C++17 has been completed.

The implementation includes:

- Numerically stable sigmoid and binary cross-entropy.
- Analytical gradients and L2 regularization.
- Mini-batch gradient descent.
- Adaptive learning rate and early stopping.
- Contiguous matrix storage.
- Validated binary dataset loading.
- Model serialization and inference.
- Cross-language numerical verification.
- Performance and memory benchmarking.
- Automated software testing with CMake and CTest.

## Cross-Language Benchmark

A controlled comparison between the Python and C++ implementations was conducted using identical datasets, initial parameters, hyperparameters, and training permutations.

The experiment included 20 independent training runs and 10 paired numerical comparisons.

### Validation Accuracy

| Dataset | Python | C++ |
|---|---:|---:|
| Sample | 98.2200% | 98.2200% |
| Full | 98.8388% | 98.8388% |

### Full Dataset Performance

| Metric | Python | C++ |
|---|---:|---:|
| Mean training time | 84.022 s | 68.561 s |
| Median training time | 69.296 s | 67.741 s |
| Mean prediction time | 28.964 ms | 23.494 ms |
| Mean peak memory | 893.881 MiB | 790.988 MiB |
| Non-empty core source lines | 146 | 697 |

Both implementations produced identical binary predictions in all controlled comparisons.

The results describe specific implementation trade-offs rather than universal programming language superiority.

### Training Time Comparison

![Training Time](results/figures/benchmark_training_time.png)

### Prediction Time Comparison

![Prediction Time](results/figures/benchmark_prediction_time.png)

### Peak Memory Comparison

![Peak Memory](results/figures/benchmark_peak_memory.png)

### Training Time Variability

![Training Variability](results/figures/benchmark_training_variability.png)

### Core Source Code Size

![Source Code Size](results/figures/benchmark_code_size.png)

## Building the C++ Implementation

Requirements:

- C++17-compatible compiler
- CMake 3.20 or newer

From the repository root:

```
cmake -S . -B build
cmake --build build --config Release
```

## Software Testing

Run the Python unit tests:

```
python -m pytest tests -v
```

Run the C++ unit tests:

```
ctest --test-dir build -C Release -L unit --output-on-failure
```

Local verification results:

- Python unit tests: 19 passed.
- C++ unit test executables: 14 passed.
- C++ integration test executables: 4 passed.

GitHub Actions is configured for automated testing on Windows and Linux.

[![Continuous Integration](https://github.com/ParniyaSarparastpour/ml-network-intrusion-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ParniyaSarparastpour/ml-network-intrusion-detection/actions/workflows/ci.yml)

## Additional Documentation

- [C++ Logistic Regression Implementation](docs/logistic_regression_cpp.md)
- [Controlled Python and C++ Comparison](docs/python_cpp_comparison.md)
- [Python Logistic Regression Implementation](docs/logistic_regression_python.md)
- [Dataset Provenance](docs/dataset_provenance.md)
- [Data Preprocessing](docs/preprocessing.md)
- [Development Log](docs/development_log.md)

## Current Research Status

The independent logistic regression implementations, numerical verification, controlled benchmarking, and local software testing have been completed.

Further work includes tree-based machine learning models, explainability, robustness analysis, final test evaluation, and cross-day generalization.

All reported classification results currently describe validation performance.

## Random Forest

A Random Forest classifier was developed using scikit-learn.

The experimental procedure included individual hyperparameter sensitivity analysis, combined configurations, random seed stability experiments, full model training, and model persistence verification.

### Full Validation Results

| Metric | Value |
|---|---:|
| Accuracy | 99.9745% |
| Precision | 99.9574% |
| Recall | 99.9815% |
| F1-score | 0.999694 |
| False positives | 46 |
| False negatives | 20 |

### Feature Importance

![Random Forest Feature Importance](results/figures/random_forest_feature_importance.png)

### Confusion Matrix

![Random Forest Confusion Matrix](results/figures/random_forest_full_confusion_matrix.png)

Detailed experimental methodology and limitations are documented in [Random Forest Documentation](docs/random_forest.md).

These results describe internal validation performance. Independent cross-day generalization and final test evaluation remain pending.

## XGBoost

An XGBoost classifier was trained and evaluated using the same development partitions as Random Forest and logistic regression.

| Metric | Value |
|---|---:|
| Validation accuracy | 99.9818% |
| F1-score | 0.999782 |
| False positives | 35 |
| False negatives | 12 |
| Training time | 25.7501 seconds |

![XGBoost Evaluation](results/figures/xgboost_full_evaluation.png)

Detailed methodology and limitations are available in the [XGBoost Documentation](docs/xgboost.md).

These results describe internal validation performance rather than independent test performance.