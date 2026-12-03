# ML-Based Network Attack Detection: A Comparative Implementation

![Python](https://img.shields.io/badge/Python-3.14-blue)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Experiments-Completed-green)
[![Continuous Integration](https://github.com/ParniyaSarparastpour/ml-network-intrusion-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/ParniyaSarparastpour/ml-network-intrusion-detection/actions/workflows/ci.yml)

## Overview

An academic machine learning and network security project investigating the computational efficiency, predictive performance, robustness, explainability, and generalization of network intrusion detection models.

The project combines independent Logistic Regression implementations in Python and C++ with scikit-learn, Random Forest, and XGBoost classifiers.

Beyond conventional classification metrics, the study investigates whether strong internal performance translates into reliable detection of previously unseen attack types.

**The central finding is that near-perfect internal classification performance does not guarantee reliable cross-day generalization.**

## Project Highlights

- Independent Logistic Regression implementations in Python and C++17.
- Analytical and numerical gradient verification.
- Controlled cross-language benchmarking with identical training permutations.
- Evaluation of eight trained model implementations and variants.
- Leakage-aware preprocessing and duplicate management.
- SHAP and permutation-based model explainability.
- Feature redundancy analysis and reduced-feature models.
- Controlled numerical robustness experiments.
- Independent evaluation on two previously unseen capture days.
- Automated software testing using pytest, CMake, CTest, and GitHub Actions.

## Research Questions

1. Can independent Python and C++ implementations produce numerically equivalent predictions?
2. How do the implementations differ in computational efficiency and memory consumption?
3. How do linear and tree-based models compare in attack detection performance?
4. Can feature reduction preserve predictive performance?
5. How sensitive are the models to controlled feature perturbations?
6. Does strong internal performance generalize to unseen attack types?

## Dataset

The experiments use four redistributed Parquet files derived from CSE-CIC-IDS2018.

| Capture | Date | Original Rows | Purpose |
|---|---|---:|---|
| Botnet | 2018-03-02 | 771,587 | Development |
| DDoS1 | 2018-02-20 | 954,846 | Development |
| DDoS2 | 2018-02-21 | 561,396 | Independent evaluation |
| Brute Force | 2018-02-14 | 619,346 | Independent evaluation |
| Total | | 2,907,175 | |

The development data was cleaned and partitioned into training, validation, and internal test sets.

| Partition | Samples |
|---|---:|
| Training | 1,207,247 |
| Validation | 258,696 |
| Internal test | 258,696 |

Preprocessing included duplicate management, label conflict removal, training-only standardization, constant feature removal, and protocol encoding.

The resulting baseline models use 69 input features.

Dataset sources:

- [Official CSE-CIC-IDS2018 dataset](https://www.unb.ca/cic/datasets/ids-2018.html)
- [AWS Open Data Registry](https://registry.opendata.aws/cse-cic-ids2018/)
- [Redistributed Parquet files](https://github.com/Sami813/CyberXAI-CSE-IDS2018./releases/tag/dataset-v1)

All four downloaded files were checked using SHA-256 hashes. Raw and processed datasets are excluded from version control.

The equivalence of the redistributed files to the original dataset has not been independently established.

See [Dataset Provenance](docs/dataset_provenance.md) and [Data Preprocessing](docs/preprocessing.md).

## Experimental Methodology

The experimental pipeline consists of:

1. Dataset acquisition and exploratory analysis.
2. Data cleaning and leakage-aware partitioning.
3. Training-only preprocessing.
4. Independent Python and C++ Logistic Regression implementation.
5. Numerical verification and controlled benchmarking.
6. Random Forest and XGBoost training.
7. Model comparison and explainability.
8. Feature ablation and robustness analysis.
9. Frozen-model internal and independent evaluation.

## Cross-Language Benchmark

The controlled benchmark used identical data, initialization, hyperparameters, training permutations, and single-threaded numerical computation.

Twenty independent training runs and ten paired numerical comparisons were completed across sample and full dataset experiments.

### Full Dataset Results

| Metric | Python | C++ |
|---|---:|---:|
| Mean training time | 84.022 s | 68.561 s |
| Median training time | 69.296 s | 67.741 s |
| Mean prediction time | 28.964 ms | 23.494 ms |
| Mean peak memory | 893.881 MiB | 790.988 MiB |
| Non-empty core source lines | 146 | 697 |

The C++ implementation used approximately 11.5% less peak memory. Its median training time was approximately 2.2% lower.

Both implementations produced identical binary predictions in all controlled comparisons.

Maximum observed numerical differences:

- Model parameters: approximately 1.02e-14.
- Training history: approximately 3.10e-14.
- Prediction probabilities: approximately 6.83e-15.

![Training Time Comparison](results/figures/benchmark_training_time.png)

![Peak Memory Comparison](results/figures/benchmark_peak_memory.png)

These results describe the specific implementations and experimental environment rather than universal programming language superiority. Source code size is treated as an implementation complexity indicator, not a direct measurement of developer productivity.

[Detailed Benchmark Methodology](docs/python_cpp_comparison.md)

## Final Internal Test Results

All eight models were evaluated on 258,696 previously unused internal test observations at a fixed classification threshold of 0.5.

| Model | Accuracy (%) | F1-score | False Positives | False Negatives |
|---|---:|---:|---:|---:|
| XGBoost | 99.9876 | 0.999852 | 19 | 13 |
| XGB Top 10 | 99.9842 | 0.999810 | 23 | 18 |
| Random Forest | 99.9807 | 0.999768 | 35 | 15 |
| XGB No TCP Window | 99.5806 | 0.994970 | 428 | 657 |
| RF No TCP Window | 99.5470 | 0.994572 | 579 | 593 |
| Scikit-learn LR | 99.1248 | 0.989606 | 2,079 | 185 |
| Python LR | 98.8921 | 0.986889 | 2,769 | 97 |
| C++ LR | 98.8921 | 0.986889 | 2,765 | 101 |

![Internal Test Comparison](results/figures/final_internal_test_comparison.png)

The internal test partition originated from the same capture days as the development data. These results do not establish generalization to independent network environments.

## Independent Generalization

The trained models and preprocessing parameters were frozen before final evaluation.

Two additional capture days containing unseen attack types were evaluated without model retraining or preprocessing refitting.

The primary independent results exclude observations with matching processed feature hashes in the development partitions.

### Final F1 Comparison

| Model | Internal Test | Independent DDoS | Independent Brute Force |
|---|---:|---:|---:|
| Python LR | 0.986889 | 0.016913 | 0.000095 |
| C++ LR | 0.986889 | 0.016913 | 0.000095 |
| Scikit-learn LR | 0.989606 | 0.016994 | 0 |
| Random Forest | 0.999768 | 0.017102 | 0 |
| XGBoost | 0.999852 | 0.019549 | 0 |
| RF No TCP Window | 0.994572 | 0.073777 | 0 |
| XGB No TCP Window | 0.994970 | 0.420693 | 0 |
| XGB Top 10 | 0.999810 | 0.019549 | 0 |

![Final Generalization Comparison](results/figures/final_generalization_comparison.png)

![Attack-Specific Generalization](results/figures/final_attack_generalization.png)

The experiments revealed substantial generalization limitations:

- All models performed strongly on known attack types.
- Unseen LOIC-UDP attacks were detected with high recall.
- Detection of unseen HOIC attacks was substantially weaker.
- Removing initial TCP window features increased XGBoost recall on the independent DDoS dataset from approximately 0.99% to 26.64%.
- The independent Logistic Regression implementations each detected only five of 94,101 Brute Force attack observations.
- Previously selected validation thresholds did not resolve independent generalization failures.

These findings emphasize the importance of training data diversity and independent evaluation.

[Detailed Final Evaluation](docs/final_evaluation.md)

## Model Explainability

SHAP and permutation importance were used to investigate the behavior of Random Forest and XGBoost.

The analysis identified dependencies on packet length statistics, TCP window characteristics, packet flags, and timing-related features.

Global feature importance and individual misclassification cases were investigated.

![XGBoost SHAP Summary](results/figures/shap_xgboost_summary.png)

[Explainability Documentation](docs/model_explainability.md)

## Feature Reduction

A reduced XGBoost model was trained using only ten selected input features.

| Metric | Full XGBoost | Reduced XGBoost |
|---|---:|---:|
| Features | 69 | 10 |
| Observed training time | 25.750 s | 7.098 s |
| Internal test F1 | 0.999852 | 0.999810 |
| Internal test errors | 32 | 41 |

Feature reduction removed approximately 85.5% of the input features while preserving near-baseline internal classification performance.

However, feature reduction did not resolve generalization to all unseen attack types.

![Feature Ablation](results/figures/feature_ablation_full_comparison.png)

[Feature Ablation Documentation](docs/feature_ablation.md)

## Robustness Analysis

Eight trained model implementations were evaluated under three controlled feature perturbation protocols:

- Additive Gaussian noise.
- Random feature masking.
- Relative timing perturbations.

The experiments included 240 perturbed evaluations using three random seeds.

The independent Logistic Regression implementations demonstrated stronger resistance to additive numerical noise and feature masking. Tree-based models retained stronger performance under the tested relative timing perturbations.

![Model Robustness](results/figures/model_robustness_comparison.png)

![Relative Timing Noise](results/figures/robustness_relative_noise.png)

These experiments represent controlled feature perturbations rather than realistic network simulations or formal adversarial robustness guarantees.

[Robustness Documentation](docs/model_robustness.md)

## Repository Structure

```text
ml-network-intrusion-detection/
    .github/workflows/    Automated testing
    cpp/
        include/          C++ headers
        src/              C++ implementations
        tests/            C++ tests
    python/               Python implementations and utilities
    notebooks/            Research experiments
    tests/                Python unit tests
    data/
        raw/              Downloaded datasets (ignored)
        processed/        Processed datasets (ignored)
    results/
        metrics/          Experimental reports
        figures/          Research visualizations
        models/           Saved trained models
    docs/                 Technical documentation
    CMakeLists.txt
    requirements.txt
    requirements-ci.txt
    LICENSE
    README.md
```

## Getting Started

The documented experimental environment uses Windows 11, Python 3.14, and MSVC with C++17 support.

### Clone the Repository

```powershell
git clone https://github.com/ParniyaSarparastpour/ml-network-intrusion-detection.git

cd ml-network-intrusion-detection
```

### Configure Python

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

python -m pip check
```

### Download and Verify the Datasets

```powershell
python python/download_dataset.py
```

The acquisition utility verifies SHA-256 checksums, validates known file sizes, skips verified files, and handles incomplete downloads using temporary files.

### Run the Research Notebooks

```powershell
python -m notebook
```

| Notebook | Purpose |
|---|---|
| 01_exploratory_data_analysis.ipynb | Dataset exploration |
| 02_data_preprocessing.ipynb | Cleaning and preprocessing |
| 03_logistic_regression_from_scratch.ipynb | Python Logistic Regression |
| 04_random_forest.ipynb | Random Forest experiments |
| 05_xgboost.ipynb | XGBoost experiments |
| 06_model_comparison.ipynb | Comparative evaluation |
| 07_model_explainability.ipynb | SHAP and permutation importance |
| 08_feature_ablation.ipynb | Feature reduction |
| 09_model_robustness.ipynb | Robustness experiments |
| 10_final_evaluation.ipynb | Final independent evaluation |

Run the preprocessing notebook before the model experiments.

The model comparison notebook also requires C++ results. Follow the linked C++ documentation before proceeding with comparative evaluation.

Saved models and published reports are included to support inspection of the completed experiments.

Only load serialized joblib models from trusted sources.

## C++ Build

Use an x64 Visual Studio Developer Command Prompt from the repository root.

```cmd
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON

cmake --build build --config Release --parallel 2
```

See [C++ Logistic Regression Implementation](docs/logistic_regression_cpp.md) for dataset export, training, model persistence, and integration testing.

See [Python and C++ Comparison](docs/python_cpp_comparison.md) for the controlled benchmark procedure.

## Automated Testing

Python:

```powershell
python -m pytest tests -v
```

C++:

```powershell
ctest --test-dir build -C Release -L unit --output-on-failure
```

The local development verification included:

- 19 successful Python unit tests.
- 14 successful C++ unit test executables.
- Four successful C++ integration test executables.

GitHub Actions provides automated Python and C++ unit testing on Windows and Ubuntu.

The performance benchmarks were conducted on Windows.

## Experimental Environment

| Component | Specification |
|---|---|
| Operating System | Windows 11, 64-bit |
| CPU | Intel Core i3-1005G1 |
| Physical cores | 2 |
| Logical processors | 4 |
| OS-reported RAM | 19.74 GiB |
| Python | 3.14.8 |
| NumPy | 2.5.5 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |
| SHAP | 0.54.1 |
| C++ standard | C++17 |
| C++ compiler | MSVC 19.51.36260 |

Detailed benchmark environment information is available in `results/metrics/benchmark_environment.json`.

## Documentation

- [Dataset Provenance](docs/dataset_provenance.md)
- [Data Preprocessing](docs/preprocessing.md)
- [Python Logistic Regression](docs/logistic_regression_python.md)
- [C++ Logistic Regression](docs/logistic_regression_cpp.md)
- [Cross-Language Benchmark](docs/python_cpp_comparison.md)
- [Random Forest](docs/random_forest.md)
- [XGBoost](docs/xgboost.md)
- [Model Comparison](docs/model_comparison.md)
- [Model Explainability](docs/model_explainability.md)
- [Feature Ablation](docs/feature_ablation.md)
- [Model Robustness](docs/model_robustness.md)
- [Final Evaluation](docs/final_evaluation.md)
- [Development Log](docs/development_log.md)

## Limitations

- Training data contained only two attack types.
- Independent capture days and attack categories changed simultaneously.
- All four files originated from the same redistributed benchmark collection.
- Feature hash comparisons cannot guarantee session-level independence.
- The independent datasets contained relatively few FTP attack observations.
- Controlled perturbations may produce unrealistic network feature combinations.
- Independent C++ classification was evaluated using exported parameters in Python.
- Computational results depend on hardware, software, and implementation choices.
- Generalization failures cannot be attributed exclusively to classical overfitting.

The evaluated models are research prototypes rather than production-ready intrusion detection systems.

## Future Work

- Training with more diverse attack families and capture environments.
- Capture-day-based validation.
- Independent threshold calibration.
- Open-set recognition and anomaly detection.
- Real-world network traffic evaluation.


## Contributors and Research Portfolios

This project was collaboratively developed by:

### Parnia Sarparastpour

- Dataset acquisition, exploration, and preprocessing.
- Independent Python Logistic Regression implementation.
- Random Forest and XGBoost experiments.
- Model comparison and explainability.
- Robustness and independent generalization analysis.

**Profiles and Documentation:**

- [GitHub Profile](https://github.com/ParniyaSarparastpour)
- [Research Portfolio](https://drive.google.com/drive/folders/1FtRLVwI-84XurBJV0zcrs2DnmJt6amHr)

### Amirhossein Goudarzi

- Independent C++ Logistic Regression implementation.
- Matrix operations and binary dataset handling.
- Cross-language numerical verification.
- Computational performance and memory benchmarking.
- Model serialization, automated testing, and build configuration.

**Profiles and Documentation:**

- [GitHub Profile](https://github.com/Amirgz-83)
- [Research Portfolio](https://drive.google.com/drive/folders/1TVQPGc762U7eifwYbsXaxr45KKrOTgXE)

### Academic Research Documentation

Both authors' research portfolios include:

- Individual Research Summary
- Technical Research Report
- Experimental Results and Evaluation
- Academic Research Poster

The Technical Research Report, Experimental Results, and Research Poster are identical across both portfolios and document the collaborative research methodology, technical implementation, experimental findings, and limitations.

The individual Research Summaries highlight each author's specific contributions to the project.

## License

The original source code is distributed under the MIT License.

Third-party datasets, libraries, and external resources remain subject to their respective licenses and terms.

## Acknowledgments

We acknowledge the Communications Security Establishment and the Canadian Institute for Cybersecurity for providing the CSE-CIC-IDS2018 benchmark dataset.

## Conclusion

This project demonstrates the trade-offs between implementation complexity, computational efficiency, predictive performance, robustness, and independent generalization.

Its findings highlight why network intrusion detection systems must be evaluated beyond conventional random dataset partitions before practical reliability can be established.
