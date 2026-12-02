# Project Development Log

## Day 01 — Environment Setup and Repository Initialization

### Objective

Establish a reproducible development environment and a collaborative repository for a comparative study of Python and C++ implementations of machine learning-based network intrusion detection.

### Hardware Environment

- Operating System: Windows 11 (64-bit)
- Processor: Intel Core i3-1005G1
- Physical CPU Cores: 2
- Logical Processors: 4
- RAM: 16 GB
- Experimental Platform: Shared computer

### Software Environment

- Python 3.14.8
- pip 26.3
- Git 2.56.0
- Visual Studio Code 1.140.0
- Microsoft Visual C++ Compiler 19.51.36260
- CMake 4.3.1-msvc1
- Jupyter Notebook 7.6.5

### Completed Tasks

- Created an isolated Python virtual environment.
- Installed and verified the required machine learning libraries.
- Initialized a shared GitHub repository.
- Configured repository collaboration.
- Connected the local project to the remote repository.
- Verified Python package dependencies.
- Configured the first contributor's Git identity.

### Technical Decisions

- Both implementations will be evaluated on the same hardware.
- Python and C++ will use equivalent Logistic Regression algorithms for the primary comparison.
- Dataset files and private credentials will not be committed to the public repository.
- Dependency versions will be recorded to support reproducibility.

### Next Steps

- Finalize contributor identity configuration.
- Establish the project directory structure.
- Validate C++ compilation and execution.
- Verify the Jupyter Notebook environment.
- Acquire and inspect the CSE-CIC-IDS2018 dataset.

## Phase 02 — Dataset Acquisition and Exploratory Data Analysis

### Completed Tasks

- Resolved dataset acquisition limitations.
- Acquired three Parquet dataset files.
- Verified all three SHA256 checksums.
- Established development and independent holdout datasets.
- Investigated schema and numerical data type inconsistencies.
- Analyzed original and binary class distributions.
- Conducted comprehensive development dataset quality checks.
- Identified constant features and potential sentinel values.
- Detected cross-file redundancy and conflicting labels.
- Verified duplicate feature vectors through direct numerical comparison.
- Generated 13 statistical reports and two scientific figures.

### Key Findings

- Development dataset: 1,726,433 samples.
- Independent holdout dataset: 561,396 samples.
- Numerical features: 77.
- Data type inconsistencies: 21 columns.
- Missing values: 0.
- Infinite values: 0.
- Constant features: 10.
- Confirmed duplicate feature groups: 1,664.
- Confirmed repeated feature rows: 1,665.
- Confirmed cross-file feature groups: 1,538.
- Confirmed binary label conflict groups: 129.
- Conflicting records: 259.

### Technical Decisions

- Preserve original dataset files.
- Use float64 and double for the primary language comparison.
- Preserve potential sentinel values during initial preprocessing.
- Quarantine conflicting records for separate robustness evaluation.
- Prevent exact duplicate feature vectors from crossing internal experimental partitions.
- Fit feature selection and scaling parameters exclusively on training data.
- Reserve DDoS2 for independent evaluation.

### Next Steps

- Implement reproducible data preprocessing.
- Resolve duplicate records and label conflicts.
- Create training, validation, and internal test partitions.
- Encode categorical features.
- Standardize numerical features.
- Prepare equivalent input data for Python and C++.
- Implement Logistic Regression from scratch.

### Reproducible Dataset Acquisition

Implemented a standalone dataset acquisition and
integrity verification script using Python standard
library modules.

Validation results:

- Python syntax validation: Passed.
- Verified dataset files: 3/3.
- File size verification: Passed.
- SHA256 verification: Passed.
- Existing file detection: Passed.
- Exit code: 0.

Fresh automated downloads and interrupted download
recovery remain untested.

## Phase 03 - Data Preprocessing

### Completed Tasks

- Development dataset integration.
- Numerical schema harmonization.
- Conflicting record quarantine.
- Duplicate removal.
- Binary label encoding.
- Stratified 70/15/15 splitting.
- Training-based feature selection.
- Protocol one-hot encoding.
- Numerical feature standardization.
- Final feature fingerprint verification.
- Processed dataset export.
- Exported array validation.

### Results

- Clean development records: 1,724,639.
- Final input features: 69.
- Cross-partition fingerprint matches: 0.
- Exported files: 15.
- Total processed data size: 1084.03 MiB.

### Next Phase

Mathematical foundations and manual implementation
of Logistic Regression in Python and C++.


## Phase 04 - Python Logistic Regression

### Completed Tasks

- Mathematical foundations of logistic regression.
- Numerically stable implementation.
- Analytical gradient verification.
- Mini-batch gradient descent.
- Hyperparameter experiments.
- Adaptive learning rate and early stopping.
- Reference estimator comparison.
- Full training partition training.
- Runtime and memory monitoring.
- Model serialization and reload verification.
- Standalone Python module.
- Automated unit testing.

### Results

- Training samples: 1,207,247.
- Input features: 69.
- Validation accuracy: 98.8388%.
- Validation recall: 99.9166%.
- Validation F1: 98.6268%.
- Maximum gradient error: 7.575884e-12.
- Notebook and module parameter differences: 0.

### Next Phase

C++17 implementation and controlled
cross-language benchmarking.


## C++ Implementation and Cross-Language Benchmarking

**Contributor:** Amirhossein Goudarzi

### Completed Work

- Implemented binary logistic regression independently in C++17.
- Implemented stable numerical operations and analytical gradients.
- Added mini-batch training, L2 regularization, adaptive learning rates, and early stopping.
- Developed contiguous matrix storage and binary dataset loading.
- Verified exact data transfer between Python and C++.
- Trained sample-based and full development models.
- Evaluated validation metrics, attack-specific recall, and classification thresholds.
- Implemented model persistence and verified restored predictions.
- Generated shared training permutations for controlled experiments.
- Verified numerical equivalence between Python and C++.
- Completed twenty controlled benchmark runs and ten paired numerical comparisons.
- Measured training time, prediction time, peak working-set memory, and throughput.
- Generated statistical reports and comparison figures.
- Evaluated core source code size and qualitative development considerations.
- Added invalid-input and corrupted-file tests.
- Configured CMake and CTest.
- Successfully executed fourteen C++ unit test executables, four C++ integration test executables, and nineteen Python unit tests locally.
- Configured a Windows and Linux GitHub Actions workflow.

### Main Findings

Both controlled implementations produced identical predicted classes. The maximum observed probability difference was approximately 6.83e-15.

The C++ implementation consumed less peak working-set memory in both benchmark conditions. Training and prediction performance depended on dataset size and execution variability.

### Remaining Work

- Verify GitHub Actions execution remotely.
- Complete the remaining machine learning models.
- Perform final test evaluation and cross-day generalization experiments.
- Complete robustness and explainability analyses.

The final test partition and external cross-day holdout remain unused.


### Continuous Integration Verification

The first GitHub Actions workflow run associated with commit `8717511` completed successfully.

All four jobs passed:

- Python unit tests on Windows.
- Python unit tests on Ubuntu.
- C++ unit tests on Windows.
- C++ unit tests on Ubuntu.

Total workflow duration: 52 seconds.

The initial workflow reported four Node.js 20 deprecation warnings. These warnings did not affect the successful test results.

The workflow action versions were subsequently updated to support Node.js 24.


## Random Forest Implementation and Evaluation

**Contributor:** Parniya Sarparastpour

### Completed Work

- Studied decision trees and Gini impurity.
- Implemented a synthetic decision tree demonstration.
- Trained a baseline Random Forest classifier.
- Investigated five hyperparameters through eighteen individual experimental runs.
- Evaluated eight combined hyperparameter configurations.
- Completed twenty random seed stability experiments.
- Selected the final configuration based on validation performance and stability.
- Trained the selected model on 1,207,247 development training samples.
- Evaluated the model on 258,696 validation samples.
- Measured training time, prediction time, and process memory.
- Analyzed training-validation performance gaps.
- Evaluated attack-specific recall and classification thresholds.
- Generated ROC and precision-recall curves.
- Analyzed impurity-based feature importance and importance concentration.
- Serialized the trained model and verified restored predictions.
- Generated numerical reports and research figures.

### Main Findings

The full Random Forest model achieved a validation accuracy of approximately 99.9745% and an F1-score of 0.999694.

At the default threshold, the model produced 46 false positives and 20 false negatives.

The saved model preserved all validation classification decisions after reloading.

Feature importance was strongly concentrated among a limited number of processed network traffic features.

### Remaining Work

- XGBoost implementation and evaluation.
- Reference logistic regression comparison.
- Correlation and feature ablation analysis.
- SHAP and permutation importance.
- Robustness and independent cross-day evaluation.
- Evaluation using additional unseen capture days.
- Final test evaluation.

The final test partition and external cross-day holdout remain unused.


## XGBoost Implementation and Evaluation

**Contributor:** Parniya Sarparastpour

- Evaluated eight hyperparameter configurations.
- Completed six random seed stability experiments.
- Selected configuration C and trained the full development model.
- Evaluated classification performance and attack-specific recall.
- Measured training time, prediction time, and process memory.
- Analyzed gain-based feature importance.
- Serialized the model and verified identical restored predictions.

The model achieved approximately 99.9818% validation accuracy with 35 false positives and 12 false negatives.

Independent datasets and the final test partition remain unused.


## Comparative Model Evaluation

**Contributor:** Parniya Sarparastpour

- Trained and verified the reference logistic regression classifier.
- Compared five model implementations using identical validation data.
- Evaluated attack-specific detection performance.
- Compared regularized objectives and gradient norms.
- Measured prediction throughput and serialized model sizes.
- Investigated classification threshold trade-offs.

XGBoost achieved the highest internal validation F1-score, while the independent Python logistic regression achieved the highest observed prediction throughput among the Python-based implementations.

Independent evaluation remains pending.

## Model Explainability

**Contributor:** Parniya Sarparastpour

- Computed global SHAP explanations for Random Forest and XGBoost.
- Verified SHAP additivity.
- Evaluated permutation feature importance.
- Investigated eight local predictions.
- Generated waterfall plots for four classification errors.
- Compared native, SHAP, and permutation importance rankings.

The analysis identified substantial dependencies on packet length statistics and TCP window features.

Feature ablation and independent generalization experiments remain pending.


## Feature Correlation and Ablation Analysis

**Contributor:** Parniya Sarparastpour

- Identified 50 highly correlated feature pairs.
- Confirmed seven redundant features across the complete training partition.
- Completed twelve sample-based feature ablation experiments.
- Trained three supplementary models on the complete development training partition.
- Verified persistence of all supplementary models.
- Developed a ten-feature XGBoost variant retaining near-baseline validation performance.

The experiments confirmed substantial model dependence on initial TCP window features.

Independent evaluation will investigate whether removing these features improves generalization.

## Model Robustness Analysis

**Contributor:** Parniya Sarparastpour

- Evaluated eight trained model implementations.
- Completed 240 controlled perturbation evaluations.
- Investigated Gaussian noise, random feature masking, and relative timing perturbations.
- Compared robustness across baseline and reduced-feature models.
- Identified substantial differences between perturbation protocols.

The independent logistic regression implementations demonstrated strong resistance to additive numerical noise and feature masking.

Tree-based classifiers retained strong performance under relative timing perturbations despite their sensitivity to independent additive noise.

Independent generalization evaluation remains pending.

## Final Evaluation and Generalization

**Contributor:** Parniya Sarparastpour

- Evaluated eight frozen model implementations on the untouched internal test partition.
- Completed independent DDoS and Brute Force evaluations.
- Investigated feature overlap across dataset partitions.
- Compared attack-specific detection performance.
- Evaluated previously selected classification thresholds.
- Verified model and preprocessing integrity.
- Generated fourteen evaluation reports and four figures.

The experiments demonstrated substantial differences between internal classification performance and independent generalization.

All planned model training and evaluation experiments have been completed.