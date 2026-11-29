# Data Preprocessing

## Data Cleaning

The original development dataset contained 1,726,433 records.

A total of 259 conflicting records were quarantined, and 1,535 redundant records were removed.

The cleaned dataset contains 1,724,639 records.

Original Parquet files were preserved without modification.

## Dataset Splitting

Stratified random sampling was performed using the original attack labels and a random seed of 42.

| Partition | Samples | Ratio |
|---|---:|---:|
| Training | 1,207,247 | 70% |
| Validation | 258,696 | 15% |
| Internal Test | 258,696 | 15% |

## Feature Preparation

- Original numerical features: 77.
- Removed constant features: 10.
- Standardized numerical features: 66.
- One-hot encoded protocol features: 3.
- Final model features: 69.

The protocol encoder and standardization parameters were fitted exclusively on the training partition.

Potential sentinel values of -1 were preserved.

## Numerical Representation

The primary numerical representation is float64 in Python and double in C++.

Binary labels are represented using unsigned 8-bit integers.

## Leakage Prevention

- Duplicate feature vectors were investigated and removed.
- Conflicting records were stored separately.
- Internal partitions have no shared record indices.
- No matching feature fingerprints were detected between transformed internal partitions.
- Feature selection and scaling parameters were based on training data.
- DDoS2 remains reserved for independent evaluation.

## Data Export

Processed arrays were exported in NumPy format.

Preprocessing parameters were exported in JSON format.

Source information was preserved in Parquet metadata files.

All exported arrays were successfully reloaded and verified.

## Limitations

Preliminary exploratory analysis was conducted on the complete development dataset.

Random stratified splitting does not guarantee temporal or connection-level independence.

Removing conflicting records may simplify the primary classification task.

The absence of matching feature fingerprints does not eliminate all possible forms of data leakage.
