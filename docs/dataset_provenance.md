# Dataset Provenance and Integrity

## Original Dataset

- Dataset: CSE-CIC-IDS2018
- Organizations: Communications Security Establishment (CSE) and Canadian Institute for Cybersecurity (CIC)
- Collection year: 2018

## Official Sources

- https://www.unb.ca/cic/datasets/ids-2018.html
- https://registry.opendata.aws/cse-cic-ids2018/

## Actual Acquisition Source

The project initially attempted to acquire the Parquet dataset through Kaggle. However, geographical access restrictions and HTTP 403 errors prevented successful acquisition.

The official AWS CSV files were accessible but required substantially larger downloads.

Consequently, the project acquired three redistributed Parquet files through the CyberXAI GitHub release.

Release tag: dataset-v1

Source:

https://github.com/Sami813/CyberXAI-CSE-IDS2018./releases/tag/dataset-v1

## Selected Dataset Files

| Dataset | Collection Date | Rows | Size (Bytes) |
|---|---|---:|---:|
| Botnet | 2018-03-02 | 771587 | 83481543 |
| DDoS1 | 2018-02-20 | 954846 | 89492377 |
| DDoS2 | 2018-02-21 | 561396 | 33448003 |

## SHA256 Integrity Verification

### Botnet

4cd82632e2934593f73bea4b4f8e5f8b73dbe62c291f8b6600cb647b1e2c1e92

### DDoS1

0a2edf5910123c11634d8f938d1bb7d74a6c46d01687cc1e970942966f4d2262

### DDoS2

615f24a8feb234f5fb7e7314a8777ad8d19c00a51461ce7fb34f649e8fd7c3ee

All three locally calculated SHA256 hashes matched the reference values displayed on the GitHub release page.

Automated verification through the GitHub REST API failed with HTTP 404. Manual checksum comparison was therefore used successfully.

## Experimental Partitioning Policy

- Botnet and DDoS1: development dataset.
- DDoS2: independent cross-day evaluation dataset.

The independent dataset must not be used for model selection, scaling parameter estimation, threshold optimization, or training.

## Independent Data Quality Assessment

The development dataset was independently examined for:

- Schema inconsistencies.
- Missing and infinite values.
- Constant features.
- Negative sentinel values.
- Duplicate feature vectors.
- Cross-file redundancy.
- Conflicting labels.
- Potential data leakage risks.

## Limitations

The downloaded files are a redistributed and previously processed representation of the original dataset.

Checksum verification establishes file integrity relative to the release but does not independently establish the correctness of the original labels or preprocessing procedures.

Exact equivalence to the Kaggle distribution has not been established.

The redistribution license and complete upstream preprocessing history require further verification.

Raw dataset files are excluded from the project repository.

## Additional Independent Evaluation Dataset

The following file was downloaded exclusively for final independent evaluation:

`Bruteforce-Wednesday-14-02-2018_TrafficForML_CICFlowMeter.parquet`

Source:

https://github.com/Sami813/CyberXAI-CSE-IDS2018./releases/tag/dataset-v1

SHA-256:

`c4aab044ce25349b6adbbccb25b8413fd327f68fff7822a6654490e8b1c99f30`

Dataset properties:

- Rows: 619346
- Columns: 78
- Benign: 525245
- SSH-Bruteforce: 94048
- FTP-BruteForce: 53
- Missing values: 0

The dataset was not used for model training, feature selection, preprocessing fitting, or threshold optimization.

The file originates from a third-party redistribution of CSE-CIC-IDS2018. Its equivalence to the original dataset has not been independently established.