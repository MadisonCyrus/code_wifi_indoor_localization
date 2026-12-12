# A Comparative Study of Machine Learning for Wi-Fi Indoor Localization

## Project Overview

This project investigates the use of Wi-Fi fingerprinting for indoor localization through machine learning. Wi-Fi access points (WAPs) produce received signal strength indicator (RSSI) measurements that can serve as fingerprints of physical locations.

We compare K-Nearest Neighbors (KNN), Random Forest (RF),
and a Multi-Layer Perceptron (MLP) against a Zero-Rule
baseline to predict a user's building and floor.

In addition to prediction accuracy, we evaluate preprocessing
decisions, hierarchical classification errors, inference latency,
memory consumption, model storage requirements, and the
relationship between Wi-Fi signal characteristics and model
performance.

## Team Members

- Diya Panwala
- Madison Cyrus
- Rachelle Cloutier
- Anshuma Salvaji

Course: CSE 4705 – Artificial Intelligence

University of Connecticut

## Dataset

The project uses the UJIIndoorLoc dataset, which contains Wi-Fi fingerprint measurements collected across three buildings.

- Original training observations: 19,937
- Official holdout observations: 1,111
- Total observations: 21,048
- Wi-Fi access point features: 520
- Building-floor classes: 13
- Classification target: LOCATION_CLASS

Only the WAP signal measurements are used as input features. Building and floor information are combined to create the classification target.

## Data Preparation and Preprocessing

The following preprocessing steps were applied:

- Removed 637 exact duplicate training observations.
- Retained WAP-only duplicates and observations with no detected access points.
- Replaced undetected Wi-Fi measurements, originally represented by 100, with -110 dBm.
- Combined building and floor labels into a single classification target.
- Created a stratified 80/20 training and internal validation split.
- Applied feature standardization using statistics obtained from the training partition.
- Kept the official holdout dataset separate from model training and hyperparameter tuning.

After duplicate removal, the development dataset contained 19,300 observations, divided into 15,440 training observations and 3,860 internal validation observations.

## Machine Learning Models

### Zero-Rule Baseline

Predicts the most frequent class in the training dataset and provides a reference point for evaluating the machine learning models.

### K-Nearest Neighbors

Classifies Wi-Fi fingerprints based on their similarity to neighboring training observations. Hyperparameter tuning considers the number of neighbors, distance metric, and weighting strategy.

### Random Forest

Uses an ensemble of decision trees to capture nonlinear relationships between Wi-Fi signal measurements and indoor locations.

### Multi-Layer Perceptron

Uses a fully connected neural network implemented in PyTorch to learn relationships between RSSI measurements and building-floor classes.

### Final Tuned Configurations:
  * **k-Nearest Neighbors:** `k = 1`, Manhattan distance, uniform weights (`0.9932` 5-fold CV Macro-F1; `99.51%` validation / `84.34%` holdout accuracy).
  * **Random Forest:** `300` trees, `max_depth = None`, `max_features = 'log2'`, `min_samples_split = 2` (`0.9966` 5-fold CV Macro-F1; `99.56%` validation / `91.09%` holdout accuracy).
  * **Multi-Layer Perceptron:** `520 -> 512 -> 256 -> 128 -> 13` architecture with BatchNorm, ReLU, `Dropout(p = 0.2)`, `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), class-weighted cross-entropy loss, and early stopping at epoch 37 of 40 (`99.72%` validation / `89.29%` holdout accuracy).

## Model Performance

The following results represent the primary model comparison.

| Model | Internal Validation Accuracy | Holdout Accuracy | Holdout Macro F1 |
|---|---:|---:|---:|
| Zero-Rule | 14.04% | 3.60% | 0.0053 |
| KNN | 99.51% | 84.34% | 0.8209 |
| Random Forest | 99.56% | 91.09% | 0.8969 |
| MLP | 99.72% | 89.29% | 0.8876 |

Random Forest achieved the highest holdout accuracy and macro F1 score in the primary model comparison.

## Ablation Experiments

Two ablation experiments were conducted to evaluate the impact of preprocessing decisions.

### Zero-Variance Feature Removal

Removing 59 zero-variance WAP features reduced the feature space from 520 to 461 features.

| Model | 520 Features | 461 Features |
|---|---:|---:|
| KNN | 84.34% | 84.34% |
| Random Forest | 91.09% | 90.91% |
| MLP | 87.58% | 90.28% |

Feature removal maintained comparable performance for KNN and Random Forest while improving MLP performance in the ablation experiment.

### Missing Signal Representation

| Model | 0 dBm | -110 dBm |
|---|---:|---:|
| KNN | 76.06% | 84.34% |
| Random Forest | 88.03% | 91.09% |
| MLP | 57.07% | 87.58% |

Representing undetected signals using -110 dBm produced better holdout accuracy across all three machine learning models.

The MLP results in the ablation experiments are reported separately from the primary trained model.

### Ablation Stability Analysis 
Determines whether initial ablation conclusions hold under run-to-run randomness. Each experiment is evaluated across different random seeds to assess whether performance differences between variants exceed normal variation across runs. MLP and Random Forest use 5 random seeds, while k-NN is deterministic, so it is run once and it's results are copied across all seeds.

### Ablation Study Results

| Experiment | Model | Variant | Holdout Accuracy (%) | Δ Accuracy |
|---|---|---|---:|---:|
| Sentinel Imputation | MLP | -110 dBm (Baseline) | 87.67 ± 0.95 | — |
| Sentinel Imputation| MLP | 0 dBm | 59.14 ± 2.30 | -28.53 |
| Sentinel Imputation | Random Forest | -110 dBm (Baseline) | 91.00 ± 0.28 | — |
| Sentinel Imputation | Random Forest | 0 dBm | 88.08 ± 0.36 | -2.92 |
| Sentinel Imputation | k-NN | -110 dBm (Baseline) | 84.34 | — |
| Sentinel Imputation | k-NN | 0 dBm | 76.06 | -8.28 |
| Zero-Variance Removal | MLP | 461 WAPs | 89.25 ± 0.53 | +1.58 |
| Zero-Variance Removal | Random Forest | 461 WAPs | 90.55 ± 0.34 | -0.45 |
| Zero-Variance Removal | k-NN | 461 WAPs | 84.34 | 0.00 |

**Notes:**
- Accuracy is reported as mean ± standard deviation across seeds where available.
- Δ Accuracy represents the percentage-point difference from the baseline.
- Sentinel imputation compares encoding undetected Wi-Fi access points as -110 dBm vs. 0 dBm.
- Zero-variance removal evaluates the effect of reducing the feature set to 461 WAPs.
- k-NN uses one seed for sentinel imputation and five seeds for zero-variance removal.

## Hierarchical Error Analysis

Classification errors were separated into three categories:

- Correct building and floor predictions.
- Correct building but incorrect floor predictions.
- Incorrect building predictions.

| Model | Correct Predictions | Incorrect Floor | Incorrect Building | Building Accuracy |
|---|---:|---:|---:|---:|
| KNN | 937 | 161 | 13 | 98.83% |
| Random Forest | 1,012 | 98 | 1 | 99.91% |
| MLP | 992 | 111 | 8 | 99.28% |

The results indicate that identifying the correct floor is more challenging than identifying the correct building. Most within-building floor errors occurred between adjacent floors.

## Computational Performance

The models were evaluated using inference latency, batch throughput, serialized model size, and memory consumption.

| Model | Mean Single-Sample Latency | Throughput (samples/sec) | Model Size |
|---|---:|---:|---:|
| KNN | 9.87 ms | 127.05 | 61.37 MiB |
| Random Forest | 33.41 ms | 11,215.91 | 150.82 MiB |
| MLP | 0.73 ms | 81,557.82 | 1.67 MiB |

Although Random Forest achieved the highest prediction accuracy, MLP provided the fastest inference and smallest serialized model size.

Memory consumption was also evaluated using isolated subprocesses to distinguish model-loading overhead from the overall Python process memory footprint.

Benchmarking results are specific to the experimental hardware and software environment. Inference timings exclude Wi-Fi scanning and initial feature preprocessing.

## Factors Affecting Model Performance

Additional experiments were conducted to investigate how
signal availability and signal strength relate to localization
accuracy across the three machine learning models.

### Number of Detected Access Points

| Detected WAPs | Samples | KNN | Random Forest | MLP |
|---|---:|---:|---:|---:|
| 0-5 | 18 | 38.89% | 61.11% | 50.00% |
| 6-10 | 189 | 69.31% | 76.72% | 80.42% |
| 11-20 | 619 | 89.01% | 95.48% | 93.70% |
| 21-30 | 234 | 89.74% | 95.30% | 91.03% |
| 31+ | 51 | 74.51% | 82.35% | 74.51% |

![Accuracy vs. Detected Access Points](results/performance_factors/wap_count_accuracy.png)

All three models generally performed better when 11-30 access
points were detected. However, accuracy declined when more
than 30 access points were available, suggesting that the
number of detected signals alone does not determine
localization performance.

### Average Signal Strength

![Accuracy vs. Average RSSI](results/performance_factors/mean_rssi_accuracy.png)

All three models achieved their highest accuracy in the weak
average RSSI category. Stronger average signal strength did
not consistently correspond to higher classification accuracy.

The strong average RSSI category contained only 13 observations,
so its results should be interpreted with caution.

### Strongest Detected Signal

![Accuracy vs. Strongest RSSI](results/performance_factors/strongest_rssi_accuracy.png)

KNN accuracy increased from 35.29% to 89.84% between the
very weak and very strong maximum RSSI categories.

Random Forest and MLP showed smaller performance variations,
suggesting greater robustness to weak maximum signal strength
within the evaluated dataset.

These results describe observed associations rather than
causal relationships. Differences in location, device
characteristics, and group sample sizes may also influence
model performance.

## Model Architecture and Performance Trade-offs

The differences in predictive and computational performance
can be partly explained by the underlying model architectures.

- **KNN:** Relies on distances between Wi-Fi fingerprints.
  Its inference cost increases with the number of stored
  training observations, and its accuracy showed greater
  variation under weak signal conditions.

- **Random Forest:** Uses an ensemble of decision trees
  capable of selecting informative features and learning
  nonlinear relationships. It achieved the highest overall
  holdout accuracy but required the largest serialized
  model size.

- **MLP:** Learns nonlinear feature representations through
  fully connected layers. Its fixed architecture allows
  efficient matrix-based inference and provides a favorable
  balance between accuracy, prediction speed, and storage.

These architectural differences provide possible explanations
for the observed performance variations. The experiments do
not independently establish the causes of these differences.

## Repository Structure

- `datasets/` — Original UJIIndoorLoc dataset archive.
- `data_preparation/` — Data cleaning script, documentation, and processed datasets.
- `exploratory_data_analysis/` — Dataset exploration and visualizations.
- `preprocessing/` — Preprocessing pipeline notebook.
- `preprocessing.py` — Preprocessing implementation.
- `baselines.py` — Zero-Rule baseline implementation.
- `model_implementation_tuning.ipynb` — Model implementation, hyperparameter tuning, and evaluation.
- `best_mlp_weights.pt` — Saved MLP model weights.
- `ablation/` — Ablation experiments, stability analysis, results, and confusion matrices.
- `hierarchical_error_analysis.ipynb` — Building-level and floor-level error analysis.
- `performance_benchmarking.ipynb` — Inference latency, throughput, memory consumption, and model size evaluation.
- `model_performance_factors.ipynb` — Analysis of detected access point count, average RSSI, and strongest RSSI in relation to classification performance.
- `class_device_analysis.ipynb` — Class-level and device-level performance analysis.
- `predict.py` — Standalone prediction and evaluation script.
- `results/` — Experimental results, CSV files, and visualizations.
- `requirements.txt` — Python dependencies.
## Installation

Clone the repository:

```bash
git clone https://github.com/MadisonCyrus/code_wifi_indoor_localization.git
cd code_wifi_indoor_localization
```
Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```
Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

The benchmarking experiments were conducted using Python 3.14.2 in a Linux-based GitHub Codespaces environment.

## Reproducing the Experiments

The recommended workflow is:

1. Review the exploratory data analysis notebook.
2. Generate the cleaned datasets from the repository root:

```bash
python data_preparation/prepare_data.py
```

3. Review the preprocessing pipeline notebook.
4. Run `model_implementation_tuning.ipynb`.
5. Run `ablation/ablation_experiments.ipynb`.
6. Run `hierarchical_error_analysis.ipynb`.
7. Run `performance_benchmarking.ipynb`.
8. Run `model_performance_factors.ipynb`.
9. Run `class_device_analysis.ipynb`.

### Running the standalone prediction script

```bash
python predict.py --input data_preparation/processed/validation_cleaned.csv --output predictions.csv --model zerorule
python predict.py --input data_preparation/processed/validation_cleaned.csv --output predictions.csv --model knn
python predict.py --input data_preparation/processed/validation_cleaned.csv --output predictions.csv --model rf
python predict.py --input data_preparation/processed/validation_cleaned.csv --output predictions.csv --model mlp
```

Expected holdout results on `validation_cleaned.csv` (1,111 rows):
ZeroRule 3.60% accuracy, macro-F1 0.0053. k-NN 84.34%, 0.8209. Random Forest 91.09%, 0.8969. MLP 89.29%, 0.8876.
`predictions.csv` is a generated output file. Do not commit it.

The additional analysis notebooks reuse the selected model
hyperparameters and saved MLP weights without repeating
hyperparameter tuning.

Generated tables and visualizations are stored in the
corresponding subdirectories under `results/`.

The cleaned datasets and trained MLP weights are already included in the repository.

## Limitations

- Wi-Fi signals can vary across devices, environments, and collection times.
- The dataset contains a high proportion of undetected access point measurements.
- Some adjacent floors may have similar Wi-Fi fingerprints.
- Internal validation performance is substantially higher than official holdout performance.
- Computational performance depends on the hardware and software environment.
- Serialized model size does not represent the complete runtime memory requirement.
- Identical WAP fingerprints may appear across the training
  and internal validation partitions because WAP-only
  duplicates were retained.
- Signal analysis groups contain different numbers of
  observations, making some accuracy estimates less reliable.
- Relationships between signal characteristics and model
  performance are observational rather than causal.
- The official holdout dataset was used for multiple
  experimental comparisons and is not an untouched final
  evaluation dataset.
- Transformer-based architectures were discussed but were
  not implemented or experimentally evaluated.

### Class and Device-Level Generalization
* **Per-Class Performance:** Building 0 classes (`B0_F0`–`B0_F3`) achieve the strongest F1-scores (`0.9494`–`0.9881` for Random Forest), whereas Building 1 interior floors (`B1_F1` and `B1_F2`) have the lowest F1 due to adjacent-floor signal overlap. Class-weighted MLP outperforms Random Forest on several upper/middle floors (`B1_F1`, `B1_F2`, `B2_F0`, `B2_F3`, `B2_F4`).
* **Seen vs. Unseen Devices (`PHONEID`):** Out of 11 holdout devices, 9 were unseen during training (`n = 714`, `90.20%` RF / `87.68%` MLP / `83.75%` k-NN accuracy) while 2 appeared in the 80% training split (`ID 13` and `ID 14`, `n = 397`, `92.70%` RF / `92.19%` MLP / `85.39%` k-NN accuracy). Random Forest beats k-NN across every device, with accuracy ranging from `96.67%` (`ID 21`, `n=60`) down to `70.59%` (`ID 5`, `n=17`).

## Conclusion

The experiments demonstrate that machine learning can
effectively predict indoor building and floor locations
using Wi-Fi fingerprints.

Random Forest achieved the strongest holdout classification
performance, with an accuracy of 91.09%. MLP achieved
89.29% accuracy while providing substantially faster
inference and smaller model storage requirements.

Hierarchical error analysis showed that identifying the
correct floor was more challenging than identifying the
correct building, with most within-building errors
occurring between adjacent floors.

The signal analysis also revealed that model performance
depends on more than the number or strength of detected
access points. The informativeness of individual signal
measurements and their relationships may play an important
role in distinguishing indoor locations.

Overall, Random Forest is a suitable choice when prediction
accuracy is the primary objective, while MLP provides a
promising balance between accuracy and computational
efficiency.

These findings highlight the importance of considering
predictive performance, signal characteristics, and
computational requirements when selecting a model for
practical indoor localization applications.

## Future Work

Future research could investigate:

- Access point importance and additional feature selection
  techniques.
- Device-independent localization and generalization across
  different data collection conditions.
- Hierarchical architectures that predict the building
  before predicting the floor.
- Transformer-based architectures that use self-attention
  to learn relationships between detected access points.
- Sparse input representations that reduce unnecessary
  computation for undetected signals.
- Deployment and performance evaluation on mobile and
  embedded devices.

Transformer-based architectures may provide more flexible
representations of Wi-Fi fingerprints by incorporating
access point identities and RSSI measurements into an
attention-based model.

However, their potential accuracy improvements and
computational costs would require further experimental
evaluation.

## Dataset Reference

UJIIndoorLoc Dataset — UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/310/ujiindoorloc
