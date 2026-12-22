# Credit Risk Prediction Using Machine Learning (Bank Good Credit)

## Project Overview:

This project implements a customer-level credit-risk scoring pipeline in Python to predict `bad_label` (`0` = good credit history, `1` = 30 DPD+ bad credit history) and prioritize risk reviews against a **37.9 Gini** benchmark (ROC-AUC > 0.6895). It combines demographic records with customer-level aggregations engineered from account and enquiry logs, applies stratified train/test splitting, and benchmarks tree-based and linear classifiers.

On the provided 1,000-customer sample (`800` train / `200` test, ~3.3% overall bad rate), **Random Forest** achieved the strongest test ranking performance (**ROC-AUC: 0.6018**, **Gini: 0.2036**, **KS: 0.3694**), though bad-class recall was **0.00** at the default `0.50` threshold.

## Project Objectives:

- Profile and audit data quality across demographic, account, and enquiry tables (duplicates, missingness, data types, and class imbalance).
- Engineer leakage-aware customer-level account and enquiry features (totals, averages, maxima, counts, recency windows, utilization ratios, and payment-history proxies).
- Build a reproducible preprocessing and modeling pipeline using `scikit-learn` with a fixed random seed (`SEED = 42`) and stratified sampling.
- Compare **Logistic Regression**, **Random Forest**, and **Extra Trees** using credit-risk discrimination metrics (ROC-AUC, Gini, and KS).
- Surface operational limitations - specifically severe class imbalance, high missingness, and threshold calibration - to guide next-stage improvements.

## Technologies and Libraries Used:

- **Core Python:** `os`, `warnings`, `json`, `math`, `re`, `pathlib`.
- **Data Manipulation & Numerical Computing:** `numpy`, `pandas`.
- **Visualization:** `matplotlib`, `seaborn`.
- **Machine Learning & Preprocessing:** `scikit-learn` (`train_test_split`, `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `ExtraTreesClassifier`).

## Models Implemented:

**1.** Logistic Regression.

**2.** Random Forest.

**3.** Extra Trees.

## Model Evaluation:

| Model | ROC-AUC | Gini (`2 * AUC - 1`) |
| :--- | :---: | :---: |
| **Random Forest** | **0.6018** | **0.2036** |
| Extra Trees | 0.5692 | 0.1384 |
| Logistic Regression | 0.5070 | 0.0141 |

## Conclusion:

The baseline pipeline establishes an end-to-end join, aggregation, and evaluation workflow, with **Random Forest** outperforming Extra Trees and Logistic Regression on test Gini (`0.2036`). However, it remains well below the **37.9 Gini** target and fails to capture any bad accounts (`0` true positives out of `7`) at the default `0.50` cutoff.
