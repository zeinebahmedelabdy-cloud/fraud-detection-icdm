# Explainable Credit Card Fraud Detection Using SMOTE-ENN and LightGBM

Code accompanying the ICDM 2026 submission.

## Requirements

Python 3.13. Install dependencies:

    pip install scikit-learn imbalanced-learn lightgbm==4.6.0 optuna==4.8.0 shap==0.51.0 pandas numpy matplotlib

## Datasets

Download and place these files in the same folder as the notebook:

| Dataset  | Source | File(s) |
|----------|--------|---------|
| ULB      | Kaggle: mlg-ulb/creditcardfraud | creditcard.csv |
| IEEE-CIS | Kaggle: ieee-fraud-detection | train_transaction.csv, train_identity.csv |
| PaySim   | Kaggle: PaySim1 | PS_20174392719_1491204439457_log.csv |

## How to Reproduce

Open the notebook and run all cells in order:

    jupyter notebook fraud_detection_icdm.ipynb

Then select Kernel -> Restart & Run All. Total runtime is approximately 3 hours on an Apple M1 Pro (16 GB RAM). All tables and figures are saved to the icdm_results/ folder.

## Expected Results

### Main results -- Proposed method (Table 3)

| Dataset | Recall | G-mean | AUC-PR | F1 | MCC |
|---------|--------|--------|--------|-----|-----|
| ULB     | 0.878  | 0.937  | 0.863  | 0.808 | 0.810 |
| PaySim  | 0.884  | 0.940  | 0.911  | 0.776 | 0.781 |

### Statistical significance -- PaySim, 10 seeds (Table 5)

| Metric | Baseline | Proposed | p-value |
|--------|----------|----------|---------|
| Recall | 0.837    | 0.874    | 0.006   |
| G-mean | 0.915    | 0.935    | 0.006   |

### SHAP distributional shift (Table 7)

All 30 features show significant shift (KS test, p < 0.001). V17 amplified +1200%, V14 +528%, V10 +362%.

## Notes

- Random seed fixed (42 for main experiments; 10 seeds for statistical tests).
- SMOTE-ENN applied only to the training set.
- IEEE-CIS uses LightGBM without resampling (paper Section 4.3).
