# Explainable Malware Detection Using SVM and Feature Importance Analysis

A leak-free, reproducible machine learning and Explainable AI (XAI) pipeline for static Portable Executable (PE) malware detection on `ClaMP_Raw-5184.csv`, comparing **Support Vector Machines (Linear & RBF kernels)** and a **Random Forest** baseline across detection accuracy, computational cost, feature attribution, and 5-fold cross-validation rank stability.

## Dataset & Preprocessing Summary
- **Source Dataset:** `ClaMP_Raw-5184.csv` (`5,184` initial records)
- **Deduplication:** Removed `624` exact duplicate rows prior to splitting, yielding `4,560` unique samples.
- **Train / Test Split:** Stratified `80:20` split (`3,648` training rows, `912` held-out test rows).
- **Leakage Prevention:** Zero-variance filtering, median imputation (`SimpleImputer`), and feature standardization (`StandardScaler` for SVM) are fit strictly on training partitions (`51` active features).
- **Hyperparameter Tuning:** 5-fold `StratifiedKFold` `GridSearchCV` inside the training set only:
  - **SVM (Linear):** `C = 10.0`
  - **SVM (RBF):** `C = 10.0`, `gamma = 'scale'`
  - **Random Forest:** `n_estimators = 100`, `max_depth = None`, `min_samples_split = 2`

## Experimental Results (Held-Out Test Set: 912 Samples)

| Model | Accuracy | Precision | Recall | Macro-F1 | FPR | Confusion Matrix (TN / FP / FN / TP) | 5-Fold Train Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (Linear)** | 0.9156 | 0.8983 | 0.9179 | 0.9150 | 0.0863 | `455 / 43 / 34 / 380` | — |
| **SVM (RBF)** | 0.9419 | 0.9149 | 0.9614 | 0.9416 | 0.0743 | `461 / 37 / 16 / 398` | `0.6496 ± 0.0282` |
| **Random Forest** | **0.9923** | **0.9927** | **0.9903** | **0.9923** | **0.0060** | `495 / 3 / 4 / 410` | **0.9824 ± 0.0057** |

## Key Explainability Findings
- **Top-10 Feature Overlap:** `6/10` shared top features (`Jaccard = 0.43`) between SVM (RBF) Permutation Importance and Random Forest TreeSHAP: `Characteristics`, `DllCharacteristics`, `ImageBase`, `MajorSubsystemVersion`, `Subsystem`, and `e_lfanew`.
- **Individual Sample Attribution (Test Sample 0, True Label = `0` Benign):** Both SVM `KernelSHAP` (`-0.3741` on `Characteristics`, `-0.1456` on `ImageBase`; computed in `0.6560 s`) and Random Forest `TreeSHAP` (`-0.1523` on `Characteristics`, `-0.1761` on `ImageBase`) push the prediction toward benign (`0`).
- **Cross-Split Stability:** Random Forest `TreeSHAP` rankings remain highly consistent across 5 training folds (`0.9824 ± 0.0057`), whereas SVM (RBF) permutation importance shows moderate variance (`0.6496 ± 0.0282`).

## Exported Artifacts (`Explainable_Malware_Artifacts.zip`)
- `models.joblib` — Tuned `svm_linear`, `svm_rbf`, and `random_forest` estimators
- `imputer.joblib` & `scaler.joblib` — Train-fitted imputer and scaler
- `feature_schema.json` — Feature list, types, dropped zero-variance columns, and split counts
- `metrics_summary.csv` & `confusion_matrix_*.csv` — Test metrics and confusion matrices
- `svm_permutation_importance.csv`, `rf_treeshap_importance.csv`, `individual_sample_explanation.csv`, and `results.json`

## Quickstart
```bash
pip install numpy pandas scikit-learn shap scipy joblib matplotlib