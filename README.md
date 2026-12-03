# SusCheck

Explainable Malware Detection Using Support Vector Machines and Feature Importance Analysis — CY-701, Machine Learning (Project 23).

An interactive Streamlit dashboard for classifying numerical Windows Portable Executable (PE) header features. It uses the three actual classifiers exported from the supplied Colab experiment, not synthetic demonstration models.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository (private first if publication permission is unclear).
2. Upload **the contents** of this folder, preserving `artifacts/`, `plots/`, `.streamlit/` and `.github/`.
3. Open the repository Actions tab and run or inspect **Validate exported models and dashboard**. Resolve failures before deploying.
4. Visit https://share.streamlit.io/, connect GitHub and create an app.
5. Select your repository, branch `main`, main file `app.py`. In Advanced settings choose Python **3.11**. Deploy.
6. Open Live analyzer, choose the held-out example and click Analyze features. Expected class: benign for all three models. Try each explanation method and the CSV input template.

No API key, external inference service, local Windows setup or online retraining is required. The app loads the included trusted model files. Never load untrusted joblib/pickle artifacts. For optional local use: `python -m pip install -r requirements.txt`, `python -m unittest -v test_project`, `streamlit run app.py`.

## Results from the supplied Colab export

Dataset: ClaMP Raw, 5,184 original records; 624 duplicate records removed; 4,560 clean records; 51 active features; 3,648 train and 912 independent test records. Label 0 = benign, 1 = malware.

| Model | Accuracy | Precision | Recall | Macro-F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Linear SVM | 91.56% | 89.83% | 91.79% | 91.50% | 8.63% |
| RBF SVM | 94.19% | 91.49% | 96.14% | 94.16% | 7.43% |
| Random Forest | 99.23% | 99.27% | 99.03% | 99.23% | 0.60% |

![Model metrics](plots/01_model_performance_fpr.png)

Train-only five-fold mean pairwise Spearman rank correlation: RBF SVM + permutation importance 0.6496 ± 0.0282; RF + TreeSHAP 0.9824 ± 0.0057. Six shared top-ten features, Jaccard 0.4286. These compare model–explanation pairs, not explanation algorithms in isolation.

![Stability](plots/04_five_fold_stability.png)

## Functionality

- Live inference for an archived held-out example, editable numerical features or a one-row CSV. Exact 51-column schema; median imputation; SVM-only standardization. All three models return their predicted label and estimated malware probability.
- Live TreeSHAP for Random Forest, coefficient × scaled feature for Linear SVM, and individual median-replacement probability differences for RBF SVM. The latter two are explicitly not SHAP.
- Archived global permutation importance, global TreeSHAP and held-out sample KernelSHAP, plus confusion matrices, runtime measurements, stability and all four supplied figures.
- Downloadable predictions, local explanations, research tables and figures.

## Repository layout

```
app.py                   Streamlit dashboard
inference.py             Schema, preprocessing, prediction, local explanations
requirements.txt         Deployment dependencies (scikit-learn 1.6.1)
test_project.py          Model smoke tests
artifacts/               Original Colab export (12 files)
plots/                   Four supplied report figures
docs/                    Plot script and validation notes
training/                Audited Colab notebook and original executed notebook
.github/workflows/       CI checks
.streamlit/              App configuration
```

## Reproduction and limitations

The supplied export and figures are preserved. The original executed Colab notebook is included in `training/archive/`; the audited revision is `training/train_and_export.ipynb`. The original final cell fitted preprocessing before inner tuning folds, so the reported benchmark must not be described as fully fold-local. The revised notebook corrects this for a new experiment and has not been rerun on the original CSV here. See [training notes](training/README.md). The original CSV is not included. The plot script in `docs/` uses the recorded values, not a new experiment; run it from the repository root. Dataset sources: [ClaMP repository](https://github.com/urwithajit9/ClaMP), [Mendeley Data](https://data.mendeley.com/datasets/xvyv59vwvz/1), [Kaggle mirror](https://www.kaggle.com/datasets/saurabhshahane/classification-of-malwares). Check applicable dataset/model redistribution rights before making the repo public.

This edition accepts numeric PE header features, not raw EXE or DLL uploads. Raw binary scanning requires a separately validated ClaMP-compatible feature extractor. Live KernelSHAP would require exporting a representative training-only background; the archived held-out explanation is not reused for new inputs. Model probabilities are estimates, not proof of safety. The dataset benchmark does not establish future or family-disjoint malware performance. No executable is accepted or executed. Vercel deployment is not configured in this Streamlit edition.

## Validation

See `docs/VALIDATION.md`. Cloud deployment and the exact pinned environment must still be checked; GitHub Actions performs these model/UI smoke tests in Python 3.11.
