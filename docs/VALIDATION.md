# Validation notes

- The original artifact ZIP extracted successfully. Its schema has 51 unique features. All three serialized estimators declare classes [0, 1] and were trained with scikit-learn 1.6.1. Their saved hyperparameters match results.json.
- Diagnostic run in the available scikit-learn 1.8.0 environment: the old imputer's transform fails because of an incompatible internal attribute. For diagnostic purposes only, median substitution using the stored imputer statistics reproduced the exported scaled sample values, and all three classifiers predicted class 0. Estimated malware probabilities: 0.16472764 (linear), 0.01854807 (RBF), 0.01 (RF). These are not independently validated cloud outputs.
- Production code refuses mismatched scikit-learn versions. Installation of the pinned version and Streamlit was unavailable in this environment. No artifact was patched or retrained. Python syntax checks passed. Full model and UI tests are supplied but not verified in the pinned environment.
- GitHub Actions and Streamlit deployment must still be run in the user's account. The original executed notebook and audited revision are now included; the revised experiment has not been rerun on the original CSV. See training/README.md.

- Original notebook includes preliminary results before the final cell. Original models, metrics, plots and notebook preserved without modification. New notebook is validated structurally and its Python cells compile; actual dataset execution and exact dependency tests remain pending.

- Audited notebook smoke test: all training, tuning, global/local explanation, five-fold stability and export steps completed using a disposable 140-row synthetic fixture in the available scikit-learn 1.8.0 / SHAP 0.50.0 environment (mocked Colab I/O, single-worker execution, version guard bypassed for this diagnostic only). No fixture results or models are included. This does not validate the real dataset or pinned deployment environment.
- Independently recalculated accuracy, precision, recall, macro-F1 and FPR from all three archived confusion matrices; all agree to four decimal places.
