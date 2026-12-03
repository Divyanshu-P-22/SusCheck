import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="SusCheck — Explainable Malware Detection",
    page_icon="🛡️",
    layout="wide",
)

ARTIFACT_DIR = Path("artifacts")


@st.cache_resource
def load_assets():
    models = joblib.load(ARTIFACT_DIR / "models.joblib")
    imputer = joblib.load(ARTIFACT_DIR / "imputer.joblib")
    scaler = joblib.load(ARTIFACT_DIR / "scaler.joblib")
    schema = json.loads((ARTIFACT_DIR / "feature_schema.json").read_text())

    metrics_path = ARTIFACT_DIR / "metrics_summary.csv"
    metrics_df = pd.read_csv(metrics_path) if metrics_path.exists() else None
    return models, imputer, scaler, schema, metrics_df


def prepare_input_df(raw_df: pd.DataFrame, active_features: list[str], imputer, scaler):
    aligned = pd.DataFrame(index=raw_df.index, columns=active_features, dtype=float)
    for col in active_features:
        if col in raw_df.columns:
            aligned[col] = pd.to_numeric(raw_df[col], errors="coerce")
        else:
            aligned[col] = np.nan

    imputed = pd.DataFrame(
        imputer.transform(aligned),
        columns=active_features,
        index=raw_df.index,
    )
    scaled = pd.DataFrame(
        scaler.transform(imputed),
        columns=active_features,
        index=raw_df.index,
    )
    return imputed, scaled


def extract_malicious_shap(shap_vals):
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def plot_local_attributions(features, values, title, xlabel):
    order = np.argsort(np.abs(values))[::-1][:10][::-1]
    top_f = [features[i] for i in order]
    top_v = [values[i] for i in order]
    colors = ["#C0392B" if v > 0 else "#1E8449" for v in top_v]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.barh(top_f, top_v, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="#222222", linewidth=1.0)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


st.title("🛡️ SusCheck")
st.caption("Explainable Static PE Malware Triage & Feature Attribution Workbench")

required_files = [
    ARTIFACT_DIR / "models.joblib",
    ARTIFACT_DIR / "imputer.joblib",
    ARTIFACT_DIR / "scaler.joblib",
    ARTIFACT_DIR / "feature_schema.json",
]
if not all(p.exists() for p in required_files):
    st.error(
        "Missing model artifacts in `artifacts/`. Extract `Explainable_Malware_Artifacts.zip` "
        "into the project root so `artifacts/models.joblib`, `imputer.joblib`, `scaler.joblib`, "
        "and `feature_schema.json` are present."
    )
    st.stop()

models, imputer, scaler, schema, metrics_df = load_assets()
active_features = schema["active_features"]

model_choice = st.sidebar.selectbox(
    "Select Classifier",
    options=["Random Forest", "SVM (RBF)", "SVM (Linear)"],
    index=0,
)
model_key_map = {
    "Random Forest": "random_forest",
    "SVM (RBF)": "svm_rbf",
    "SVM (Linear)": "svm_linear",
}
selected_model = models[model_key_map[model_choice]]

st.sidebar.markdown("---")
st.sidebar.markdown("**Pipeline Metadata**")
st.sidebar.write(f"Dataset: `{schema.get('dataset', 'ClaMP_Raw-5184.csv')}`")
st.sidebar.write(f"Active Features: `{len(active_features)}`")
st.sidebar.write(f"Clean Rows: `{schema.get('clean_rows', 'N/A')}`")

tab1, tab2, tab3 = st.tabs(
    ["🔍 Single PE Inspector", "📂 Batch CSV Scoring", "📊 Benchmarks & Stability"]
)

with tab1:
    st.subheader("Interactive Feature Inspection & Local Explanation")
    st.write(
        "Defaults initialize to training-set medians (`imputer.statistics_`). "
        "Adjust key PE header attributes below to test predictions and local feature attributions."
    )

    preset = st.radio(
        "Quick Profile Preset",
        options=["Median Baseline", "Custom Tweaks"],
        horizontal=True,
    )

    medians = dict(zip(active_features, imputer.statistics_))
    input_values = medians.copy()

    highlighted_cols = [
        c
        for c in [
            "Characteristics",
            "DllCharacteristics",
            "ImageBase",
            "MajorSubsystemVersion",
            "Subsystem",
            "e_lfanew",
            "SizeOfCode",
            "NumberOfSections",
        ]
        if c in active_features
    ][:6]

    if not highlighted_cols:
        highlighted_cols = active_features[:6]

    cols = st.columns(2)
    for idx, feat in enumerate(highlighted_cols):
        default_val = float(medians[feat])
        with cols[idx % 2]:
            input_values[feat] = st.number_input(
                label=feat,
                value=default_val,
                step=max(abs(default_val) * 0.05, 1.0) if default_val != 0 else 1.0,
                disabled=(preset == "Median Baseline"),
            )

    single_raw_df = pd.DataFrame([input_values], columns=active_features)
    X_imp, X_sc = prepare_input_df(single_raw_df, active_features, imputer, scaler)

    use_scaled = model_choice.startswith("SVM")
    X_pred = X_sc if use_scaled else X_imp

    pred_class = int(selected_model.predict(X_pred)[0])
    pred_label = "Malicious (1)" if pred_class == 1 else "Benign (0)"

    proba_str = "N/A"
    if hasattr(selected_model, "predict_proba"):
        probs = selected_model.predict_proba(X_pred)[0]
        proba_str = f"{probs[1] * 100:.2f}% Malicious / {probs[0] * 100:.2f}% Benign"

    m1, m2, m3 = st.columns(3)
    m1.metric("Prediction", pred_label)
    m2.metric("Class Probabilities", proba_str)
    m3.metric("Model", model_choice)

    st.markdown("#### Local Feature Attribution")
    if model_key_map[model_choice] == "random_forest":
        explainer = shap.TreeExplainer(selected_model)
        sv = extract_malicious_shap(explainer.shap_values(X_imp))[0]
        fig = plot_local_attributions(
            active_features,
            sv,
            title=f"Random Forest TreeSHAP Attribution ({pred_label})",
            xlabel="SHAP Value (+ Malicious / − Benign)",
        )
        st.pyplot(fig)
        plt.close(fig)
    elif model_key_map[model_choice] == "svm_linear" and hasattr(selected_model, "coef_"):
        weights = selected_model.coef_[0]
        contributions = X_sc.iloc[0].values * weights
        fig = plot_local_attributions(
            active_features,
            contributions,
            title=f"Linear SVM Weighted Feature Contribution ({pred_label})",
            xlabel="Scaled Feature × Coefficient (+ Malicious / − Benign)",
        )
        st.pyplot(fig)
        plt.close(fig)
    else:
        run_kernel = st.button("Compute RBF SVM KernelSHAP for This Sample")
        if run_kernel:
            with st.spinner("Computing KernelSHAP explanation..."):
                bg = shap.kmeans(
                    pd.DataFrame(
                        scaler.transform(
                            pd.DataFrame([medians] * 20, columns=active_features)
                        ),
                        columns=active_features,
                    ),
                    5,
                )
                k_explainer = shap.KernelExplainer(
                    lambda d: selected_model.predict_proba(
                        pd.DataFrame(d, columns=active_features)
                    )[:, 1],
                    bg,
                )
                k_vals = k_explainer.shap_values(X_sc, nsamples=100)[0]
                fig = plot_local_attributions(
                    active_features,
                    k_vals,
                    title=f"SVM (RBF) KernelSHAP Attribution ({pred_label})",
                    xlabel="SHAP Value (+ Malicious / − Benign)",
                )
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.info(
                "Click **Compute RBF SVM KernelSHAP for This Sample** to run local KernelSHAP "
                "on demand without slowing down slider/input changes."
            )

with tab2:
    st.subheader("Batch CSV Scoring")
    uploaded_csv = st.file_uploader("Upload a CSV with PE feature columns", type=["csv"])
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
        batch_df.columns = batch_df.columns.str.strip()
        X_b_imp, X_b_sc = prepare_input_df(batch_df, active_features, imputer, scaler)
        X_b_pred = X_b_sc if use_scaled else X_b_imp

        preds = selected_model.predict(X_b_pred)
        out_df = batch_df.copy()
        out_df["SusCheck_Prediction"] = preds
        out_df["SusCheck_Label"] = np.where(preds == 1, "Malicious", "Benign")
        if hasattr(selected_model, "predict_proba"):
            out_df["Malicious_Probability"] = selected_model.predict_proba(X_b_pred)[:, 1]

        st.dataframe(out_df.head(25), use_container_width=True)
        st.download_button(
            label="Download Scored CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="suscheck_predictions.csv",
            mime="text/csv",
        )

with tab3:
    st.subheader("Held-Out Test Benchmarks & Cross-Fold Stability")
    if metrics_df is not None:
        st.dataframe(metrics_df, use_container_width=True)
    else:
        st.write(
            "Random Forest achieves `0.9923` Macro-F1 (`0.0060` FPR) and `0.9824 ± 0.0057` "
            "5-fold TreeSHAP Spearman rank correlation; SVM (RBF) achieves `0.9416` Macro-F1 "
            "(`0.0743` FPR) and `0.6496 ± 0.0282` 5-fold permutation rank correlation."
        )

    plot_files = [
        ("plots/01_model_performance_fpr.png", "Held-Out Test Performance & FPR"),
        ("plots/02_top10_feature_overlap.png", "Top-10 Feature Overlap (6/10 Shared, Jaccard = 0.43)"),
        ("plots/03_sample0_local_attribution.png", "Local Attribution on Test Sample 0"),
        ("plots/04_five_fold_stability.png", "5-Fold Cross-Validation Rank Stability"),
    ]
    for path_str, caption in plot_files:
        p = Path(path_str)
        if p.exists():
            st.image(str(p), caption=caption, use_container_width=True)