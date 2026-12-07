"""SusCheck academic PE-feature analysis dashboard."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from inference import Predictor, ARTIFACTS, ROOT

st.set_page_config(page_title='SusCheck | Explainable malware detection', page_icon='🛡️', layout='wide')

@st.cache_resource
def load_predictor():
    return Predictor()

@st.cache_data
def load_research():
    return (json.loads((ARTIFACTS / 'feature_schema.json').read_text(encoding='utf-8')),
            json.loads((ARTIFACTS / 'results.json').read_text(encoding='utf-8')))

schema, research = load_research()
metrics = pd.DataFrame(research['test_metrics'])
st.sidebar.title('🛡️ SusCheck')
st.sidebar.caption('CY-701 · Project 23 · Static PE analysis')
page = st.sidebar.radio('Workspace', ['Overview', 'Live analyzer', 'Model comparison', 'Explainability', 'Stability & cost', 'Research files', 'About'])
st.sidebar.divider()
st.sidebar.caption('ClaMP Raw · 51 features · Real exported models')
st.title('SusCheck')
st.caption('Explainable malware detection using SVM and feature importance analysis')

if page == 'Overview':
    st.subheader('Experiment overview')
    a,b,c,d = st.columns(4)
    a.metric('Clean records', f"{schema['clean_rows']:,}")
    b.metric('Active features', schema['active_feature_count'])
    c.metric('Independent test', schema['test_rows'])
    d.metric('Best test accuracy', '99.23%')
    st.info('Random Forest achieved the highest held-out accuracy in the supplied ClaMP experiment. These are offline benchmark results, not a guarantee of real-world detection.')
    st.bar_chart(metrics.set_index('Model')[['Accuracy','Macro-F1']])
    st.write('Workflow: PE feature vector → saved median imputer → saved scaler (SVM only) → three classifiers → prediction and explanation.')
    st.caption('Original rows: 5,184 · removed duplicate records: 624 · train: 3,648 · test: 912.')
    st.caption('Recorded experiment: preprocessing was fitted before the inner tuning folds. The audited training notebook corrects this for a separate new run.')
elif page == 'Live analyzer':
    st.subheader('Classify a PE feature vector')
    st.warning('Academic prototype. A benign prediction does not prove a file is safe. Do not upload executable binaries or sensitive data. Only numerical feature CSV files are accepted.')
    try:
        predictor = load_predictor()
    except Exception as e:
        st.error(f'Model initialization failed: {e}')
        st.stop()
    mode = st.radio('Input source', ['Held-out example (true label: benign)', 'Edit example features', 'Upload one-row feature CSV'], horizontal=True)
    sample = predictor.sample()
    st.download_button('Download example CSV / input template', sample.to_csv(index=False), 'example_features.csv', 'text/csv')
    frame = sample
    if mode == 'Edit example features':
        editor = pd.DataFrame({'Feature': predictor.features, 'Value': sample.iloc[0].to_numpy()})
        edited = st.data_editor(editor, disabled=['Feature'], hide_index=True, num_rows='fixed', key='feature_editor', width='stretch')
        frame = edited.set_index('Feature')['Value'].to_frame().T
    elif mode == 'Upload one-row feature CSV':
        upload = st.file_uploader('CSV with exactly 51 named features and one row', type=['csv'])
        if upload is None:
            st.stop()
        if upload.size > 128_000:
            st.error('CSV exceeds 128 KB.')
            st.stop()
        try:
            frame = pd.read_csv(upload)
        except Exception:
            st.error('Could not read CSV.')
            st.stop()
    method = st.selectbox('Live explanation method', ['Random Forest · TreeSHAP', 'Linear SVM · margin contributions', 'RBF SVM · median replacement'])
    if st.button('Analyze features', type='primary'):
        try:
            with st.spinner('Running inference and explanation…'):
                result = predictor.predict(frame)
                explanation, desc = predictor.explain(frame, method)
            st.session_state['live_analysis'] = {
                'mode': mode,
                'method': method,
                'result': result,
                'explanation': explanation,
                'desc': desc,
            }
        except Exception as e:
            st.session_state.pop('live_analysis', None)
            st.error(f'Analysis failed: {e}')
    analysis = st.session_state.get('live_analysis')
    if analysis and analysis['mode'] == mode and analysis['method'] == method:
        result = analysis['result']
        explanation = analysis['explanation']
        desc = analysis['desc']
        st.dataframe(result, hide_index=True, column_config={'Malware probability': st.column_config.NumberColumn(format='%.4f')}, width='stretch')
        st.caption('Model-estimated probabilities, not certainty. SVC probability estimates may disagree with its class prediction.')
        if result['Prediction'].nunique() > 1:
            st.warning('Models disagree. Review the result rather than trusting a single classifier.')
        st.subheader('Live local explanation')
        st.caption(desc + ' Positive values support a higher malware score; negative values support a lower score.')
        st.bar_chart(explanation.head(10).set_index('Feature')['Contribution'], horizontal=True)
        st.dataframe(explanation, hide_index=True, width='stretch')
        st.download_button('Download predictions', result.to_csv(index=False), 'predictions.csv', 'text/csv')
        st.download_button('Download local explanation', explanation.to_csv(index=False), 'local_explanation.csv', 'text/csv')
elif page == 'Model comparison':
    st.subheader('Independent test evaluation')
    st.dataframe(metrics, hide_index=True, width='stretch')
    st.caption('Inference times represent the full 912-row test batch, not per-file latency.')
    for col, (_, row) in zip(st.columns(3), metrics.iterrows()):
        with col:
            st.markdown(f"**{row['Model']}**")
            st.dataframe(pd.DataFrame([[row.TN,row.FP],[row.FN,row.TP]], index=['Actual benign','Actual malware'], columns=['Pred. benign','Pred. malware']).astype(int), width='stretch')
    st.image(str(ROOT/'plots/01_model_performance_fpr.png'), caption='Original supplied evaluation figure')
elif page == 'Explainability':
    st.subheader('Offline global feature importance')
    for col, file, title in zip(st.columns(2), ['svm_permutation_importance.csv','rf_treeshap_importance.csv'], ['RBF SVM · Permutation Importance','Random Forest · TreeSHAP']):
        with col:
            st.markdown(f'**{title}**')
            imp = pd.read_csv(ARTIFACTS / file)
            st.dataframe(imp.head(10), hide_index=True, width='stretch')
            st.bar_chart(imp.head(10).set_index('Feature').iloc[:,0], horizontal=True)
    st.image(str(ROOT/'plots/02_top10_feature_overlap.png'), caption='Six shared top-10 features; Jaccard similarity 0.43')
    st.subheader('Previously computed local KernelSHAP and TreeSHAP')
    st.caption('Held-out sample 0, true label benign. This chart is archived research, not an explanation of a new input.')
    st.image(str(ROOT/'plots/03_sample0_local_attribution.png'))
    st.dataframe(pd.read_csv(ARTIFACTS/'individual_sample_explanation.csv').head(10), hide_index=True, width='stretch')
elif page == 'Stability & cost':
    st.subheader('Five-fold train-only stability')
    a,b=st.columns(2)
    a.metric('RBF SVM · Spearman ρ','0.6496 ± 0.0282')
    b.metric('Random Forest · Spearman ρ','0.9824 ± 0.0057')
    st.image(str(ROOT/'plots/04_five_fold_stability.png'))
    st.caption('Mean and standard deviation of pairwise rank correlations; not a confidence interval. Different models and explanation methods are compared together.')
    st.subheader('Computational cost (recorded Colab run)')
    st.dataframe(metrics[['Model','Tune Time (s)','Fit Time (s)','Inference (ms)']], hide_index=True, width='stretch')
    st.json(research['explanation_runtime_sec'])
elif page == 'Research files':
    st.subheader('Download recorded results')
    for path in sorted(ARTIFACTS.iterdir()):
        if path.suffix in {'.csv','.json'}:
            st.download_button(path.name,path.read_bytes(),path.name,key=path.name)
    for path in sorted((ROOT/'plots').glob('*.png')):
        st.download_button(path.name,path.read_bytes(),path.name,'image/png',key=path.name)
else:
    st.subheader('Project 23 · CY-701 Machine Learning')
    st.write('Compare Linear SVM, RBF SVM and Random Forest on static PE header features; evaluate prediction quality, computational cost and explanation stability.')
    st.write('CO1: ML mathematics; CO2: feature and computing requirements; CO3: model implementation and evaluation; CO4: design trade-offs. Proposed SDG alignment: 9 and 16.')
    st.markdown('Dataset: [ClaMP original repository](https://github.com/urwithajit9/ClaMP) · [Mendeley Data](https://data.mendeley.com/datasets/xvyv59vwvz/1).')
    st.write('Limitations: feature-vector input only; no raw PE parser or dynamic analysis. No live KernelSHAP training background was included in the export. Live RBF median replacement is a separate diagnostic. The stored results are not independent validation of real-world malware detection.')
