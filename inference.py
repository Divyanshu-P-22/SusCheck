"""Load only repository-owned artifacts; validate numerical PE feature vectors."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
NAMES = {'svm_linear': 'Linear SVM', 'svm_rbf': 'RBF SVM', 'random_forest': 'Random Forest'}

class Predictor:
    def __init__(self):
        if sklearn.__version__ != '1.6.1':
            raise RuntimeError(f'Expected scikit-learn 1.6.1, found {sklearn.__version__}. Install requirements.txt.')
        self.schema = json.loads((ARTIFACTS / 'feature_schema.json').read_text(encoding='utf-8'))
        self.features = self.schema['active_features']
        self.models = joblib.load(ARTIFACTS / 'models.joblib')
        self.imputer = joblib.load(ARTIFACTS / 'imputer.joblib')
        self.scaler = joblib.load(ARTIFACTS / 'scaler.joblib')
        if len(self.features) != 51 or len(set(self.features)) != 51 or set(self.models) != set(NAMES):
            raise RuntimeError('Unexpected artifact schema.')
        for estimator in [self.imputer, self.scaler, *self.models.values()]:
            if estimator.n_features_in_ != len(self.features):
                raise RuntimeError('Artifact feature count mismatch.')
            if hasattr(estimator, 'feature_names_in_') and list(estimator.feature_names_in_) != self.features:
                raise RuntimeError('Artifact feature order mismatch.')
        for model in self.models.values():
            if list(model.classes_) != [0, 1]:
                raise RuntimeError('Unexpected class order.')
        self._tree_explainer = None

    def sample(self):
        data = pd.read_csv(ARTIFACTS / 'individual_sample_explanation.csv').set_index('Feature')
        return data.loc[self.features, 'Raw_Value'].to_frame().T.reset_index(drop=True)

    def validate(self, frame):
        if not isinstance(frame, pd.DataFrame) or len(frame) != 1:
            raise ValueError('Provide exactly one feature row.')
        if not frame.columns.is_unique or set(frame.columns) != set(self.features):
            raise ValueError('Expected all 51 unique schema columns, no additional columns.')
        try:
            values = frame.loc[:, self.features].apply(pd.to_numeric, errors='raise').astype(float)
        except (TypeError, ValueError) as e:
            raise ValueError('Feature values must be numeric or blank.') from e
        if np.isinf(values.to_numpy()).any() or values.isna().all(axis=1).any():
            raise ValueError('Infinite values and completely blank rows are not accepted.')
        return values

    def prepare(self, frame):
        raw = self.validate(frame)
        imputed = pd.DataFrame(self.imputer.transform(raw), columns=self.features)
        scaled = pd.DataFrame(self.scaler.transform(imputed), columns=self.features)
        if not np.isfinite(scaled.to_numpy()).all():
            raise ValueError('Values exceed the supported numerical range.')
        return imputed, scaled

    def predict(self, frame):
        raw, scaled = self.prepare(frame)
        result = []
        for key, name in NAMES.items():
            model = self.models[key]
            x = raw if key == 'random_forest' else scaled
            label = int(model.predict(x)[0])
            probability = float(model.predict_proba(x)[0, 1])
            result.append({'Model': name, 'Prediction': 'Malware' if label else 'Benign', 'Malware probability': probability})
        return pd.DataFrame(result)

    def explain(self, frame, method):
        raw, scaled = self.prepare(frame)
        if method == 'Random Forest · TreeSHAP':
            import shap
            if self._tree_explainer is None:
                self._tree_explainer = shap.TreeExplainer(self.models['random_forest'])
            sv = self._tree_explainer.shap_values(raw)
            vals = np.asarray(sv[1] if isinstance(sv, list) else sv[:, :, 1])[0]
            desc = 'Live TreeSHAP: contribution to malware probability relative to the tree explainer baseline.'
        elif method == 'Linear SVM · margin contributions':
            vals = self.models['svm_linear'].coef_[0] * scaled.to_numpy()[0]
            desc = 'Live linear coefficient × standardized value. Contributions sum to the decision margin minus intercept; not SHAP or probability.'
        elif method == 'RBF SVM · median replacement':
            model = self.models['svm_rbf']
            x = scaled.to_numpy()[0]
            med = pd.DataFrame([self.imputer.statistics_], columns=self.features)
            baseline = self.scaler.transform(med)[0]
            changed = np.tile(x, (len(x), 1))
            np.fill_diagonal(changed, baseline)
            original = model.predict_proba(scaled)[0, 1]
            vals = original - model.predict_proba(pd.DataFrame(changed, columns=self.features))[:, 1]
            desc = 'Live one-feature-at-a-time replacement with the training median; probability difference, not KernelSHAP or additive attribution.'
        else:
            raise ValueError('Unknown explanation method.')
        table = pd.DataFrame({'Feature': self.features, 'Contribution': vals})
        table = table.iloc[np.argsort(-np.abs(vals))].reset_index(drop=True)
        return table, desc
