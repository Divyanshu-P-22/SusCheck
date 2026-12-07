import unittest
import numpy as np
import pandas as pd
from inference import Predictor, ARTIFACTS

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Predictor()
        cls.x = cls.p.sample()
    def test_sample_and_preprocessing(self):
        raw, scaled = self.p.prepare(self.x)
        expected = pd.read_csv(ARTIFACTS/'individual_sample_explanation.csv').set_index('Feature').loc[self.p.features,'Scaled_Value']
        np.testing.assert_allclose(scaled.iloc[0], expected, rtol=1e-6, atol=1e-8)
        self.assertEqual(raw.shape,(1,51))
    def test_predictions(self):
        result = self.p.predict(self.x)
        self.assertEqual(list(result.Prediction), ['Benign']*3)
        self.assertTrue(result['Malware probability'].between(0,1).all())
    def test_order(self):
        pd.testing.assert_frame_equal(self.p.predict(self.x),self.p.predict(self.x.iloc[:,::-1]))
    def test_bad_inputs(self):
        for bad in [self.x.iloc[:,:-1], pd.concat([self.x,self.x]), self.x.assign(extra=1), self.x.assign(e_cblp=np.inf)]:
            with self.assertRaises(ValueError): self.p.predict(bad)
    def test_explanations(self):
        for method in ['Random Forest · TreeSHAP','Linear SVM · margin contributions','RBF SVM · median replacement']:
            result, _ = self.p.explain(self.x,method)
            self.assertEqual(set(result.Feature),set(self.p.features))
            self.assertTrue(np.isfinite(result.Contribution).all())
    def test_metrics(self):
        table = pd.read_csv(ARTIFACTS/'metrics_summary.csv')
        for _,r in table.iterrows():
            self.assertAlmostEqual((r.TN+r.TP)/(r.TN+r.TP+r.FN+r.FP),r.Accuracy,places=4)
            self.assertAlmostEqual(r.FP/(r.FP+r.TN),r.FPR,places=4)

if __name__ == '__main__': unittest.main()
