"""Run with: python -m unittest discover -s tests -v"""
import unittest
import numpy as np
import pandas as pd

from cropwise_core import load_assets, predict_ranked, input_warnings


class CropWiseCoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_assets()

    def test_features_and_class_order(self):
        a = self.assets
        self.assertEqual(len(a['features']), 16)
        self.assertEqual(a['features'], a['metadata']['features'])
        self.assertEqual(a['bundle']['class_names'], a['metadata']['class_names'])

    def test_all_held_out_examples_match_direct_model(self):
        a = self.assets
        feats = a['features']
        data = a['examples']
        direct = a['bundle']['model'].predict_proba(data[feats])
        class_ids = a['bundle']['model'].classes_
        enc = a['bundle']['label_encoder']
        for idx, row in data.iterrows():
            result = predict_ranked(a['bundle'], row[feats].to_dict())
            order = np.argsort(direct[idx], kind='stable')[::-1]
            expected = enc.inverse_transform(class_ids[order]).tolist()
            self.assertEqual(result['Crop'].tolist(), expected)
            self.assertTrue(np.allclose(result['Model score'], direct[idx, order]))
            self.assertAlmostEqual(float(result['Model score'].sum()), 1.0, places=5)

    def test_out_of_range_warning_and_input_validation(self):
        a = self.assets
        values = {entry['feature']: entry['default'] for entry in a['schema']}
        self.assertEqual(input_warnings(values, a['schema']), [])
        values['rainfall'] = -10
        found = input_warnings(values, a['schema'])
        self.assertTrue(any('negative' in s for s in found))
        with self.assertRaises(ValueError):
            predict_ranked(a['bundle'], {**values, 'unknown_field': 9})

if __name__ == '__main__':
    unittest.main()
