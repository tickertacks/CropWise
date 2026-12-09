"""Test the read-only EDA section against the original ML_EDA.ipynb source data."""
import unittest
from pathlib import Path

import numpy as np

from cropwise_core import load_assets
from cropwise_eda import (load_eda_data, crop_comparison_stats,
                           crop_boxplot, pearson_corr, feature_scatterplot,
                           correlation_heatmap)

ROOT = Path(__file__).resolve().parents[1]


class CropWiseEDATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_assets(ROOT)
        cls.data = load_eda_data(
            ROOT, cls.assets["features"], cls.assets["bundle"]["class_names"]
        )

    def test_dataset_unchanged_and_consistent(self):
        self.assertEqual(len(self.data), 50000)
        self.assertEqual(len(self.assets["features"]), 16)
        self.assertEqual(self.data["label"].value_counts().to_dict(),
                         dict.fromkeys(self.assets["bundle"]["class_names"], 5000))
        self.assertEqual(list(self.data.columns), ["id"] + self.assets["features"] + ["label"])

    def test_crop_distributions_use_original_rows(self):
        stats = crop_comparison_stats(self.data, "rainfall", ("cotton", "chickpea"))
        self.assertEqual(stats["Observations"].tolist(), [5000, 5000])
        for crop in ("cotton", "chickpea"):
            original_median = self.data.loc[self.data.label == crop, "rainfall"].median()
            computed_median = stats.loc[stats.Crop == crop, "Median"].iloc[0]
            self.assertAlmostEqual(float(computed_median), float(original_median))
        figure = crop_boxplot(self.data, "rainfall", ("cotton", "chickpea"),
                              "Annual rainfall", "mm/year")
        self.assertEqual(len(figure.data), 2)
        self.assertTrue(all(trace.boxpoints is False for trace in figure.data))

    def test_correlations_match_uploaded_eda(self):
        r = pearson_corr(self.data, "temperature", "temp_min_month")
        self.assertAlmostEqual(r, 0.9508038056706183, places=7)
        self.assertAlmostEqual(r,
            self.data[self.assets["features"]].corr().loc["temperature", "temp_min_month"])
        scatter = feature_scatterplot(self.data, "temperature", "temp_min_month",
                                      "Annual temperature", "Coldest month", "C", "C")
        self.assertEqual(len(scatter.data), 10)
        self.assertEqual(sum(len(trace.x) for trace in scatter.data), 3000)
        heatmap = correlation_heatmap(self.data, self.assets["features"])
        self.assertEqual(np.asarray(heatmap.data[0].z).shape, (16, 16))

    def test_same_crop_comparison_rejected(self):
        with self.assertRaises(ValueError):
            crop_comparison_stats(self.data, "rainfall", ("cotton", "cotton"))


if __name__ == "__main__":
    unittest.main()
