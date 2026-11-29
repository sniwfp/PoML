"""Проверки порядка строк, пропусков и отсутствия утечки между фолдами."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import ANOMALY_FEATURES, GROUP_COL, TARGET
from src.ml_anomalies import detect_isolation_forest, isolation_forest_scores
from src.train import _check_splits, _model_features, run_anomaly_experiments


def sample_data():
    rng = np.random.default_rng(9)
    data = pd.DataFrame(rng.normal(size=(120, len(ANOMALY_FEATURES))), columns=ANOMALY_FEATURES)
    data["row_id"] = [f"row_{i}" for i in range(len(data))]
    data[GROUP_COL] = np.repeat(np.arange(12).astype(str), 10)
    data["CIPCODE"] = np.tile(["0101", "0201", None], 40)
    data["CREDLEV"] = "3"
    data[TARGET] = rng.normal(50000, 5000, len(data))
    data.index = np.arange(len(data)) * 3 + 7  # .iloc, а не .loc
    return data


class AnomalyTests(unittest.TestCase):
    def test_scores_are_reproducible_and_match_mask(self):
        data = sample_data()
        data.loc[data.index[:20], ANOMALY_FEATURES[0]] = np.nan
        data[ANOMALY_FEATURES[-1]] = np.nan
        original = data.copy(deep=True)
        mask, scores = isolation_forest_scores(data)
        np.testing.assert_array_equal(mask, scores > 0)
        np.testing.assert_array_equal(mask, detect_isolation_forest(data))
        self.assertEqual(mask.dtype, np.dtype(bool))
        self.assertEqual(len(scores), len(data))
        self.assertTrue(np.isfinite(scores).all())
        pd.testing.assert_frame_equal(original, data)

    def test_constant_and_missing_features_do_not_create_outliers(self):
        data = pd.DataFrame(1.0, index=range(20), columns=ANOMALY_FEATURES)
        data[ANOMALY_FEATURES[0]] = np.nan
        self.assertFalse(detect_isolation_forest(data).any())
        data[:] = np.nan
        self.assertFalse(detect_isolation_forest(data).any())

    def test_categories_and_train_only_medians(self):
        fit = pd.DataFrame({"CIPCODE": ["0101", None, "PS"], "number": [1.0, np.nan, 3.0]})
        val = pd.DataFrame({"CIPCODE": ["9999", "NULL"], "number": [10000.0, np.nan]})
        with patch("src.train.FEATURES", ["CIPCODE", "number"]), \
                patch("src.train.CATEGORICAL_FEATURES", ["CIPCODE"]), \
                patch("src.train.NUMERICAL_FEATURES", ["number"]):
            fit_x, val_x = _model_features(fit, val)
        self.assertEqual(fit_x.loc[1, "number"], 2.0)
        self.assertEqual(val_x.loc[1, "number"], 2.0)
        self.assertEqual(val_x.loc[0, "number"], 10000.0)
        self.assertEqual(fit_x.loc[0, "CIPCODE"], "0101")
        self.assertEqual(val_x.loc[1, "CIPCODE"], "__MISSING__")

    def test_overlapping_groups_and_repeated_validation_are_rejected(self):
        data = sample_data()
        splits = list(GroupKFold(3).split(data, groups=data[GROUP_COL]))
        _check_splits(data, splits)
        with self.assertRaises(ValueError):
            _check_splits(data, [splits[0], splits[0]])
        data[GROUP_COL] = "same_group"
        with self.assertRaises(ValueError):
            _check_splits(data, splits)

    def test_detectors_see_only_train_and_validation_never_shrinks(self):
        data = sample_data()
        original = data.copy(deep=True)
        splits = list(GroupKFold(3).split(data, groups=data[GROUP_COL]))
        detector_inputs, fit_inputs, prediction_inputs = [], [], []

        def detector(values):
            detector_inputs.append(values.index.to_numpy())
            mask = np.zeros(len(values), dtype=bool)
            mask[0] = True
            return mask

        class MeanRegressor:
            def __init__(self, **kwargs):
                pass

            def fit(self, X, y, **kwargs):
                fit_inputs.append(X.index.to_numpy())
                self.mean = y.mean()

            def predict(self, X):
                prediction_inputs.append(X.index.to_numpy())
                return np.full(len(X), self.mean)

        with tempfile.TemporaryDirectory() as folder, \
                patch("src.train.detect_iqr", side_effect=detector), \
                patch("src.train.detect_isolation_forest", side_effect=detector), \
                patch("src.train.CatBoostRegressor", MeanRegressor):
            result = run_anomaly_experiments(data, splits, output_dir=folder)
            folds = pd.read_csv(Path(folder) / "fold_metrics.csv")
            self.assertEqual(len(result), 3)
            self.assertEqual(len(folds), 9)
            self.assertTrue(np.isfinite(result["mae_oof"]).all())
            self.assertEqual(folds.loc[folds.experiment.eq("EXP_01"), "removed_rows"].sum(), 0)
        for fold, (fit_idx, val_idx) in enumerate(splits):
            train_index, val_index = data.index[fit_idx], data.index[val_idx]
            for offset in (0, 1):
                np.testing.assert_array_equal(detector_inputs[fold * 2 + offset], train_index)
            for offset in range(3):
                np.testing.assert_array_equal(prediction_inputs[fold * 3 + offset], val_index)
                expected = train_index if offset == 0 else train_index[1:]
                np.testing.assert_array_equal(fit_inputs[fold * 3 + offset], expected)
        pd.testing.assert_frame_equal(original, data)


if __name__ == "__main__":
    unittest.main()
