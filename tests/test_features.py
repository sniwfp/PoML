"""Контракт признаков: строки, пропуски, новые категории и отсутствие утечки."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from config import ANOMALY_FEATURES, MISSING_VALUES
from src.features import MISSING_CATEGORY, build_features, get_feature_columns


class FeatureTests(unittest.TestCase):
    def test_codes_interaction_and_row_order(self):
        data = pd.DataFrame({"CIPCODE": ["0101", "1101", "0101"], "CREDLEV": ["3", "5", "5"]},
                            index=pd.Index([8, 2, 8], name="source_row"))
        original = data.copy(deep=True)
        result = build_features(data, "program_extended")
        pd.testing.assert_index_equal(result.index, data.index)
        self.assertEqual(result.CIP2.tolist(), ["01", "11", "01"])
        self.assertEqual(result.CIP_CREDLEV.tolist(), ["0101|3", "1101|5", "0101|5"])
        self.assertEqual(result.CIPCODE.tolist(), data.CIPCODE.tolist())
        pd.testing.assert_frame_equal(data, original)

    def test_missing_markers_and_partial_pairs(self):
        values = [None, np.nan, pd.NA, *MISSING_VALUES, " NULL "]
        data = pd.DataFrame({"CIPCODE": values, "CREDLEV": [3.0] * len(values)})
        result = build_features(data, "program_extended")
        self.assertTrue(result.CIPCODE.eq(MISSING_CATEGORY).all())
        self.assertTrue(result.CIP2.eq(MISSING_CATEGORY).all())
        self.assertTrue(result.CIP_CREDLEV.eq(f"{MISSING_CATEGORY}|3").all())
        data = pd.DataFrame({"CIPCODE": ["0101", None], "CREDLEV": [None, None]})
        result = build_features(data, "program_extended")
        self.assertEqual(result.CIP_CREDLEV.tolist(),
                         [f"0101|{MISSING_CATEGORY}", f"{MISSING_CATEGORY}|{MISSING_CATEGORY}"])
        self.assertFalse(result.isna().any().any())

    def test_unknown_valid_category_and_stable_schema(self):
        train = pd.DataFrame({"CIPCODE": ["0101", "1101"], "CREDLEV": ["3", "5"]})
        val = pd.DataFrame({"CIPCODE": ["9999", None], "CREDLEV": ["8", "1"]})
        fit_x = build_features(train, "program_extended")
        val_x = build_features(val, "program_extended")
        self.assertEqual(list(fit_x), list(val_x))
        self.assertEqual(val_x.iloc[0].CIPCODE, "9999")
        encoder = OneHotEncoder(handle_unknown="ignore").fit(fit_x)
        self.assertEqual(encoder.transform(val_x).shape, (2, encoder.transform(fit_x).shape[1]))

    def test_row_local_and_independent_of_target_and_other_fields(self):
        data = pd.DataFrame({"CIPCODE": ["0101", "1101", None], "CREDLEV": [3, 5, 1],
                             "EARN_MDN_4YR": [1, 2, 3], "UNITID": [1, 2, 3],
                             "ADM_RATE": [0.1, 0.2, 0.3]})
        expected = build_features(data, "all_allowed")
        pd.testing.assert_frame_equal(expected, build_features(data[["CIPCODE", "CREDLEV"]], "all_allowed"))
        data["EARN_MDN_4YR"] = [1e10, -1, np.nan]
        data["ADM_RATE"] = np.nan
        data["UNITID"] = 100
        pd.testing.assert_frame_equal(expected, build_features(data, "all_allowed"))
        pieces = pd.concat([build_features(data.iloc[[i]], "all_allowed") for i in range(len(data))])
        pd.testing.assert_frame_equal(expected, pieces)

    def test_empty_input_and_feature_sets(self):
        data = pd.DataFrame({"CIPCODE": pd.Series(dtype=str), "CREDLEV": pd.Series(dtype=str)})
        for name in ("program_base", "program_extended", "all_allowed"):
            columns, numeric = get_feature_columns(name)
            self.assertEqual(list(build_features(data, name)), columns)
            self.assertEqual(numeric, [])
            columns.append("EARN_MDN_4YR")
            self.assertNotIn("EARN_MDN_4YR", get_feature_columns(name)[0])
        pd.testing.assert_frame_equal(build_features(data, "all_allowed"),
                                      build_features(data, "program_extended"))
        for name in ("institution_only", "selected", "typo"):
            with self.assertRaises(ValueError):
                get_feature_columns(name)

    def test_invalid_codes_and_missing_columns_fail_explicitly(self):
        for cip in (101, "101", "1.01", "010101", "abcd", "01|3"):
            with self.subTest(cip=cip), self.assertRaisesRegex(ValueError, "CIPCODE"):
                build_features(pd.DataFrame({"CIPCODE": [cip], "CREDLEV": [3]}))
        for level in (0, 9, 3.5, "Bachelor"):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, "CREDLEV"):
                build_features(pd.DataFrame({"CIPCODE": ["0101"], "CREDLEV": [level]}))
        with self.assertRaisesRegex(ValueError, "Не хватает"):
            build_features(pd.DataFrame({"CIPCODE": ["0101"]}))
        with self.assertRaisesRegex(ValueError, "уникальны"):
            build_features(pd.DataFrame([["0101", "0101", 3]], columns=["CIPCODE", "CIPCODE", "CREDLEV"]))
        clean = build_features(pd.DataFrame({"CIPCODE": [" 01.01 "], "CREDLEV": [3.0]}))
        self.assertEqual(clean.iloc[0].tolist(), ["0101", "3"])

    def test_registry_matches_allowed_output_and_blocks_anomaly_fields(self):
        root = Path(__file__).resolve().parents[1]
        registry = pd.read_csv(root / "experiments/stage3/features/feature_registry.csv")
        self.assertTrue(registry.feature.is_unique)
        self.assertEqual(set(registry.status), {"allowed", "excluded", "unconfirmed"})
        allowed = set(registry.loc[registry.status.eq("allowed"), "feature"])
        self.assertEqual(allowed, set(get_feature_columns("all_allowed")[0]))
        self.assertTrue(registry.set_index("feature").loc[ANOMALY_FEATURES, "status"].eq("unconfirmed").all())
        self.assertFalse(registry[["source", "period", "availability", "reason", "evidence"]].isna().any().any())


if __name__ == "__main__":
    unittest.main()
