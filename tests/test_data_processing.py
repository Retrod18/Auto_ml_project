import unittest

import pandas as pd

from src.data_processing import process_data


class TargetProcessingTests(unittest.TestCase):
    def test_preserves_rare_numeric_labels(self):
        data = pd.DataFrame({"feature": range(25), "selected label": [0] * 22 + [1] * 3})

        cleaned = process_data(data, target_variable="selected label")

        pd.testing.assert_series_equal(
            cleaned["SelectedLabel"], data["selected label"].rename("SelectedLabel")
        )

    def test_drops_unlabeled_rows_and_keeps_features_aligned(self):
        data = pd.DataFrame(
            {
                "raw feature": ["1", "2", "3", "4", "5"],
                "sale price": [None, 10.5, None, 10000.7, None],
            },
            index=[11, 12, 13, 12, 14],
        )

        cleaned = process_data(data, target_variable="sale price")

        pd.testing.assert_series_equal(
            cleaned["SalePrice"], data["sale price"].dropna().rename("SalePrice")
        )
        self.assertEqual(cleaned["RawFeature"].tolist(), [2, 4])

    def test_leaves_numeric_looking_labels_as_strings(self):
        data = pd.DataFrame({"feature": range(3), "code": ["001", "002", "001"]})

        cleaned = process_data(data, target_variable="code")

        pd.testing.assert_series_equal(cleaned["Code"], data["code"].rename("Code"))

    def test_rejects_a_target_without_labels(self):
        data = pd.DataFrame({"feature": [1, 2], "outcome": [None, None]})

        with self.assertRaisesRegex(ValueError, "Target column 'Outcome' has no labeled rows"):
            process_data(data, target_variable="outcome")

    def test_rejects_a_target_name_collision(self):
        data = pd.DataFrame({"target class": [0, 1], "target_class": [1, 0]})

        with self.assertRaisesRegex(ValueError, "Expected exactly one target column"):
            process_data(data, target_variable="target class")

    def test_rejects_a_target_name_that_normalizes_to_empty(self):
        data = pd.DataFrame({"feature": [1, 2], "?": [0, 1]})

        with self.assertRaisesRegex(ValueError, "The target column name needs"):
            process_data(data, target_variable="?")

    def test_unsupervised_cleanup_still_treats_all_columns_as_features(self):
        data = pd.DataFrame({"feature": range(5), "amount": [0.0, 0.0, 0.0, 0.0, 100.0]})

        cleaned = process_data(data)

        self.assertEqual(cleaned["Amount"].tolist(), [0.0] * 5)


if __name__ == "__main__":
    unittest.main()
