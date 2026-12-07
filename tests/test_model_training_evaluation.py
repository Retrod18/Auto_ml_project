import unittest
from unittest.mock import Mock

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import UndefinedMetricWarning

from src.model_training_evaluation import train_and_evaluate_models


class ModelEvaluationTests(unittest.TestCase):
    def test_ranks_regression_models_with_scores_below_minus_one(self):
        train = pd.DataFrame({"feature": [0, 1, 2], "target": [0, 0, 0]})
        test = pd.DataFrame({"feature": [3, 4], "target": [10, 12]})
        models = {
            "zero": DummyRegressor(strategy="constant", constant=0),
            "four": DummyRegressor(strategy="constant", constant=4),
        }

        result = train_and_evaluate_models(train, test, "target", "regression", models)

        self.assertEqual(result["all_model_reports"]["zero"]["r2_score"], -121)
        self.assertEqual(result["all_model_reports"]["four"]["r2_score"], -49)
        self.assertEqual(result["best_model_name"], "four")
        self.assertEqual(result["best_model_score"], -49)

    def test_reports_an_undefined_regression_score(self):
        train = pd.DataFrame({"feature": [0, 1], "target": [0, 1]})
        test = pd.DataFrame({"feature": [2], "target": [2]})
        models = {"mean": DummyRegressor()}

        with self.assertWarns(UndefinedMetricWarning):
            result = train_and_evaluate_models(train, test, "target", "regression", models)

        self.assertIsNone(result["best_model_name"])
        self.assertEqual(result["all_model_reports"]["mean"]["r2_score"], "N/A (undefined score)")

    def test_preserves_classification_ranking(self):
        train = pd.DataFrame({"feature": [0, 1], "target": ["no", "yes"]})
        test = pd.DataFrame({"feature": [2, 3, 4], "target": ["no", "no", "yes"]})
        models = {
            "yes": DummyClassifier(strategy="constant", constant="yes"),
            "no": DummyClassifier(strategy="constant", constant="no"),
        }

        result = train_and_evaluate_models(train, test, "target", "classification", models)

        self.assertEqual(result["best_model_name"], "no")
        self.assertAlmostEqual(result["best_model_score"], 2 / 3)

    def test_fits_each_clustering_model_once(self):
        features = pd.DataFrame({"feature": [0.0, 0.1, 9.9, 10.0]})
        model = Mock(wraps=AgglomerativeClustering(n_clusters=2))

        result = train_and_evaluate_models(features, features, None, "clustering", {"two": model})

        model.fit.assert_not_called()
        model.fit_predict.assert_called_once_with(features)
        self.assertEqual(result["best_model_name"], "two")
        self.assertGreater(result["best_model_score"], 0.9)

    def test_reports_clusterings_that_cannot_have_a_silhouette_score(self):
        features = pd.DataFrame({"feature": [0, 1, 2, 3]})
        models = {
            "all_noise": DBSCAN(eps=0.1, min_samples=2),
            "all_singletons": AgglomerativeClustering(n_clusters=len(features)),
        }

        result = train_and_evaluate_models(features, features, None, "clustering", models)

        self.assertIsNone(result["best_model_name"])
        self.assertEqual(result["best_model_score"], -1)
        for name in models:
            with self.subTest(model=name):
                self.assertTrue(result["all_model_reports"][name]["silhouette_score"].startswith("N/A"))


if __name__ == "__main__":
    unittest.main()
