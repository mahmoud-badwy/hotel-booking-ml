"""Focused checks for the independent unsupervised clustering workflow."""
import unittest

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src.clustering.data import make_features
from src.clustering.experiments import candidates, fit_model, internal_scores
from src.clustering.inference import NearestClusterAssigner
from src.clustering.preprocessing import build_preprocessor


class ClusteringTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "LeadTime": [0, 14, 90, 210, 3, 45],
            "StaysInWeekendNights": [0, 1, 2, 0, 1, 2],
            "StaysInWeekNights": [1, 2, 5, 1, 3, 4],
            "Adults": [1, 2, 2, 1, 3, 2],
            "Children": [0, np.nan, 1, 0, 2, 1],
            "Babies": [0, 0, 0, 0, 1, 0],
            "Meal": ["BB", "SC", "Undefined", "BB", "HB", "SC"],
            "MarketSegment": ["Direct", "Online TA", "Direct", "Groups", "Direct", "Groups"],
            "CustomerType": ["Transient", "Transient", "Contract", "Transient", "Group", "Group"],
            "ReservedRoomType": ["A", "B", "A", "C", "B", "A"],
        })

    def test_outcome_columns_cannot_change_features(self):
        first = self.frame()
        second = first.copy()
        for column in ("IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"):
            first[column] = 0
            second[column] = "different outcome"
        pd.testing.assert_frame_equal(make_features(first), make_features(second))
        self.assertEqual(make_features(first)["TotalNights"].tolist(), [1, 3, 7, 1, 4, 6])

    def test_invalid_inputs_and_unseen_categories(self):
        bad = self.frame()
        bad.loc[0, "Adults"] = -1
        with self.assertRaises(ValueError):
            make_features(bad)
        features = make_features(self.frame())
        prep = build_preprocessor().fit(features)
        new = features.iloc[[0]].copy()
        new.loc[new.index[0], "Meal"] = "New meal code"
        self.assertTrue(np.isfinite(prep.transform(new)).all())

    def test_all_three_search_spaces_and_scores(self):
        self.assertEqual(len(candidates("kmeans", [2, 3])), 2)
        self.assertEqual(len(candidates("agglomerative", [2, 3])), 6)
        self.assertEqual(len(candidates("gmm", [2, 3])), 4)
        values = np.array([[0., 0.], [0., 1.], [1., 0.],
                           [10., 10.], [10., 11.], [11., 10.]])
        for algorithm, params in (("kmeans", {"n_clusters": 2, "n_init": 2}),
                                  ("agglomerative", {"n_clusters": 2, "linkage": "ward"}),
                                  ("gmm", {"n_clusters": 2, "covariance_type": "diag"})):
            _, labels = fit_model(algorithm, params, values, seed=42)
            self.assertEqual(len(np.unique(labels)), 2)
            self.assertGreater(internal_scores(values, labels, np.arange(6))["silhouette"], 0.7)

    def test_weighted_dbscan_preserves_labels_for_repeated_vectors(self):
        values = np.array([[10.0], [0.0], [100.0], [0.0], [10.0], [0.1], [10.1]])
        params = {"eps": 0.2, "min_samples": 3}
        expected = DBSCAN(**params).fit_predict(values)
        _, labels = fit_model("dbscan", params, values, seed=42)
        np.testing.assert_array_equal(labels, expected)
        self.assertEqual(int(labels[2]), -1)

    def test_noise_is_excluded_from_metrics_and_cluster_sizing(self):
        values = np.array([[0.0], [0.1], [10.0], [10.1], [100.0]])
        labels = np.array([0, 0, 1, 1, -1])
        scores = internal_scores(values, labels, np.arange(len(values)))
        self.assertEqual(scores["observed_clusters"], 2)
        self.assertEqual(scores["noise_percent"], 20.0)
        self.assertEqual(scores["smallest_cluster_percent"], 40.0)
        self.assertEqual(scores["silhouette_scored_rows"], 4)
        self.assertAlmostEqual(scores["silhouette"], silhouette_score(values[:4], labels[:4]))
        self.assertAlmostEqual(scores["davies_bouldin"], davies_bouldin_score(values[:4], labels[:4]))
        all_noise = internal_scores(values, np.full(len(values), -1), np.arange(len(values)))
        self.assertEqual(all_noise["observed_clusters"], 0)
        self.assertEqual(all_noise["smallest_cluster_percent"], 0.0)
        self.assertTrue(np.isnan(all_noise["silhouette"]))

    def test_out_of_sample_assigners_keep_reference_labels_and_reject_dbscan_noise(self):
        frame = self.frame()
        values = build_preprocessor().fit(make_features(frame))
        transformed = values.transform(make_features(frame))
        labels = np.array([3, 7])
        nearest = NearestClusterAssigner(values, transformed[[0, 2]], labels)
        self.assertEqual(nearest.predict(frame.iloc[[0]])[0], 3)
        self.assertEqual(nearest.predict(frame.iloc[[2]])[0], 7)
        density = NearestClusterAssigner(values, transformed[[0, 2]], labels, eps=0.0)
        self.assertEqual(density.predict(frame.iloc[[0]])[0], 3)
        self.assertEqual(density.predict(frame.iloc[[3]])[0], -1)


if __name__ == "__main__":
    unittest.main()
