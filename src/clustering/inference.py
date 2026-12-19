"""Explicit out-of-sample assignment for clustering models without predict()."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.clustering.data import make_features


class NearestClusterAssigner:
    """Assign to the nearest fitted reference; DBSCAN rejects points beyond eps.

    This extends existing labels for GUI use. It does not refit either algorithm.
    """

    def __init__(self, preprocessor, reference_values, reference_labels, eps=None):
        self.preprocessor = preprocessor
        self.reference_labels = np.asarray(reference_labels, dtype=int)
        self.eps = eps
        if len(reference_values) != len(self.reference_labels) or not len(reference_values):
            raise ValueError("Reference vectors and labels must have the same nonzero length")
        if (self.reference_labels < 0).any():
            raise ValueError("Reference labels must be assigned clusters")
        self.neighbors = NearestNeighbors(n_neighbors=1).fit(reference_values)

    def predict(self, raw_bookings):
        values = self.preprocessor.transform(make_features(raw_bookings))
        distances, indices = self.neighbors.kneighbors(values)
        labels = self.reference_labels[indices[:, 0]].copy()
        if self.eps is not None:
            labels[distances[:, 0] > self.eps] = -1
        return labels
