import unittest

import numpy as np
import pandas as pd

from src.classification.cleaning import handle_missing, remove_invalid_rows
from src.classification.feature_sets import get_feature_columns


class ClassificationTests(unittest.TestCase):
    def test_feature_set_excludes_outcome_and_lifecycle_columns(self):
        numeric, categorical = get_feature_columns("classification")
        excluded = {"IsCanceled", "ReservationStatus", "ReservationStatusDate",
                    "AssignedRoomType", "BookingChanges", "DaysInWaitingList"}
        self.assertFalse(excluded.intersection(numeric + categorical))
        self.assertIn("ADR", numeric)

    def test_imported_cleaning_rules(self):
        frame = pd.DataFrame({"Adults": [1, 0, 1, 1], "Children": [np.nan] * 4,
                              "Babies": [0] * 4, "ADR": [100, 100, -1, 1001],
                              "Country": [None] * 4, "Agent": [None] * 4,
                              "Company": [None] * 4})
        cleaned = remove_invalid_rows(handle_missing(frame))
        self.assertEqual(cleaned.index.tolist(), [0])
        self.assertEqual(cleaned.iloc[0]["HasCompany"], 0)


if __name__ == "__main__":
    unittest.main()
