"""Quick checks on small made-up data. Run: python -m unittest"""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from predict import score
from train_model import build_pipeline, find_suspicious_columns, make_features, rates_by_group, to_probability


def fake_loans(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "ID": range(n), "Gender": "Male", "age": "25-34", "rate_of_interest": 4.0,
        "income": rng.integers(0, 3, n) * 1000.0, "loan_amount": rng.integers(1, 9, n) * 1e5,
        "Region": rng.choice(["North", "south"], n), "Status": rng.integers(0, 2, n)})


class LoanTests(unittest.TestCase):
    def test_leaking_and_personal_columns_are_removed(self):
        X = make_features(fake_loans())
        self.assertEqual(set(X.columns), {"income", "loan_amount", "Region"})
        self.assertFalse((X["income"] == 0).any())

    def test_blank_cells_that_reveal_the_target_are_found(self):
        y = pd.Series([1] * 400 + [0] * 400)
        X = pd.DataFrame({"leak": [np.nan] * 400 + [1.0] * 400, "fine": [1.0, 2.0] * 400})
        self.assertEqual(list(find_suspicious_columns(X, y)), ["leak"])

    def test_probability_of_a_neutral_score_is_the_default_rate(self):
        self.assertAlmostEqual(to_probability(np.array([0.5]), 0.25)[0], 0.25)

    def test_group_rates(self):
        rates = rates_by_group([1, 1, 0, 0], [1, 0, 1, 0], ["a"] * 4)["a"]
        self.assertEqual((rates["defaults_caught"], rates["good_loans_flagged"]), (0.5, 0.5))

    def test_new_loans_can_be_scored_without_status(self):
        loans = fake_loans()
        X = make_features(loans)
        saved = {"pipeline": build_pipeline(LogisticRegression(), X).fit(X, loans["Status"]),
                 "threshold": 0.5, "default_rate": 0.25, "columns": X.columns.tolist()}
        result = score(loans.drop(columns="Status"), saved)
        self.assertTrue(result["default_probability"].between(0, 1).all())
        with self.assertRaises(ValueError):
            score(loans.drop(columns="Region"), saved)


if __name__ == "__main__":
    unittest.main()
