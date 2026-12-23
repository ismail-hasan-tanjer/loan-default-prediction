"""Score new loans with the trained model.

Usage: python predict.py loans.csv [scored.csv]

loans.csv needs the same columns as the Kaggle file; Status is not needed.
Run train_model.py first, which writes loan_default_model.joblib.
"""
import sys

import joblib
import pandas as pd

from train_model import make_features, to_probability


def score(loans, saved):
    """Add a default probability and a yes/no flag to each loan."""
    X = make_features(loans)
    missing = [c for c in saved["columns"] if c not in X.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    raw = saved["pipeline"].predict_proba(X[saved["columns"]])[:, 1]
    result = loans.copy()
    result["default_probability"] = to_probability(raw, saved["default_rate"]).round(4)
    result["flagged"] = raw >= saved["threshold"]
    return result


def main(source, target):
    result = score(pd.read_csv(source), joblib.load("loan_default_model.joblib"))
    result.to_csv(target, index=False)
    print(f"{len(result)} loans scored, {result['flagged'].sum()} flagged. Saved to {target}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else "scored.csv")
