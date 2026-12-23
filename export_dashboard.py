"""Prepare the table behind the Power BI report.

Usage: python export_dashboard.py path/to/raw_Loan_Default.csv [output.csv]
Run train_model.py first: it writes test_scores.csv, the scores of the test loans.
"""
import sys

import numpy as np
import pandas as pd

BLANK = "Not recorded"
AGES = ["Under 25", "25-34", "35-44", "45-54", "55-64", "65-74", "Over 74", BLANK]
NAMES = {"Region": "Region", "loan_type": "Loan type", "loan_purpose": "Purpose",
         "age": "Age", "Gender": "Gender", "loan_amount": "Loan amount"}


def band(values, edges, labels):
    """Sort numbers into labelled bands, keeping blanks as their own band."""
    return pd.cut(values, edges, labels=labels, right=False).astype(object).fillna(BLANK)


def build_table(loans, scores):
    out = loans[["ID", "Status", *NAMES]].rename(columns={**NAMES, "ID": "Loan ID", "Status": "Defaulted"})
    out["Region"] = out["Region"].str.capitalize().replace("North-east", "North-East")
    out["Age"] = out["Age"].fillna(BLANK).replace({"<25": "Under 25", ">74": "Over 74"})
    out["Age order"] = out["Age"].map({name: i for i, name in enumerate(AGES)})
    text = ["Region", "Loan type", "Purpose", "Gender"]
    out[text] = out[text].fillna(BLANK)
    out["Income band"] = band(loans["income"].replace(0, np.nan),
                              [0, 3000, 5000, 7000, 10000, np.inf],
                              ["1. Under 3k", "2. 3k to 5k", "3. 5k to 7k", "4. 7k to 10k", "5. 10k and over"])
    out = out.merge(scores.rename(columns={"ID": "Loan ID", "default_probability": "Predicted probability",
                                           "flagged": "Flagged"}), on="Loan ID", how="left")
    out["In test set"] = out["Flagged"].notna().astype(int)
    out["Risk group"] = pd.qcut(out["Predicted probability"], 10, labels=False, duplicates="drop") + 1
    return out.astype({"Flagged": "Int64", "Risk group": "Int64"})


def main(source, target):
    table = build_table(pd.read_csv(source), pd.read_csv("test_scores.csv"))
    table.to_csv(target, index=False)
    print(f"{len(table)} loans, {table['In test set'].sum()} with a test score. Saved to {target}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else "dashboard_data.csv")
