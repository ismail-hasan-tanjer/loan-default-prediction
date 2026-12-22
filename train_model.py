"""Train and evaluate loan default models without target leakage.

Usage: python train_model.py path/to/raw_Loan_Default.csv

Use the raw dataset (148,670 rows, with missing values). Do not use a copy that
went through dropna(): that removes every defaulted loan.
"""
import json
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
TARGET = "Status"  # 1 = default, 0 = non-default

# Copies of the target, or vectors built from it, in the old exported CSV.
TARGET_COPIES = ["loan_status", "loan_status_index", "features"]
# Pricing fields: blank for defaulted loans, so they give the answer away.
PRICING = ["rate_of_interest", "Interest_rate_spread", "Upfront_charges"]
# dtir1 is blank for all 15,096 defaults whose LTV is blank, so filling it in marks them.
# co-applicant_credit_type is EXP for nearly every credit_type=EQUI loan (99.99% default).
PROXIES = ["dtir1", "co-applicant_credit_type"]
# Identifiers, and personal attributes that should not drive a credit decision.
NOT_FEATURES = ["ID", "year", "Gender", "age"]


def find_suspicious_columns(X, y, min_rows=300, max_rate=0.95):
    """Find columns where a blank or one repeated value almost always means default."""
    found = {}
    for col in X.columns:
        missing = X[col].isna()
        if missing.sum() >= min_rows and y[missing].mean() >= max_rate:
            found[col] = f"blank -> {y[missing].mean():.1%} default"
        else:
            stats = y.groupby(X[col]).agg(["size", "mean"])
            bad = stats[(stats["size"] >= min_rows) & (stats["mean"] >= max_rate)]
            if len(bad):
                found[col] = f"{bad.index[0]} -> {bad['mean'].iloc[0]:.1%} default"
    return found


def build_pipeline(model, X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def best_f1_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def thresholds_by_cost(y_true, scores, ratios=(1, 2, 3, 5)):
    """Cheapest threshold when a missed default costs `ratio` times a false alarm."""
    candidates = np.linspace(0.02, 0.98, 97)
    missed = np.array([((scores < t) & (y_true == 1)).sum() for t in candidates])
    alarms = np.array([((scores >= t) & (y_true == 0)).sum() for t in candidates])
    rows = []
    for ratio in ratios:
        threshold = float(candidates[np.argmin(ratio * missed + alarms)])
        flagged = scores >= threshold
        rows.append({
            "cost_ratio": ratio, "threshold": round(threshold, 2),
            "flagged": float(flagged.mean()),
            "recall": recall_score(y_true, flagged),
            "precision": precision_score(y_true, flagged, zero_division=0),
        })
    return rows


def feature_importance(pipeline, X, y, rows=10_000):
    """Drop in PR-AUC when one column is shuffled, measured on a sample of the test set."""
    sample = X.sample(min(rows, len(X)), random_state=SEED)
    result = permutation_importance(pipeline, sample, y.loc[sample.index], n_repeats=5,
                                    scoring="average_precision", random_state=SEED)
    order = np.argsort(result.importances_mean)[::-1]
    return {X.columns[i]: float(result.importances_mean[i]) for i in order}


def save_chart(y_true, scores, test, importance, path="results.png"):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    precision, recall, _ = precision_recall_curve(y_true, scores)
    left.plot(recall, precision, color="#1d4ed8", label=f"Gradient Boosting (PR-AUC {test['pr_auc']:.3f})")
    left.axhline(y_true.mean(), color="#64748b", linestyle="--", label=f"Random guess ({y_true.mean():.3f})")
    left.scatter(test["recall"], test["precision"], color="#c2410c", zorder=3, label="Chosen threshold")
    left.set(xlabel="Recall (defaults caught)", ylabel="Precision", ylim=(0, 1.02),
             title="Precision and recall on the test set")
    left.legend(frameon=False)

    top = list(importance.items())[:10][::-1]
    right.barh([name for name, _ in top], [value for _, value in top], color="#1d4ed8")
    right.set(xlabel="Drop in PR-AUC when the column is shuffled", title="Most important features")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(path):
    df = pd.read_csv(path).drop_duplicates()
    y = df[TARGET].astype(int)
    if y.nunique() < 2:
        sys.exit(f"Only one class in {path} ({y.value_counts().to_dict()}). "
                 "Use the raw dataset, not the copy that went through dropna().")

    X = df.drop(columns=[TARGET, *TARGET_COPIES, *PRICING, *PROXIES, *NOT_FEATURES], errors="ignore")
    # Income 0 is a placeholder (99.4% of those loans default), so treat it as missing.
    X["income"] = X["income"].replace(0, np.nan)
    text = X.select_dtypes(exclude=np.number).columns
    X = X.astype({c: object for c in text})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Checked on the training split only, so the test split stays unseen.
    suspicious = find_suspicious_columns(X_train, y_train)
    for col, why in suspicious.items():
        print(f"Dropping {col}: {why}")
    X_train = X_train.drop(columns=list(suspicious))
    X_test = X_test.drop(columns=list(suspicious))

    models = {
        "Baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    cv_scores, oof = {}, {}
    for name, model in models.items():
        oof[name] = cross_val_predict(
            build_pipeline(model, X_train), X_train, y_train, cv=cv,
            method="predict_proba")[:, 1]
        cv_scores[name] = {
            "roc_auc": roc_auc_score(y_train, oof[name]),
            "pr_auc": average_precision_score(y_train, oof[name]),
        }
        print(f"{name:20s} CV ROC-AUC={cv_scores[name]['roc_auc']:.3f} "
              f"PR-AUC={cv_scores[name]['pr_auc']:.3f}")

    # Model and threshold come from cross-validation; the test set is used once.
    best = max(cv_scores, key=lambda n: cv_scores[n]["pr_auc"])
    threshold = best_f1_threshold(y_train, oof[best])
    final = build_pipeline(models[best], X_train).fit(X_train, y_train)
    scores = final.predict_proba(X_test)[:, 1]
    pred = (scores >= threshold).astype(int)

    test = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    importance = feature_importance(final, X_test, y_test)
    save_chart(y_test, scores, test, importance)
    report = {
        "rows": len(df), "default_rate": float(y.mean()), "best_model": best,
        "threshold": threshold, "features": X_train.columns.tolist(),
        "dropped_as_suspicious": suspicious, "cross_validation": cv_scores, "test": test,
        "thresholds_by_cost": thresholds_by_cost(y_train, oof[best]),
        "feature_importance": importance,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    joblib.dump({"pipeline": final, "threshold": threshold}, "loan_default_model.joblib")
    print(f"\nBest model: {best}")
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
