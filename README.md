# Loan Default Prediction

[![tests](https://github.com/ismail-hasan-tanjer/loan-default-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/ismail-hasan-tanjer/loan-default-prediction/actions/workflows/tests.yml)

Predicting which loans will default, using 148,670 loan records (24.6% defaults). The project covers data cleaning, finding and removing target leakage, comparing models, and a Power BI dashboard.

## Results

Scores on a held-out test set (20% of the data, 29,734 loans), used once after the model and threshold were chosen by cross-validation:

| Metric | Gradient Boosting | Baseline |
|---|---|---|
| ROC-AUC | **0.729** | 0.500 |
| PR-AUC | **0.542** | 0.246 |
| Recall (defaults caught) | 60.3% | 0% |
| Precision | 42.2% | – |
| F1 | 0.497 | – |
| Accuracy | 69.9% | 75.4% |

The baseline predicts "no default" for every loan. Its accuracy is higher, yet it catches no defaults, which is why accuracy is not the main metric here.

3-fold cross-validation on the training data:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.675 | 0.448 |
| Random Forest | 0.716 | 0.512 |
| **Gradient Boosting** | **0.723** | **0.527** |

Tuning did not help: four other learning rate and tree size settings scored within 0.001 of the default PR-AUC.

![Precision-recall curve on the test set, and the ten most important features](images/results.png)

Income and loan amount matter most. `Credit_Score` adds almost nothing, and its correlation with default is 0.004, which is hard to believe for real loans.

## Choosing a threshold

The right threshold depends on what each mistake costs. This table shows the cheapest threshold when a missed default costs 1 to 5 times as much as a false alarm, using cross-validated scores on the training data:

| A missed default costs | Threshold | Loans flagged | Defaults caught | Precision |
|---|---|---|---|---|
| the same | 0.74 | 7% | 21% | 71% |
| 2x | 0.61 | 18% | 39% | 54% |
| 3x | 0.50 | 35% | 60% | 42% |
| 5x | 0.39 | 58% | 79% | 33% |

The results above use the threshold with the best F1, which is close to the 3x case.

## Can the scores be read as probabilities?

Not directly. Training gives defaults extra weight, which pushes raw scores far above real default rates. `train_model.py` corrects for this. After the correction, the riskiest tenth of test loans has a predicted default rate of 63% and an actual one of 67%; the safest tenth has 8.6% and 8.2%. The Brier score (lower is better) falls from 0.202 to 0.155, against 0.186 for always predicting the average rate.

## Does it treat groups equally?

No. `Gender` and `age` are not used by the model, yet good loans are not flagged equally often in every group:

| Age | Good loans wrongly flagged | Actual default rate |
|---|---|---|
| 25-34 | 23.4% | 22.4% |
| 45-54 | 25.7% | 23.8% |
| 65-74 | 33.1% | 26.8% |
| over 74 | 38.0% | 30.5% |

By gender it ranges from 18.6% for joint applications to 25.7% for men, 28.4% for women and 37.6% where gender was not given. Leaving a column out does not make a model fair, because other columns carry part of the same information. This would need work before any real use. All groups are in `metrics.json`.

## Target leakage in this dataset

An earlier version of this project reported an accuracy of 1.00. That result was wrong, for two reasons:

1. The encoded target was included in the features.
2. `dropna()` removed every defaulted loan, because `Interest_rate_spread` is blank for all of them.

Several other columns also give the answer away:

| Column | Signal | Default rate |
|---|---|---|
| `Interest_rate_spread` | blank | 100% |
| `rate_of_interest` | blank | 100% |
| `property_value`, `LTV` | blank | 99.99% |
| `credit_type` | `EQUI` | 99.99% |
| `income` | 0 | 99.4% |
| `Upfront_charges` | blank | 92.0% |

These columns are dropped, except `income`, where 0 is treated as missing. `dtir1` and `co-applicant_credit_type` are dropped too, because they repeat the same signals. With all columns included, a model reaches a ROC-AUC of 1.000, which only shows the leakage.

`Gender` and `age` are left out because they should not drive a credit decision.

## Run it

1. Download `Loan_Default.csv` from [Kaggle](https://www.kaggle.com/datasets/yasserh/loan-default-dataset).
2. Install the libraries and train:

```sh
pip install -r requirements.txt
python train_model.py path/to/Loan_Default.csv
```

This writes `metrics.json`, `images/results.png`, `test_scores.csv` and `loan_default_model.joblib`. It takes about three minutes on a laptop.

3. Score new loans, or run the tests:

```sh
python predict.py new_loans.csv scored.csv
python -m unittest
```

## Files

| File | Contents |
|---|---|
| `train_model.py` | Preprocessing, leakage checks, model comparison and evaluation |
| `predict.py` | Adds a default probability and a flag to new loans |
| `export_dashboard.py` | Prepares the data behind the dashboard |
| `test_project.py` | Unit tests, run on every push |
| `notebooks/loan_default_model.ipynb` | Walkthrough of the leakage and the results |
| `metrics.json`, `images/results.png` | Scores and chart from the latest run |
| `notebooks/etl_practice.ipynb` | Earlier Pandas, SQL and PySpark ETL practice; its model section is superseded |
| `reports/Loan Default Report.pbix` | Power BI report on all loans |
| `reports/First Loan Report.pbix` | First dashboard, non-default loans only |
| `reports/project_report.docx` | Project report |
| `images/` | Charts and dashboard pictures |

## Dashboard

`reports/Loan Default Report.pbix` covers all 148,670 loans, including the defaults that the first dashboard left out.

![Portfolio page: default rate by income, age, region, loan type and purpose](images/dashboard_portfolio.jpg)

![Model check page: predicted and actual default rates, and good loans wrongly flagged by age and gender](images/dashboard_model.jpg)

To refresh it, run `python export_dashboard.py path/to/Loan_Default.csv` and set the `DataFile` parameter in Power BI to the full path of `dashboard_data.csv`.

The first dashboard, `reports/First Loan Report.pbix`, used the 98,187 loans left after rows with blanks were dropped, so it shows non-default loans only.

## Limitations and next steps

- All loans are from 2019, so performance on other years is unknown.
- At the chosen threshold, more than half of the flagged loans would not default. The table above shows the trade-off; the real costs would have to come from the lender.
- All 993 loans with `Credit_Worthiness` l2, negative amortization and a 300-month term defaulted. That looks like an artifact of how the data was made, and it accounts for much of the near-perfect precision at the left of the curve. Without them, the test PR-AUC is 0.515 instead of 0.542.
- Real-time scoring with Kafka and a Databricks pipeline are planned, not implemented.

## License

The code is under the [MIT License](LICENSE). The Kaggle data, and the reports made from it, keep the terms of the dataset.
