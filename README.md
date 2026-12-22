# Loan Default Prediction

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

This writes `metrics.json` and `loan_default_model.joblib`.

## Files

| File | Contents |
|---|---|
| `train_model.py` | Preprocessing, leakage checks, model comparison and evaluation |
| `Loan_Default_Model.ipynb` | Walkthrough of the leakage and the results |
| `metrics.json` | Scores from the latest run |
| `1. ETL.ipynb` | Earlier Pandas, SQL and PySpark ETL practice; its model section is superseded |
| `Loan Data Analysis (1).pbix` | Power BI dashboard |
| `Capstone_Project_1_ Loan Analysis & Prediction (1).docx` | Project report |

## Dashboard

The dashboard uses the 98,187 loans left after rows with blanks were dropped, so it shows non-default loans only. Rebuilding it on the full dataset is a next step.

![Power BI Dashboard](https://github.com/ismail-hasan-tanjer/loan-default-prediction/blob/main/Capstone_Project_Loan_Default%20project_page-0001%20(2).jpg)

## Limitations and next steps

- All loans are from 2019, so performance on other years is unknown.
- At the chosen threshold, more than half of the flagged loans would not default. The threshold should be set from the real cost of each kind of error.
- Hyperparameters are close to the library defaults; tuning is the next step.
- Real-time scoring with Kafka and a Databricks pipeline are planned, not implemented.
