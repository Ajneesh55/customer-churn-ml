# Customer Churn Prediction

Predicting telecom customer churn with scikit-learn: data cleaning,
preprocessing pipelines, and a comparison of Logistic Regression,
Random Forest and Gradient Boosting.

> Originally built in August 2026 and lost with a laptop before it was
> pushed; recreated in December 2026.

## Dataset

IBM Telco Customer Churn — 7,043 customers, 21 features
(demographics, services, contract, charges), 26.5% churn rate.
Source: https://github.com/IBM/telco-customer-churn-on-icp4d

## Approach

- `TotalCharges` coerced to numeric (blank strings for new customers)
- Stratified 80/20 train/test split
- `ColumnTransformer` pipeline: median imputation + scaling for numeric
  features, most-frequent imputation + one-hot encoding for categoricals
- Three classifiers compared on accuracy and ROC-AUC

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.806 | 0.842 |
| Random Forest | 0.779 | 0.817 |
| **Gradient Boosting** | **0.806** | **0.843** |

Best model (Gradient Boosting): churn precision 0.67, recall 0.52.
Full metrics in `results/metrics.txt`; top churn drivers in
`results/feature_importance.png` (contract type, tenure and monthly
charges dominate, which matches the known behaviour of this dataset).

## Run it

```bash
pip install -r requirements.txt
python src/train.py
```

## Author

Ajneesh Chandyok — Master's student, Applied Computer Science
(ML & Big Data), University of Parthenope, Naples.
