# Churn Prediction Report

## Problem
Predict which Telco customers will churn, so business can give retention offer before they leave.

## Data
Telco Customer Churn, 7043 rows, 21 columns. Churn rate 26.5% Yes.
Train 80% (5634), Test 20% (1409) held out until final step.
11 missing TotalCharges = new customers with tenure 0.

## Method
5 new features: tenure_group, spend_per_month, count_services, is_month_to_month, charge_diff.
ColumnTransformer + Pipeline, 5-fold CV, RandomizedSearchCV scoring ROC-AUC.
XGBoost with scale_pos_weight for imbalance. Threshold chosen for 75% recall.

## Results
Test ROC-AUC and F1 from ML task4 notebook (fill your numbers here).
Top features: Month-to-month contract, tenure, MonthlyCharges, Fiber optic, TechSupport.

## Limitations
Old snapshot data, no competitor price, no customer feedback.

## Recommendations
Target month-to-month + low tenure + high charges customers with discount / 1-year contract offer.
PR: Final churn model ready for review.