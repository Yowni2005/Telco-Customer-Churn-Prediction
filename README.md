# Telco Customer Churn Prediction - CM2604 Machine Learning Coursework

Binary classification of customer churn on the IBM/Kaggle *Telco Customer Churn* dataset
(7,043 customers, 21 attributes) using **K-Nearest Neighbours**, **Logistic Regression**
and **Random Forest** (scikit-learn), compared under two experimental settings:

| Setting | Description |
|---|---|
| A: default | library-default hyperparameters, no class-imbalance handling |
| B: tuned | imbalance handling (SMOTE / class weights) + `GridSearchCV`, 5-fold stratified CV, refit on F1 |

## Structure
```
data/        raw CSV (WA_Fn-UseC_-Telco-Customer-Churn.csv)
src/config.py          paths, seeds, split settings
src/data_prep.py       cleaning, feature engineering, preprocessing pipeline
src/eda.py             Task 1 - exploratory analysis, statistical tests, figures
src/train_evaluate.py  Task 2 - training, tuning, evaluation, plots
src/fairness.py        Task 3 - group fairness audit
run_all.py             reproduces everything
outputs/figures, outputs/results
```

## Run
```bash
pip install -r requirements.txt
python run_all.py          # ~7 min on one CPU core
```
Single model: `cd src && python train_evaluate.py RandomForest`.

## Headline results (hold-out test set, n = 1,409)
| Model (tuned) | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| KNN | 0.799 | 0.475 | 0.596 | 0.828 |
| Logistic Regression | 0.794 | 0.518 | 0.627 | 0.848 |
| Random Forest | 0.794 | 0.529 | 0.635 | 0.843 |
