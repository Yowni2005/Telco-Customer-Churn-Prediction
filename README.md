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
src/train_evaluate.py  Task 2 - training, tuning, evaluation, paired bootstrap, plots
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

## Headline results (hold-out test set, n = 1,409, tuned models)
| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| KNN | 0.840 | 0.474 | 0.606 | 0.832 |
| Logistic Regression (selected on CV F1) | 0.794 | 0.513 | 0.623 | 0.847 |
| Random Forest | 0.791 | 0.533 | 0.637 | 0.842 |

Model selection uses 5-fold CV F1 on the training set only (LR 0.637, RF 0.635, KNN 0.616);
test scores are reported, never used to choose. Paired bootstrap shows LR and RF are not
significantly different on test F1 or AUC (`outputs/results/paired_bootstrap.json`).

## Notes on design choices
- `gender` and `SeniorCitizen` are protected attributes: excluded from model inputs, used only in
  the fairness audit (`outputs/results/fairness_audit.json`).
- SMOTENC (not plain SMOTE) is used for KNN so synthetic customers keep valid categories; it runs
  only on training folds inside the pipeline.
- Cached models are reused only when the source code is unchanged.
