# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to leave (churn), so a retention team can act early.

## Dataset
Telco Customer Churn (Kaggle): 7,043 customers, 20 features. Churn rate: 26.5%.
11 missing values in `TotalCharges` were imputed with the median.

## Approach
1. Data cleaning (missing values, target encoding)
2. Exploratory data analysis
3. Feature engineering (tenure groups, average monthly spend, charge ratio)
4. Model comparison with 5-fold cross-validation: Logistic Regression, Random Forest, Gradient Boosting
5. Evaluation on a held-out test set (20%)
6. Customer risk scoring (Low / Medium / High)

## Model Comparison (5-fold CV, ROC-AUC)
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.8457 |
| Random Forest | 0.8452 |
| Gradient Boosting | 0.8455 |

## Final Results (Logistic Regression, test set)
- Test ROC-AUC: **0.8418**
- Churn recall: **0.79**
- Churn precision: **0.50**
- Churn F1-score: **0.61**
- Accuracy: 0.73

Class weights were balanced to handle the class imbalance, which favours recall so that most churners are caught.

## Output Plots
![EDA](churn_outputs/01_eda.png)
![Evaluation](churn_outputs/02_evaluation.png)
![Feature Importance](churn_outputs/03_feature_importance.png)

## Key Drivers of Churn
(Top features from the feature importance plot: add here)

## How to Run
```
pip install pandas numpy scikit-learn matplotlib
python churn_prediction.py WA_Fn-UseC_-Telco-Customer-Churn.csv
```
Dataset: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Tech Stack
Python, pandas, NumPy, scikit-learn, Matplotlib
