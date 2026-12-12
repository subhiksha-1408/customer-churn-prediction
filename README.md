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
The plot shows the features with the largest influence on the Logistic Regression model (absolute coefficient size).

- **Tenure** is the strongest driver. Newer customers are far more likely to churn than long-term ones.
- **Contract type** is the next big factor. Month-to-month customers are at higher risk, while two-year contract customers are much more loyal.
- **Fiber optic internet** customers show higher churn than other internet types.
- **Average monthly spend** and **tenure groups** (engineered features) also appear in the top drivers, which shows that the feature engineering added useful signal.

**Business insight:** The retention team should focus on new, month-to-month customers, for example by offering discounts to move them to longer contracts, and should look into service quality for fiber optic users.

*Note: the plot shows the size of each feature's effect, not its direction. The direction of the effect (e.g. higher churn for month-to-month contracts) is based on the exploratory analysis in `01_eda.png`.*

## How to Run
```
pip install pandas numpy scikit-learn matplotlib
python churn_prediction.py WA_Fn-UseC_-Telco-Customer-Churn.csv
```
Dataset: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Tech Stack
Python, pandas, NumPy, scikit-learn, Matplotlib
