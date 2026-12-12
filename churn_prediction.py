"""
Customer Churn Prediction - end-to-end project
Usage:
    python churn_prediction.py                      # uses synthetic data
    python churn_prediction.py telco_churn.csv      # uses Kaggle Telco Customer Churn CSV
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)

OUT = "churn_outputs"
os.makedirs(OUT, exist_ok=True)
RANDOM_STATE = 42


# ------------------------------------------------------------------ 1. DATA
def make_synthetic(n=5000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n)
    tech = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    paperless = rng.choice(["Yes", "No"], n, p=[0.6, 0.4])
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    monthly = (20 + 35 * (internet == "DSL") + 60 * (internet == "Fiber optic")
               + rng.normal(0, 5, n)).clip(18, 120)
    total = monthly * tenure + rng.normal(0, 20, n)
    logit = (-1.0
             + 1.4 * (contract == "Month-to-month") - 1.2 * (contract == "Two year")
             + 0.8 * (internet == "Fiber optic")
             + 0.6 * (payment == "Electronic check")
             - 0.7 * (tech == "Yes")
             + 0.3 * (paperless == "Yes") + 0.3 * senior
             - 0.035 * tenure + 0.008 * (monthly - 65))
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(n)],
        "SeniorCitizen": senior, "tenure": tenure, "Contract": contract,
        "InternetService": internet, "PaymentMethod": payment,
        "TechSupport": tech, "PaperlessBilling": paperless,
        "MonthlyCharges": monthly.round(2), "TotalCharges": total.clip(0).round(2),
        "Churn": np.where(churn, "Yes", "No"),
    })


def load_data():
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        print(f"Loading dataset: {sys.argv[1]}")
        df = pd.read_csv(sys.argv[1])
    else:
        print("No CSV given -> using synthetic data")
        df = make_synthetic()
    return df


# ------------------------------------------------------------ 2. CLEANING
def clean(df):
    df = df.copy()
    df.drop(columns=[c for c in ["customerID"] if c in df.columns], inplace=True)
    if "TotalCharges" in df.columns:  # blanks in Telco data
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    return df


# ------------------------------------------------------------------ 3. EDA
def eda(df):
    print("\nShape:", df.shape)
    print("Churn rate: {:.1%}".format(df["Churn"].mean()))
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    df["Churn"].value_counts().plot.bar(ax=axes[0, 0], title="Churn count (0=No, 1=Yes)")
    for ax, col in zip(axes.flat[1:4], ["Contract", "InternetService", "PaymentMethod"]):
        if col in df.columns:
            df.groupby(col)["Churn"].mean().plot.bar(ax=ax, title=f"Churn rate by {col}")
    df.boxplot(column="tenure", by="Churn", ax=axes[1, 1]); axes[1, 1].set_title("Tenure vs Churn")
    df.boxplot(column="MonthlyCharges", by="Churn", ax=axes[1, 2]); axes[1, 2].set_title("Monthly charges vs Churn")
    plt.suptitle("")
    plt.tight_layout(); plt.savefig(f"{OUT}/01_eda.png", dpi=120); plt.close()


# ------------------------------------------------- 4. FEATURE ENGINEERING
def add_features(df):
    df = df.copy()
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72, 1000],
                                labels=["0-1y", "1-2y", "2-4y", "4-6y", "6y+"]).astype(str)
    if "TotalCharges" in df.columns:
        df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, np.nan)
        df["charge_ratio"] = df["MonthlyCharges"] / (df["avg_monthly_spend"] + 1)
    return df


# --------------------------------------------------------------- 5. MODELS
def build_preprocessor(X):
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def main():
    df = clean(load_data())
    eda(df)
    df = add_features(df)

    X, y = df.drop(columns="Churn"), df["Churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    pipes = {n: Pipeline([("prep", build_preprocessor(X)), ("clf", m)]) for n, m in models.items()}

    # cross-validated comparison
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    print("\n5-fold CV ROC-AUC")
    scores = {}
    for name, pipe in pipes.items():
        s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
        scores[name] = s.mean()
        print(f"  {name:22s} {s.mean():.4f} (+/- {s.std():.4f})")

    best_name = max(scores, key=scores.get)
    best = pipes[best_name].fit(X_tr, y_tr)
    print(f"\nBest model: {best_name}")

    # test evaluation
    proba = best.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print("Test ROC-AUC: {:.4f}".format(roc_auc_score(y_te, proba)))
    print(classification_report(y_te, pred, target_names=["Stay", "Churn"]))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=["Stay", "Churn"]).plot(ax=ax[0])
    RocCurveDisplay.from_predictions(y_te, proba, ax=ax[1], name=best_name)
    plt.tight_layout(); plt.savefig(f"{OUT}/02_evaluation.png", dpi=120); plt.close()

    # feature importance
    clf, prep = best.named_steps["clf"], best.named_steps["prep"]
    names = prep.get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    else:
        imp = np.abs(clf.coef_[0])
    top = pd.Series(imp, index=names).sort_values().tail(12)
    top.plot.barh(figsize=(8, 5), title=f"Top drivers of churn ({best_name})")
    plt.tight_layout(); plt.savefig(f"{OUT}/03_feature_importance.png", dpi=120); plt.close()

    # risk scoring for retention team
    out = X_te.copy()
    out["churn_probability"] = proba.round(3)
    out["risk_band"] = pd.cut(proba, [-0.01, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"])
    out.sort_values("churn_probability", ascending=False).to_csv(f"{OUT}/customer_risk_scores.csv", index=False)
    print(f"\nOutputs saved in ./{OUT}/")


if __name__ == "__main__":
    main()
