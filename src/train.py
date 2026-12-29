"""Customer churn prediction: compare Logistic Regression, Random Forest
and Gradient Boosting on the IBM Telco Customer Churn dataset.

Usage: python src/train.py
Outputs metrics to results/metrics.txt and a feature-importance chart
to results/feature_importance.png.
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "telco_churn.csv"
RESULTS = ROOT / "results"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    # TotalCharges has blank strings for brand-new customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def main() -> None:
    df = load_data()
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Rows: {len(df)}  Churn rate: {y.mean():.1%}")
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    lines = [f"Dataset: IBM Telco Customer Churn ({len(df)} rows, churn {y.mean():.1%})", ""]
    best_name, best_auc, best_pipe = None, 0.0, None
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        acc, auc = accuracy_score(y_test, pred), roc_auc_score(y_test, proba)
        print(f"{name:22s} accuracy={acc:.3f}  ROC-AUC={auc:.3f}")
        lines.append(f"{name}: accuracy={acc:.3f}  ROC-AUC={auc:.3f}")
        if auc > best_auc:
            best_name, best_auc, best_pipe = name, auc, pipe

    pred = best_pipe.predict(X_test)
    lines += [
        "",
        f"Best model: {best_name} (ROC-AUC {best_auc:.3f})",
        "",
        "Classification report (best model):",
        classification_report(y_test, pred, target_names=["Stayed", "Churned"]),
        "Confusion matrix [[TN, FP], [FN, TP]]:",
        str(confusion_matrix(y_test, pred)),
    ]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.txt").write_text("\n".join(lines))
    print("\n".join(lines[-8:]))

    # Feature importance from the best tree model (or logistic coefficients).
    prep = best_pipe.named_steps["prep"]
    feature_names = prep.get_feature_names_out()
    model = best_pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importance = pd.Series(model.feature_importances_, index=feature_names)
    else:
        importance = pd.Series(abs(model.coef_[0]), index=feature_names)
    top = importance.sort_values(ascending=False).head(12)[::-1]
    plt.figure(figsize=(8, 5))
    top.plot(kind="barh")
    plt.title(f"Top churn drivers ({best_name})")
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_importance.png", dpi=150)
    print(f"\nSaved {RESULTS / 'metrics.txt'} and feature_importance.png")


if __name__ == "__main__":
    main()
