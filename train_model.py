"""Telecom Customer Churn Prediction - model training and evaluation.

Expected input: IBM Telco Customer Churn CSV with a `Churn` target column.
Run: python train_model.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv

This script performs preprocessing, EDA, stratified splitting, 5-fold
RandomizedSearchCV for four classifiers, evaluation, SHAP analysis, and saves
the selected model pipeline for the Streamlit app.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
DECISION_THRESHOLD = 0.42

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
EXPECTED_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


def find_dataset(explicit_path: str | None) -> Path:
    """Find the dataset in the current folder or use the supplied path."""
    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    candidates = [
        Path("WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        Path("Telco-Customer-Churn.csv"),
        Path("telco_customer_churn.csv"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find the Telco churn CSV. Put it beside this script or run "
        "with --data path/to/your_dataset.csv."
    )


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    required = set(EXPECTED_FEATURES + ["Churn"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "The uploaded CSV does not contain the expected IBM Telco columns. "
            f"Missing: {missing}"
        )

    # customerID is an identifier, not a useful predictor.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # The standard dataset contains 11 whitespace-only TotalCharges values.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Remove exact duplicate rows, if any, before splitting.
    duplicates = int(df.duplicated().sum())
    if duplicates:
        warnings.warn(f"Removing {duplicates} exact duplicate rows.")
        df = df.drop_duplicates().copy()

    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        bad_values = df.loc[y.isna(), "Churn"].dropna().unique().tolist()
        raise ValueError(f"Unexpected values in Churn column: {bad_values}")

    X = df.drop(columns=["Churn"])
    # Keep only the report's stated 19 predictors and their original names.
    X = X[EXPECTED_FEATURES].copy()
    return X, y.astype(int)


def create_eda_plots(X: pd.DataFrame, y: pd.Series, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme()

    # Target class distribution.
    plt.figure(figsize=(6, 4))
    counts = y.map({0: "No Churn", 1: "Churn"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Customer status")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(output_dir / "churn_distribution.png", dpi=160)
    plt.close()

    # Churn rate by contract.
    contract_plot = X[["Contract"]].copy()
    contract_plot["Churn"] = y.values
    rates = contract_plot.groupby("Contract", observed=False)["Churn"].mean().sort_values(ascending=False) * 100
    plt.figure(figsize=(7, 4))
    sns.barplot(x=rates.index, y=rates.values)
    plt.title("Churn Rate by Contract Type")
    plt.xlabel("Contract")
    plt.ylabel("Churn rate (%)")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(output_dir / "churn_by_contract.png", dpi=160)
    plt.close()

    # Tenure against churn.
    tenure_plot = X[["tenure"]].copy()
    tenure_plot["Churn"] = y.map({0: "No", 1: "Yes"}).values
    plt.figure(figsize=(7, 4))
    sns.histplot(data=tenure_plot, x="tenure", hue="Churn", bins=24, stat="count", common_norm=False)
    plt.title("Customer Tenure Distribution by Churn")
    plt.xlabel("Tenure (months)")
    plt.tight_layout()
    plt.savefig(output_dir / "tenure_by_churn.png", dpi=160)
    plt.close()


def make_preprocessor() -> ColumnTransformer:
    categorical_columns = [c for c in EXPECTED_FEATURES if c not in NUMERIC_COLUMNS]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_columns),
        ],
        remainder="drop",
    )


def build_model_searches(preprocessor: ColumnTransformer) -> dict:
    """Set up the four report classifiers and compact search spaces."""
    return {
        "Logistic Regression": (
            ImbPipeline([
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "Decision Tree": (
            ImbPipeline([
                ("prep", preprocessor),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]),
            {
                "clf__max_depth": [3, 5, 7, 10],
                "clf__min_samples_leaf": [10, 20, 40],
            },
        ),
        "Random Forest": (
            ImbPipeline([
                ("prep", preprocessor),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
            {
                "clf__n_estimators": [100, 300],
                "clf__max_depth": [6, 8, 12],
                "clf__min_samples_leaf": [2, 5],
            },
        ),
        "XGBoost": (
            ImbPipeline([
                ("prep", preprocessor),
                ("clf", XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=2.77,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                )),
            ]),
            {
                "clf__n_estimators": [150, 200, 300],
                "clf__max_depth": [3, 4, 6],
                "clf__learning_rate": [0.03, 0.05, 0.1],
            },
        ),
    }


def get_positive_class_shap_values(explainer, transformed_data):
    """Normalise SHAP output shape across supported SHAP versions/models."""
    explanation = explainer(transformed_data)
    values = explanation.values if hasattr(explanation, "values") else explanation
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def create_shap_plot(best_pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, output_dir: Path) -> None:
    """Create a global SHAP summary plot for the selected model."""
    prep = best_pipeline.named_steps["prep"]
    model = best_pipeline.named_steps["clf"]
    feature_names = prep.get_feature_names_out()

    X_background = prep.transform(X_train.iloc[: min(150, len(X_train))])
    X_sample = prep.transform(X_test.iloc[: min(300, len(X_test))])

    try:
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = get_positive_class_shap_values(explainer, X_sample)
        elif hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, X_background)
            shap_values = get_positive_class_shap_values(explainer, X_sample)
        else:
            print("SHAP summary skipped: selected estimator is not supported by this explainer.")
            return

        # Convert sparse matrices for plotting; this sample is deliberately capped.
        sample_dense = X_sample.toarray() if hasattr(X_sample, "toarray") else np.asarray(X_sample)
        plt.figure()
        shap.summary_plot(
            shap_values,
            sample_dense,
            feature_names=feature_names,
            show=False,
            max_display=15,
        )
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary.png", dpi=160, bbox_inches="tight")
        plt.close()
    except Exception as exc:  # Keep training outputs even if SHAP version differs.
        warnings.warn(f"SHAP plot could not be generated: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a telecom customer churn prediction model.")
    parser.add_argument("--data", help="Path to the IBM Telco Customer Churn CSV file.")
    parser.add_argument("--n-iter", type=int, default=5, help="RandomizedSearchCV iterations per model (default: 5).")
    args = parser.parse_args()

    csv_path = find_dataset(args.data)
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    print(f"Loading dataset: {csv_path}")
    X, y = load_and_clean_data(csv_path)
    print(f"Rows: {len(X):,} | Features: {X.shape[1]} | Churn rate: {y.mean():.2%}")
    create_eda_plots(X, y, output_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"Training rows: {len(X_train):,} | Test rows: {len(X_test):,}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    searches = build_model_searches(make_preprocessor())
    fitted_models = {}
    cv_rows = []

    for model_name, (pipeline, param_distributions) in searches.items():
        print(f"\nTraining and tuning: {model_name}")
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=max(1, args.n_iter),
            scoring="roc_auc",
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=1,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        fitted_models[model_name] = search.best_estimator_
        cv_rows.append({
            "Model": model_name,
            "CV ROC-AUC": search.best_score_,
            "Best Parameters": json.dumps(search.best_params_, default=str),
        })
        print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")

    cv_table = pd.DataFrame(cv_rows).sort_values("CV ROC-AUC", ascending=False)
    cv_table.to_csv(output_dir / "cross_validation_results.csv", index=False)

    # Select the model with the best mean 5-fold ROC-AUC.
    best_name = str(cv_table.iloc[0]["Model"])
    best_pipeline = fitted_models[best_name]
    print(f"\nSelected model by 5-fold CV ROC-AUC: {best_name}")

    # Evaluate all four fitted models once on the untouched test set.
    metric_rows = []
    probability_store = {}
    for model_name, model in fitted_models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
        probability_store[model_name] = probabilities
        metric_rows.append({
            "Model": model_name,
            "Threshold": DECISION_THRESHOLD,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-Score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        })
        print(f"\n--- {model_name} | threshold={DECISION_THRESHOLD:.2f} ---")
        print(classification_report(y_test, predictions, target_names=["No Churn", "Churn"], zero_division=0))

    metrics = pd.DataFrame(metric_rows).sort_values("ROC-AUC", ascending=False)
    metrics.to_csv(output_dir / "test_metrics.csv", index=False)
    print("\nTest-set comparison:")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Confusion matrix for selected model.
    best_probabilities = probability_store[best_name]
    best_predictions = (best_probabilities >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, best_predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "best_model_confusion_matrix.png", dpi=160)
    plt.close()

    # ROC curves for all models.
    plt.figure(figsize=(7, 5))
    for model_name, probabilities in probability_store.items():
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc_value = roc_auc_score(y_test, probabilities)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc_value:.3f})")
    plt.plot([0, 1], [0, 1], "--", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_comparison.png", dpi=160)
    plt.close()

    create_shap_plot(best_pipeline, X_train, X_test, output_dir)

    # Store the entire fitted preprocessing + model pipeline for the web app.
    bundle = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "threshold": DECISION_THRESHOLD,
        "feature_columns": EXPECTED_FEATURES,
    }
    joblib.dump(bundle, "best_churn_pipeline.joblib")
    with open("model_metadata.json", "w", encoding="utf-8") as file:
        json.dump({
            "model_name": best_name,
            "decision_threshold": DECISION_THRESHOLD,
            "cv_results": cv_rows,
            "test_metrics": metric_rows,
        }, file, indent=2)

    print("\nTraining complete.")
    print("Saved: best_churn_pipeline.joblib")
    print("Saved: model_metadata.json")
    print(f"Charts and CSV results are in: {output_dir.resolve()}")
    print("Start the web app with: streamlit run app.py")


if __name__ == "__main__":
    main()
