import argparse
import json
import os
from typing import Dict, Any, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:
    from xgboost import XGBClassifier, XGBRegressor  # type: ignore

    HAS_XGB = True
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = XGBRegressor = None  # type: ignore
    HAS_XGB = False

# -----------------------
# Utility functions
# -----------------------
def detect_task_type(y: pd.Series) -> str:
    """Infer if this is a classification or regression task.

    - Treat string / object targets as classification
    - Treat low-cardinality integer targets (e.g., grades 0-10) as classification
    """

    if y.dtype == "object" or y.dtype.name == "category":
        return "classification"

    unique_vals = np.unique(y.dropna())
    if len(unique_vals) <= 20:
        return "classification"
    return "regression"

def load_and_merge(school_path: str, teacher_path: str, student_path: str, id_cols: List[str]) -> pd.DataFrame:
    """Optional helper if you ever have separate school/teacher/student files.

    For your current project you will normally just use --data with a single CSV.
    """

    school_df = pd.read_csv(school_path)
    teacher_df = pd.read_csv(teacher_path)
    student_df = pd.read_csv(student_path)

    df = (
        student_df.merge(teacher_df, on="teacher_id", how="left")
        .merge(school_df, on="school_id", how="left")
    )
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor: ColumnTransformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def build_models(task_type: str, random_state: int, use_xgb: bool) -> Dict[str, Any]:
    models: Dict[str, Any] = {}

    if task_type == "classification":
        # Linear classifier
        models["LogisticRegression"] = LogisticRegression(max_iter=1000, n_jobs=-1)

        # Tree-based models
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )
        models["DecisionTree"] = DecisionTreeClassifier(random_state=random_state)

        # Margin-based model
        models["SVM"] = SVC(kernel="rbf", probability=True, random_state=random_state)

        # Gradient-boosted trees
        if use_xgb and HAS_XGB:
            models["XGBoost"] = XGBClassifier(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=random_state,
            )
    else:
        # Linear models
        models["LinearRegression"] = LinearRegression()
        models["LassoRegression"] = Lasso(alpha=0.01, max_iter=10000)

        # Tree-based models
        models["RandomForest"] = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )
        models["DecisionTree"] = DecisionTreeRegressor(random_state=random_state)

        # Margin-based model
        models["SVM"] = SVR(kernel="rbf")

        # Gradient-boosted trees
        if use_xgb and HAS_XGB:
            models["XGBoost"] = XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                tree_method="hist",
                random_state=random_state,
            )

    return models


def extract_feature_importances(
    best_pipeline: Pipeline,
    preprocessor: ColumnTransformer,
    output_dir: str,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    """Return and persist top-k feature importances if available.

    Works best with tree-based models (RandomForest / XGBoost).
    """

    final_model = best_pipeline.named_steps["model"]
    if not hasattr(final_model, "feature_importances_"):
        return []

    # original feature names
    num_features = preprocessor.transformers_[0][2]
    cat_features = preprocessor.transformers_[1][2]
    ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_expanded = ohe.get_feature_names_out(cat_features)
    all_features = np.concatenate([num_features, cat_expanded])

    importances = getattr(final_model, "feature_importances_")
    fi_df = pd.DataFrame({"feature": all_features, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False)

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "feature_importances.csv")
    fi_df.to_csv(csv_path, index=False)

    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x="importance", y="feature", data=fi_df.head(top_k))
    plt.title("Top Feature Importances")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_importance.png"))
    plt.close()

    return fi_df.head(top_k).to_dict(orient="records")

# -----------------------
# Main Training Function
# -----------------------
def main(args: argparse.Namespace) -> None:
    if args.data:
        df = pd.read_csv(args.data)
    else:
        if not (args.school and args.teacher and args.student):
            raise ValueError("Either --data or all of --school/--teacher/--student must be provided")
        df = load_and_merge(args.school, args.teacher, args.student, args.id_cols)

    print("Data loaded, shape:", df.shape)

    # Ensure target exists and drop rows with missing target
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in data columns: {list(df.columns)}")

    before_rows = df.shape[0]
    df = df.dropna(subset=[args.target])
    after_rows = df.shape[0]
    if after_rows < before_rows:
        print(f"Dropped {before_rows - after_rows} rows with missing target '{args.target}'.")

    drop_cols = [c for c in args.id_cols if c in df.columns]
    X = df.drop(columns=[args.target] + drop_cols)
    y = df[args.target]

    # Determine task type (classification vs regression)
    if args.task_type == "auto":
        task_type = detect_task_type(y)
    else:
        task_type = args.task_type
    print("Detected task type:", task_type)

    stratify_arg = None
    if task_type == "classification":
        class_counts = y.value_counts()
        if class_counts.min() >= 2:
            stratify_arg = y
        else:
            print(
                "Warning: some classes have fewer than 2 samples; "
                "proceeding without stratified split."
            )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify_arg,
    )

    preprocessor = build_preprocessor(X)

    # Only enable XGBoost when allowed and compatible with label type
    use_xgb = not args.no_xgb and HAS_XGB
    if task_type == "classification" and not np.issubdtype(y.dtype, np.number):
        # XGBoost in this setup expects numeric class labels; skip for string grades
        use_xgb = False

    models = build_models(task_type, args.random_state, use_xgb=use_xgb)

    os.makedirs(args.output_dir, exist_ok=True)

    results: List[Dict[str, Any]] = []
    best_score = -np.inf
    best_model: Pipeline | None = None
    best_name: str | None = None
    metric_name = "accuracy" if task_type == "classification" else "r2"

    for name, model in models.items():
        print(f"\nTraining model: {name}")
        clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

        scoring = "accuracy" if task_type == "classification" else "r2"
        cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring=scoring, n_jobs=-1)
        print(f"CV {scoring} mean={cv_scores.mean():.4f} std={cv_scores.std():.4f}")

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        model_result: Dict[str, Any] = {"model": name, "cv_mean": float(cv_scores.mean()), "cv_std": float(cv_scores.std())}

        if task_type == "classification":
            score = accuracy_score(y_test, y_pred)
            model_result["test_accuracy"] = float(score)
            model_result["classification_report"] = classification_report(y_test, y_pred, output_dict=True)
            model_result["confusion_matrix"] = confusion_matrix(y_test, y_pred).tolist()
            print(f"{name} Test Accuracy: {score:.4f}")
        else:
            score = r2_score(y_test, y_pred)
            rmse = mean_squared_error(y_test, y_pred, squared=False)
            model_result["test_r2"] = float(score)
            model_result["test_rmse"] = float(rmse)
            print(f"{name} Test R2: {score:.4f}, RMSE: {rmse:.4f}")

        results.append(model_result)

        if score > best_score:
            best_score = score
            best_model = clf
            best_name = name

    if best_model is None or best_name is None:
        raise RuntimeError("No model was successfully trained.")

    # Save best model pipeline for serving
    model_path = os.path.join(args.output_dir, "model.joblib")
    joblib.dump(best_model, model_path)
    print(f"Best model saved: {best_name} -> {model_path}")

    top_features: List[Dict[str, Any]] = []
    try:
        top_features = extract_feature_importances(best_model, preprocessor, args.output_dir)
    except Exception as e:  # pragma: no cover - non-critical
        print("Could not extract feature importances:", e)

    # Save structured report (JSON)
    report: Dict[str, Any] = {
        "task_type": task_type,
        "target": args.target,
        "n_samples": int(df.shape[0]),
        "n_features": int(X.shape[1]),
        "metric": metric_name,
        "models": results,
        "best_model": {
            "name": best_name,
            "test_score": float(best_score),
        },
        "top_features": top_features,
    }

    json_path = os.path.join(args.output_dir, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Human-readable text report
    txt_path = os.path.join(args.output_dir, "report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Task type: {task_type}\n")
        f.write(f"Target: {args.target}\n")
        f.write(f"Samples: {df.shape[0]}, Features: {X.shape[1]}\n\n")

        f.write("Model comparison:\n")
        for r in results:
            if task_type == "classification":
                f.write(
                    f"- {r['model']}: CV acc={r['cv_mean']:.4f}±{r['cv_std']:.4f}, "
                    f"Test acc={r['test_accuracy']:.4f}\n"
                )
            else:
                f.write(
                    f"- {r['model']}: CV R2={r['cv_mean']:.4f}±{r['cv_std']:.4f}, "
                    f"Test R2={r['test_r2']:.4f}, RMSE={r['test_rmse']:.4f}\n"
                )

        f.write(f"\nBest model: {best_name} (test {metric_name}={best_score:.4f})\n\n")

        if top_features:
            f.write("Top factors influencing mathematics performance (model-based):\n")
            for rank, item in enumerate(top_features, start=1):
                f.write(f"{rank:2d}. {item['feature']} (importance={item['importance']:.4f})\n")

    print(f"Detailed reports written to {json_path} and {txt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ML models to predict mathematics performance in Tanzanian secondary schools",
    )
    parser.add_argument("--data", type=str, help="Path to single CSV dataset")
    parser.add_argument("--school", type=str, help="Path to school questionnaire CSV")
    parser.add_argument("--teacher", type=str, help="Path to teacher questionnaire CSV")
    parser.add_argument("--student", type=str, help="Path to student questionnaire CSV")
    parser.add_argument("--target", type=str, required=True, help="Target column (e.g., NFTA.mathematics.grade)")
    parser.add_argument("--id-cols", nargs="+", default=[], help="ID columns to drop (e.g., Respondent ID X.id)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set proportion")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Directory to save model and reports")
    parser.add_argument("--no-xgb", action="store_true", help="Disable XGBoost models")
    parser.add_argument(
        "--task-type",
        type=str,
        choices=["auto", "classification", "regression"],
        default="auto",
        help="Force task type instead of auto-detection (use 'regression' for Multiple/Lasso Regression on numeric grades)",
    )

    cli_args = parser.parse_args()
    main(cli_args)
    
    