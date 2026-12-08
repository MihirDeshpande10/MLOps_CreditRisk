
from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
import mlflow
import mlflow.xgboost

from scipy.stats import chi2_contingency, f_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from mlflow.models import infer_signature

warnings.filterwarnings("ignore")

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "merged.csv"
REPORT_DIR = ROOT / "reports"
MLFLOW_DB = ROOT / "mlflow.db"

TARGET = "Approved_Flag"
ID_COL = "PROSPECTID"
RANDOM_STATE = 42

EXPERIMENT_NAME = "CreditRiskML_Experiments"


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def train_model():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # 2. MLFLOW CONFIGURATION
    # =====================================================

    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="CreditRisk_XGBoost"):

        print("\nMLflow experiment started.")

        mlflow.log_params({
            "model_type": "XGBoost",
            "random_state": RANDOM_STATE,
            "test_size": 0.20,
            "target": TARGET,
            "cv_folds": 3
        })

        # =====================================================
        # 3. LOAD PROCESSED DATA
        # =====================================================

        print("\nLoading processed dataset...")

        df = pd.read_csv(INPUT_FILE)

        df = df[
            df[TARGET].isin(["P1", "P2", "P3", "P4"])
        ].copy()

        X_all = df.drop(columns=[TARGET, ID_COL])
        y_all = df[TARGET].astype(str)

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_all,
            y_all,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y_all
        )

        print("Training shape:", X_train_raw.shape)
        print("Testing shape:", X_test_raw.shape)

        mlflow.log_params({
            "training_rows": len(X_train_raw),
            "testing_rows": len(X_test_raw)
        })

        # =====================================================
        # 4. CHI-SQUARE FEATURE SELECTION
        # =====================================================

        print("\nPerforming Chi-square feature selection...")

        categorical_candidates = [
            "MARITALSTATUS",
            "EDUCATION",
            "GENDER",
            "last_prod_enq2",
            "first_prod_enq2"
        ]

        categorical_features = []
        chi_results = []

        for col in categorical_candidates:

            if col in X_train_raw.columns:

                contingency = pd.crosstab(
                    X_train_raw[col],
                    y_train
                )

                chi2, p_value, _, _ = chi2_contingency(contingency)

                chi_results.append({
                    "Feature": col,
                    "Chi2_p_value": float(p_value)
                })

                if p_value <= 0.05:
                    categorical_features.append(col)

        pd.DataFrame(chi_results).to_csv(
            REPORT_DIR / "chi_square_results.csv",
            index=False
        )

        print("Categorical features retained:", categorical_features)

        # =====================================================
        # 5. VIF FEATURE SELECTION
        # =====================================================

        print("\nPerforming VIF feature selection...")

        numeric_candidates = X_train_raw.select_dtypes(
            include=np.number
        ).columns.tolist()

        vif_data = X_train_raw[numeric_candidates].copy()

        vif_data = vif_data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        vif_data = vif_data.fillna(vif_data.median())

        vif_data = vif_data.loc[:, vif_data.nunique() > 1]
        vif_data = vif_data.loc[:, ~vif_data.T.duplicated()]

        vif_data = vif_data.sample(
            n=min(5000, len(vif_data)),
            random_state=RANDOM_STATE
        )

        vif_data = (
            vif_data - vif_data.mean()
        ) / vif_data.std(ddof=0)

        vif_data = vif_data.dropna(axis=1)

        columns_to_be_kept = vif_data.columns.tolist()

        while len(columns_to_be_kept) > 1:

            current_data = add_constant(
                vif_data[columns_to_be_kept],
                has_constant="add"
            )

            vif_values = []

            for i in range(1, len(columns_to_be_kept) + 1):

                value = variance_inflation_factor(
                    current_data.values,
                    i
                )

                vif_values.append(value)

            vif_values = np.nan_to_num(
                vif_values,
                nan=np.inf,
                posinf=np.inf
            )

            vif_series = pd.Series(
                vif_values,
                index=columns_to_be_kept
            )

            highest_vif = vif_series.max()

            if highest_vif <= 6:
                break

            columns_to_be_kept.remove(vif_series.idxmax())

        print("Numerical features retained after VIF:", len(columns_to_be_kept))

        # =====================================================
        # 6. ANOVA FEATURE SELECTION
        # =====================================================

        print("\nPerforming ANOVA feature selection...")

        numerical_features = []
        anova_results = []

        for col in columns_to_be_kept:

            values = X_train_raw[col]

            groups = [
                values[y_train == cls].dropna().values
                for cls in ["P1", "P2", "P3", "P4"]
            ]

            if all(len(group) > 0 for group in groups):

                f_statistic, p_value = f_oneway(*groups)

                anova_results.append({
                    "Feature": col,
                    "F_statistic": float(f_statistic),
                    "p_value": float(p_value)
                })

                if p_value <= 0.05:
                    numerical_features.append(col)

        pd.DataFrame(anova_results).to_csv(
            REPORT_DIR / "anova_results.csv",
            index=False
        )

        print("Numerical features retained after ANOVA:", len(numerical_features))

        # =====================================================
        # 7. FEATURE ENCODING
        # =====================================================

        print("\nPreparing model features...")

        selected_features = numerical_features + categorical_features

        if not selected_features:
            raise ValueError("No features were retained during feature selection.")

        X_train = X_train_raw[selected_features].copy()
        X_test = X_test_raw[selected_features].copy()

        education_mapping = {
            "SSC": 1,
            "12TH": 2,
            "GRADUATE": 3,
            "UNDER GRADUATE": 3,
            "POST-GRADUATE": 4,
            "OTHERS": 1,
            "PROFESSIONAL": 3
        }

        if "EDUCATION" in selected_features:

            X_train["EDUCATION"] = (
                X_train["EDUCATION"].map(education_mapping)
            )

            X_test["EDUCATION"] = (
                X_test["EDUCATION"].map(education_mapping)
            )

        nominal_columns = [
            col for col in categorical_features
            if col != "EDUCATION"
        ]

        X_train = pd.get_dummies(
            X_train,
            columns=nominal_columns,
            dtype=int
        )

        X_test = pd.get_dummies(
            X_test,
            columns=nominal_columns,
            dtype=int
        )

        X_test = X_test.reindex(
            columns=X_train.columns,
            fill_value=0
        )

        train_medians = X_train.median(numeric_only=True)

        X_train = X_train.fillna(train_medians).fillna(0)
        X_test = X_test.fillna(train_medians).fillna(0)

        feature_columns = X_train.columns.tolist()

        mlflow.log_param("selected_feature_count", len(feature_columns))

        # =====================================================
        # 8. TARGET ENCODING
        # =====================================================

        label_encoder = LabelEncoder()

        y_train_encoded = label_encoder.fit_transform(y_train)
        y_test_encoded = label_encoder.transform(y_test)

        print("Target classes:", list(label_encoder.classes_))

        # =====================================================
        # 9. BASELINE MODEL COMPARISON
        # =====================================================

        print("\nComparing baseline models...")

        models = {
            "Decision Tree": DecisionTreeClassifier(
                max_depth=20,
                min_samples_split=10,
                random_state=RANDOM_STATE
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),

            "XGBoost": xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=len(label_encoder.classes_),
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        }

        comparison_rows = []

        for name, model in models.items():

            model.fit(X_train, y_train_encoded)

            predictions = model.predict(X_test)

            comparison_rows.append({
                "Model": name,
                "Accuracy": float(
                    accuracy_score(y_test_encoded, predictions)
                ),
                "Macro_F1": float(
                    f1_score(
                        y_test_encoded,
                        predictions,
                        average="macro"
                    )
                )
            })

            print(name, "completed.")

        comparison_df = pd.DataFrame(
            comparison_rows
        ).sort_values(
            "Macro_F1",
            ascending=False
        )

        comparison_df.to_csv(
            REPORT_DIR / "model_comparison.csv",
            index=False
        )

        print(comparison_df)

        # =====================================================
        # 10. XGBOOST HYPERPARAMETER TUNING
        # =====================================================

        print("\nStarting XGBoost hyperparameter tuning...")

        xgb_base = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=len(label_encoder.classes_),
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1, 0.2],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]
        }

        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        grid_search = GridSearchCV(
            estimator=xgb_base,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train_encoded)

        final_model = grid_search.best_estimator_

        print("Best parameters:", grid_search.best_params_)
        print("Best CV Macro F1:", grid_search.best_score_)

        mlflow.log_params({
            f"xgb_{key}": value
            for key, value in grid_search.best_params_.items()
        })

        # =====================================================
        # 11. FINAL MODEL EVALUATION
        # =====================================================

        print("\nEvaluating final model...")

        final_predictions = final_model.predict(X_test)

        accuracy = accuracy_score(
            y_test_encoded,
            final_predictions
        )

        precision, recall, class_f1, _ = precision_recall_fscore_support(
            y_test_encoded,
            final_predictions,
            labels=np.arange(len(label_encoder.classes_)),
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test_encoded,
            final_predictions,
            average="macro"
        )

        report = classification_report(
            y_test_encoded,
            final_predictions,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0,
            output_dict=True
        )

        cm = confusion_matrix(
            y_test_encoded,
            final_predictions,
            labels=np.arange(len(label_encoder.classes_))
        )

        print("Test Accuracy:", round(accuracy, 4))
        print("Test Macro F1:", round(macro_f1, 4))

        # =====================================================
        # 12. SAVE MODEL ARTIFACTS
        # =====================================================

        print("\nSaving model artifacts...")

        with open(ROOT / "model.pkl", "wb") as file:
            pickle.dump(final_model, file)

        with open(ROOT / "label_encoder.pkl", "wb") as file:
            pickle.dump(label_encoder, file)

        with open(ROOT / "feature_columns.pkl", "wb") as file:
            pickle.dump(feature_columns, file)

        metrics = {
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "precision_macro": float(np.mean(precision)),
            "recall_macro": float(np.mean(recall)),
            "best_cv_macro_f1": float(grid_search.best_score_),
            "best_parameters": grid_search.best_params_
        }

        save_json(metrics, REPORT_DIR / "metrics.json")

        save_json(
            report,
            REPORT_DIR / "classification_report.json"
        )

        pd.DataFrame(
            cm,
            index=label_encoder.classes_,
            columns=label_encoder.classes_
        ).to_csv(REPORT_DIR / "confusion_matrix.csv")

        feature_importance = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": final_model.feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        )

        feature_importance.to_csv(
            REPORT_DIR / "feature_importance.csv",
            index=False
        )

        # =====================================================
        # 13. LOG METRICS TO MLFLOW
        # =====================================================

        mlflow.log_metrics({
            "test_accuracy": float(accuracy),
            "test_macro_f1": float(macro_f1),
            "precision_macro": float(np.mean(precision)),
            "recall_macro": float(np.mean(recall)),
            "best_cv_macro_f1": float(grid_search.best_score_)
        })

        # =====================================================
        # 14. LOG XGBOOST MODEL TO MLFLOW
        # =====================================================

        print("\nLogging XGBoost model to MLflow...")

        signature = infer_signature(
            X_train,
            final_model.predict(X_train)
        )

        mlflow.xgboost.log_model(
            xgb_model=final_model,
            name="credit_risk_xgboost",
            signature=signature,
            input_example=X_train.head(5)
        )

        # =====================================================
        # 15. LOG REPORTS TO MLFLOW
        # =====================================================

        report_files = [
            "metrics.json",
            "classification_report.json",
            "confusion_matrix.csv",
            "feature_importance.csv",
            "model_comparison.csv",
            "chi_square_results.csv",
            "anova_results.csv"
        ]

        for filename in report_files:

            file_path = REPORT_DIR / filename

            if file_path.exists():
                mlflow.log_artifact(
                    str(file_path),
                    artifact_path="reports"
                )

        # Log original model artifacts as well
        for filename in [
            "model.pkl",
            "label_encoder.pkl",
            "feature_columns.pkl"
        ]:

            mlflow.log_artifact(
                str(ROOT / filename),
                artifact_path="model_files"
            )

        print("\nMLflow experiment completed successfully.")

        print("\n===================================")
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("===================================")
        print("Final Accuracy:", round(accuracy, 4))
        print("Final Macro F1:", round(macro_f1, 4))
        print("MLflow tracking:", tracking_uri)


if __name__ == "__main__":
    train_model()
