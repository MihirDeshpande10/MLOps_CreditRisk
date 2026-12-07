
from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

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

warnings.filterwarnings("ignore")

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "merged.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TARGET = "Approved_Flag"
ID_COL = "PROSPECTID"


def train_model():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # 2. LOAD DATA
    # ==========================================

    print("\nLoading processed dataset...")

    df = pd.read_csv(INPUT_FILE)

    df = df[df[TARGET].isin(["P1", "P2", "P3", "P4"])].copy()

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

    # ==========================================
    # 3. CHI-SQUARE FEATURE SELECTION
    # ==========================================

    print("\nPerforming Chi-square feature selection...")

    categorical_candidates = [
        "MARITALSTATUS",
        "EDUCATION",
        "GENDER",
        "last_prod_enq2",
        "first_prod_enq2"
    ]

    categorical_features = []
    chi_square_results = []

    for col in categorical_candidates:

        if col in X_train_raw.columns:

            contingency = pd.crosstab(
                X_train_raw[col],
                y_train
            )

            chi2, p_value, _, _ = chi2_contingency(contingency)

            chi_square_results.append({
                "Feature": col,
                "Chi2_p_value": float(p_value)
            })

            if p_value <= 0.05:
                categorical_features.append(col)

    pd.DataFrame(chi_square_results).to_csv(
        REPORT_DIR / "chi_square_results.csv",
        index=False
    )

    print("Categorical features retained:", categorical_features)

    # ==========================================
    # 4. VIF FEATURE SELECTION
    # ==========================================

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

        feature_to_remove = vif_series.idxmax()
        columns_to_be_kept.remove(feature_to_remove)

    print("Numerical features retained after VIF:", len(columns_to_be_kept))

    # ==========================================
    # 5. ANOVA FEATURE SELECTION
    # ==========================================

    print("\nPerforming ANOVA feature selection...")

    columns_to_be_kept_numerical = []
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
                columns_to_be_kept_numerical.append(col)

    pd.DataFrame(anova_results).to_csv(
        REPORT_DIR / "anova_results.csv",
        index=False
    )

    print(
        "Numerical features retained after ANOVA:",
        len(columns_to_be_kept_numerical)
    )

    # ==========================================
    # 6. FEATURE ENCODING
    # ==========================================

    print("\nPreparing model features...")

    selected_features = (
        columns_to_be_kept_numerical
        + categorical_features
    )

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

    # ==========================================
    # 7. TARGET ENCODING
    # ==========================================

    label_encoder = LabelEncoder()

    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    print("Target classes:", list(label_encoder.classes_))

    # ==========================================
    # 8. BASELINE MODEL COMPARISON
    # ==========================================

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
            "Accuracy": accuracy_score(y_test_encoded, predictions),
            "Macro_F1": f1_score(
                y_test_encoded,
                predictions,
                average="macro"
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

    # ==========================================
    # 9. XGBOOST HYPERPARAMETER TUNING
    # ==========================================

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

    # ==========================================
    # 10. FINAL MODEL EVALUATION
    # ==========================================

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

    # ==========================================
    # 11. SAVE MODEL ARTIFACTS
    # ==========================================

    print("\nSaving model artifacts...")

    with open(PROJECT_ROOT / "model.pkl", "wb") as file:
        pickle.dump(final_model, file)

    with open(PROJECT_ROOT / "label_encoder.pkl", "wb") as file:
        pickle.dump(label_encoder, file)

    with open(PROJECT_ROOT / "feature_columns.pkl", "wb") as file:
        pickle.dump(X_train.columns.tolist(), file)

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "best_cv_macro_f1": float(grid_search.best_score_),
        "best_parameters": grid_search.best_params_
    }

    with open(REPORT_DIR / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    with open(REPORT_DIR / "classification_report.json", "w") as file:
        json.dump(report, file, indent=4)

    pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    ).to_csv(REPORT_DIR / "confusion_matrix.csv")

    feature_importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": final_model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    feature_importance.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    print("\nTraining completed successfully!")
    print("Model artifacts saved.")
    print("Evaluation reports saved.")
    print("Final Accuracy:", round(accuracy, 4))
    print("Final Macro F1:", round(macro_f1, 4))


if __name__ == "__main__":
    train_model()
