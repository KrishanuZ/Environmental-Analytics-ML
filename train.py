from pathlib import Path
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "01-Dataset/03-processed/02-mumbai-processed.csv"
MODELS_DIR = ROOT_DIR / "models"

AQI_MAP = {
    "Good": 0,
    "Moderate": 1,
    "Unhealthy_Sensitive": 2,
    "Unhealthy": 3,
    "Very_Unhealthy": 4,
    "Hazardous": 5,
}
OHE_PREFIXES = ("Season_", "Time_of_Day_", "Humidity_Category_", "Wind_Category_")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["US_AQI", "AQI_Category"]).copy()

    # Drop only leftover CSV index columns to preserve exact 49-feature alignment with notebooks
    index_cols = [c for c in X.columns if c.startswith("Unnamed:")]
    if index_cols:
        print(f"Dropping index columns: {index_cols}")
        X = X.drop(columns=index_cols)

    # Convert any boolean one-hot columns to int for consistent stats & inference
    bool_cols = X.select_dtypes(include="bool").columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)

    y_reg = df["US_AQI"]
    if y_reg.isna().any():
        raise ValueError("Null targets found in US_AQI.")

    y_clf_raw = df["AQI_Category"]
    if y_clf_raw.map(AQI_MAP).isna().any():
        raise ValueError("Unmapped labels found in AQI_Category.")

    # --- 1. Regressor (No SMOTE) ---
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    reg_model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=8,
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=1.0,
        gamma=0,
        reg_alpha=0.1,
        reg_lambda=0.1,
        # Omitted random_state to match 04-final-xgb.ipynb(mb)
    )
    reg_model.fit(X_train_reg, y_train_reg)
    y_pred_reg = reg_model.predict(X_test_reg)

    # --- 2. Classifier (SMOTE on training split only) ---
    # Stratify on raw string labels before mapping to match 04-final-xgb.ipynb's split
    X_train_clf, X_test_clf, y_train_clf_raw, y_test_clf_raw = train_test_split(
        X, y_clf_raw, test_size=0.2, random_state=42, stratify=y_clf_raw
    )
    y_train_clf = y_train_clf_raw.map(AQI_MAP)
    y_test_clf = y_test_clf_raw.map(AQI_MAP)

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_clf, y_train_clf)

    clf_model = XGBClassifier(
        n_estimators=150,
        learning_rate=0.2,
        max_depth=8,
        min_child_weight=5,
        subsample=1.0,
        colsample_bytree=1.0,
        gamma=0.05,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
    )
    clf_model.fit(X_train_smote, y_train_smote)
    y_pred_clf = clf_model.predict(X_test_clf)

    # --- 3. Build UI metadata (OHE groups, numeric bounds, test presets) ---
    ohe_groups = {}
    ohe_cols_used = set()
    for prefix in OHE_PREFIXES:
        cols = [c for c in X.columns if c.startswith(prefix)]
        if cols:
            has_baseline = bool((X[cols].sum(axis=1) == 0).any())
            ohe_groups[prefix.rstrip("_")] = {
                "prefix": prefix,
                "cols": cols,
                "has_baseline": has_baseline,
            }
            ohe_cols_used.update(cols)

    numeric_stats = {}
    for col in X.columns:
        if col in ohe_cols_used:
            continue
        s = X[col]
        is_int = bool(pd.api.types.is_integer_dtype(s))
        numeric_stats[col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
            "is_int": is_int,
        }

    # Use column medians for numeric inputs and the mode (including dropped baseline) per OHE group
    median_preset = X.median(numeric_only=True).to_dict()
    for group_info in ohe_groups.values():
        cols = group_info["cols"]
        col_counts = {col: int((X[col] >= 0.5).sum()) for col in cols}
        baseline_count = int((X[cols].sum(axis=1) == 0).sum())
        for col in cols:
            median_preset[col] = 0.0
        best_col, best_col_count = max(col_counts.items(), key=lambda kv: kv[1])
        if best_col_count > baseline_count:
            median_preset[best_col] = 1.0

    # Prefer unseen rows where both models agree with high classifier confidence
    aqi_ranges = {
        "Good": (0.0, 50.5),
        "Moderate": (50.5, 100.5),
        "Unhealthy_Sensitive": (100.5, 150.5),
        "Unhealthy": (150.5, 200.5),
        "Very_Unhealthy": (200.5, 300.5),
        "Hazardous": (300.5, float("inf")),
    }

    presets = {"Dataset Median": median_preset}
    shared_test_idx = X_test_clf.index.intersection(X_test_reg.index)
    shared_X = X_test_clf.loc[shared_test_idx]
    shared_y = y_test_clf.loc[shared_test_idx]
    shared_pred_cls = clf_model.predict(shared_X)
    shared_probs = clf_model.predict_proba(shared_X)
    shared_pred_aqi = reg_model.predict(shared_X)
    clf_classes = list(clf_model.classes_)

    for label, (lo, hi) in aqi_ranges.items():
        class_id = AQI_MAP[label]
        col_pos = clf_classes.index(class_id)

        dual_mask = (
            (shared_y == class_id)
            & (shared_pred_cls == class_id)
            & (shared_pred_aqi >= lo)
            & (shared_pred_aqi < hi)
        ).to_numpy()
        cls_mask = ((shared_y == class_id) & (shared_pred_cls == class_id)).to_numpy()

        mask = dual_mask if dual_mask.any() else cls_mask
        if mask.any():
            candidates = shared_X.iloc[mask]
            best_pos = int(shared_probs[mask, col_pos].argmax())
            presets[f"Sample: {label}"] = candidates.iloc[best_pos].to_dict()
        else:
            fallback = X_test_clf[y_test_clf == class_id]
            if not fallback.empty:
                presets[f"Sample: {label}"] = fallback.iloc[0].to_dict()
                print(
                    f"Note: Preset '{label}' fell back to X_test_clf "
                    "(may overlap with X_train_reg)."
                )

    metrics = {
        "r2": float(r2_score(y_test_reg, y_pred_reg)),
        "mae": float(mean_absolute_error(y_test_reg, y_pred_reg)),
        "mse": float(mean_squared_error(y_test_reg, y_pred_reg)),
        "accuracy": float(accuracy_score(y_test_clf, y_pred_clf)),
        "macro_recall": float(recall_score(y_test_clf, y_pred_clf, average="macro")),
        "macro_f1": float(f1_score(y_test_clf, y_pred_clf, average="macro")),
        "cm": confusion_matrix(
            y_test_clf, y_pred_clf, labels=sorted(AQI_MAP.values())
        ),
        "test_size": int(len(y_test_clf)),
    }

    metadata = {
        "feature_cols": X.columns.tolist(),
        "aqi_map": AQI_MAP,
        "inv_aqi_map": {v: k for k, v in AQI_MAP.items()},
        "ohe_groups": ohe_groups,
        "numeric_stats": numeric_stats,
        "presets": presets,
        "metrics": metrics,
        "reg_importance": dict(zip(X.columns, reg_model.feature_importances_.tolist())),
        "clf_importance": dict(zip(X.columns, clf_model.feature_importances_.tolist())),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg_model, MODELS_DIR / "xgb_regressor.joblib")
    joblib.dump(clf_model, MODELS_DIR / "xgb_classifier.joblib")
    joblib.dump(metadata, MODELS_DIR / "metadata.joblib")

    print(
        f"Saved models to {MODELS_DIR}/ | "
        f"Reg R2: {metrics['r2']*100:.2f}%, MAE: {metrics['mae']:.2f}, MSE: {metrics['mse']:.2f} | "
        f"Clf Acc: {metrics['accuracy']*100:.2f}%, Macro Recall: {metrics['macro_recall']*100:.2f}%, "
        f"Macro F1: {metrics['macro_f1']*100:.2f}%"
    )


if __name__ == "__main__":
    main()