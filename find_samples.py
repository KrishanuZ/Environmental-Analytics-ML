import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("01-Dataset/03-processed/02-mumbai-processed.csv")
meta = joblib.load("models/metadata.joblib")
reg = joblib.load("models/xgb_regressor.joblib")
clf = joblib.load("models/xgb_classifier.joblib")

X = df[meta["feature_cols"]].copy()
bool_cols = X.select_dtypes(include="bool").columns
if len(bool_cols) > 0:
    X[bool_cols] = X[bool_cols].astype(int)

y_clf = df["AQI_Category"].map(meta["aqi_map"])

_, X_test_reg = train_test_split(X, test_size=0.2, random_state=42)
_, X_test_clf, _, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

shared = X_test_clf.loc[X_test_clf.index.intersection(X_test_reg.index)].copy()
y_shared = y_test_clf.loc[shared.index]

preds_cls = clf.predict(shared)
probs = clf.predict_proba(shared)
preds_aqi = reg.predict(shared)
classes = list(clf.classes_)

for label, lo, hi in [("Good", 0, 50), ("Hazardous", 301, 1000)]:
    cid = meta["aqi_map"][label]
    col_pos = classes.index(cid)

    strict_mask = (y_shared == cid) & (preds_cls == cid) & (preds_aqi >= lo) & (preds_aqi <= hi)
    mask = strict_mask if strict_mask.any() else (y_shared == cid) & (preds_cls == cid)
    if not strict_mask.any() and mask.any():
        print(f"\nNote: No dual-agreement {label} row in shared test set; showing classifier hit.")

    hits = shared[mask].copy()
    if hits.empty:
        print(f"\nNo matching shared-test row found for {label}.")
        continue

    hits["pred_aqi"] = preds_aqi[mask]
    hits["prob"] = probs[mask, col_pos]
    best = hits.sort_values("prob", ascending=False).iloc[0]

    print(f"\n=== {label} (prob={best['prob']:.3f}, pred_aqi={best['pred_aqi']:.1f}) ===")
    active_ohe = [c for c in meta["feature_cols"] if c.startswith(("Season_", "Time_of_Day_", "Humidity_Category_", "Wind_Category_")) and best[c] >= 0.5]
    print("Active OHE:", active_ohe or ["All baselines"])
    print(best.drop(["pred_aqi", "prob"]).drop(
        [c for c in meta["feature_cols"] if c.startswith(("Season_", "Time_of_Day_", "Humidity_Category_", "Wind_Category_"))]
    ).to_string())