from pathlib import Path
from textwrap import dedent

import altair as alt
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Mumbai AQI Predictor",
    page_icon="🌫️",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
IMAGES_DIR = ROOT_DIR / "images"
REQUIRED_ARTIFACTS = (
    "xgb_regressor.joblib",
    "xgb_classifier.joblib",
    "metadata.joblib",
)
BASELINE_LABEL = "Other / Baseline"

# (border_color, text_and_bar_color, advisory) — accent tones lifted for dark-mode readability
CATEGORY_STYLE = {
    "Good": ("#2E7D32", "#66BB6A", "Air quality is satisfactory with minimal health risk."),
    "Moderate": ("#F9A825", "#FBC02D", "Acceptable air quality; sensitive individuals should monitor symptoms."),
    "Unhealthy_Sensitive": ("#EF6C00", "#FFA726", "Sensitive groups (asthma, elderly, children) should limit prolonged outdoor exertion."),
    "Unhealthy": ("#C62828", "#EF5350", "Everyone may begin to experience health effects; reduce outdoor activity."),
    "Very_Unhealthy": ("#6A1B9A", "#BA68C8", "Health alert: elevated risk for everyone; avoid strenuous outdoor activity."),
    "Hazardous": ("#4A148C", "#CE93D8", "Emergency conditions: remain indoors and use air filtration if available."),
}


@st.cache_resource
def load_artifacts():
    reg = joblib.load(MODELS_DIR / "xgb_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "xgb_classifier.joblib")
    meta = joblib.load(MODELS_DIR / "metadata.joblib")
    return reg, clf, meta


def infer_ohe_default(preset_row: dict, group_info: dict) -> str:
    prefix = group_info["prefix"]
    for col in group_info["cols"]:
        if preset_row.get(col, 0) >= 0.5:
            return col.removeprefix(prefix)
    return BASELINE_LABEL


missing_artifacts = [f for f in REQUIRED_ARTIFACTS if not (MODELS_DIR / f).exists()]
if missing_artifacts:
    st.error(
        f"Missing model artifacts in `models/`: {', '.join(missing_artifacts)}. "
        "Run `python train.py` first to generate them."
    )
    st.stop()

reg_model, clf_model, meta = load_artifacts()
metrics = meta["metrics"]
sorted_class_ids = sorted(meta["inv_aqi_map"])
labels = [meta["inv_aqi_map"][i] for i in sorted_class_ids]
category_order = [lbl.replace("_", " ") for lbl in labels]

st.title("Mumbai AQI Prediction Dashboard")
st.caption(
    "Dual XGBoost pipeline predicting continuous US AQI (`XGBRegressor`) "
    "and 6-tier hazard categories (`XGBClassifier` + SMOTE)."
)

# Top KPI strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Regressor R²", f"{metrics['r2'] * 100:.2f}%")
k2.metric("Regressor MAE", f"{metrics['mae']:.2f} pts")
k3.metric("Classifier Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
k4.metric("Macro Recall / F1", f"{metrics['macro_recall'] * 100:.1f}% / {metrics['macro_f1'] * 100:.1f}%")

tab_predict, tab_eval, tab_about, tab_charts = st.tabs(
    ["Live Predictor", "Model Benchmarks", "Pipeline & Params", "Iteration Charts"]
)

# ==================== TAB 1: LIVE PREDICTOR ====================
with tab_predict:
    preset_name = st.selectbox(
        "Load a sample Mumbai reading",
        options=list(meta["presets"].keys()),
        help="Prefills the form with real test-set rows or dataset medians.",
    )
    preset_row = meta["presets"][preset_name]

    with st.form("aqi_inference_form"):
        st.subheader("Environmental & Temporal Inputs")

        # 1. Categorical one-hot groups as clean dropdowns
        ohe_selections = {}
        ohe_groups = meta["ohe_groups"]
        if ohe_groups:
            cat_cols = st.columns(len(ohe_groups))
            for idx, (group_name, info) in enumerate(ohe_groups.items()):
                prefix = info["prefix"]
                options = [c.removeprefix(prefix) for c in info["cols"]]
                if info["has_baseline"]:
                    options = [BASELINE_LABEL] + options
                default_opt = infer_ohe_default(preset_row, info)
                default_idx = options.index(default_opt) if default_opt in options else 0
                ohe_selections[group_name] = cat_cols[idx].selectbox(
                    group_name.replace("_", " "),
                    options=options,
                    index=default_idx,
                    key=f"{preset_name}_ohe_{group_name}",
                )

        st.divider()

        # 2. Numeric inputs arranged in a 3-column grid
        numeric_inputs = {}
        num_items = list(meta["numeric_stats"].items())
        grid_cols = st.columns(3)
        for idx, (col_name, stats) in enumerate(num_items):
            col_ui = grid_cols[idx % 3]
            raw_default = preset_row.get(col_name, stats["median"])
            if pd.isna(raw_default):
                raw_default = stats["median"]

            if stats["is_int"]:
                lo = int(stats["min"])
                hi = int(stats["max"]) if int(stats["max"]) > lo else lo + 1
                val = int(round(min(max(raw_default, lo), hi)))
                numeric_inputs[col_name] = col_ui.number_input(
                    col_name.replace("_", " "),
                    min_value=lo,
                    max_value=hi,
                    value=val,
                    step=1,
                    key=f"{preset_name}_num_{col_name}",
                )
            else:
                lo = float(stats["min"])
                hi = float(stats["max"]) if float(stats["max"]) > lo else lo + 1.0
                val = float(min(max(raw_default, lo), hi))
                numeric_inputs[col_name] = col_ui.number_input(
                    col_name.replace("_", " "),
                    min_value=lo,
                    max_value=hi,
                    value=val,
                    format="%.2f",
                    key=f"{preset_name}_num_{col_name}",
                )

        submitted = st.form_submit_button("Predict AQI", type="primary")

    if submitted:
        row = {col: 0.0 for col in meta["feature_cols"]}
        row.update(numeric_inputs)
        for group_name, selected in ohe_selections.items():
            info = ohe_groups[group_name]
            if selected != BASELINE_LABEL:
                row[f"{info['prefix']}{selected}"] = 1.0

        expected_cols = set(meta["feature_cols"])
        if set(row.keys()) != expected_cols:
            missing = sorted(expected_cols - set(row.keys()))
            unexpected = sorted(set(row.keys()) - expected_cols)
            st.error(f"Feature schema mismatch — missing: {missing}, unexpected: {unexpected}")
            st.stop()

        input_df = pd.DataFrame([row])[meta["feature_cols"]]

        pred_aqi = max(0.0, float(reg_model.predict(input_df)[0]))
        pred_cls_id = int(clf_model.predict(input_df)[0])
        pred_label = meta["inv_aqi_map"][pred_cls_id]

        raw_probs = clf_model.predict_proba(input_df)[0]
        probs_by_id = dict(zip(clf_model.classes_, raw_probs))
        aligned_probs = [float(probs_by_id.get(i, 0.0)) for i in sorted_class_ids]

        border_color, accent_color, advisory = CATEGORY_STYLE[pred_label]

        res_left, res_right = st.columns([1, 1.3])
        with res_left:
            card_html = dedent(
                f"""
                <div style="padding:1.2rem; border-radius:0.6rem; border-left:6px solid {border_color}; background-color:rgba(128,128,128,0.1);">
                    <div style="font-size:0.9rem; opacity:0.8;">Predicted Category</div>
                    <div style="font-size:1.8rem; font-weight:700; color:{accent_color};">{pred_label.replace('_', ' ')}</div>
                    <div style="font-size:1.1rem; margin-top:0.4rem;">Estimated US AQI: <strong>{pred_aqi:.1f}</strong></div>
                    <div style="font-size:0.9rem; margin-top:0.5rem;">{advisory}</div>
                </div>
                """
            ).strip()
            st.markdown(card_html, unsafe_allow_html=True)
            st.caption(
                "Regressor and classifier run independently (SMOTE is applied only to the classifier), "
                "so predictions right on a tier cutoff can occasionally diverge."
            )

        with res_right:
            prob_df = pd.DataFrame(
                {"Category": category_order, "Probability": aligned_probs}
            )
            prob_chart = (
                alt.Chart(prob_df)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "Category:N",
                        sort=category_order,
                        title=None,
                        axis=alt.Axis(labelAngle=-35),
                    ),
                    y=alt.Y(
                        "Probability:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format=".0%"),
                    ),
                    color=alt.Color(
                        "Category:N",
                        sort=category_order,
                        scale=alt.Scale(
                            domain=category_order,
                            range=[CATEGORY_STYLE[lbl][1] for lbl in labels],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Category:N"),
                        alt.Tooltip("Probability:Q", format=".2%"),
                    ],
                )
                .properties(height=300)
            )
            st.caption("Classifier Class Probabilities")
            st.altair_chart(prob_chart, width="stretch")

# ==================== TAB 2: MODEL BENCHMARKS ====================
with tab_eval:
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader(f"Confusion Matrix (n = {metrics['test_size']:,})")
        fig_cm, ax_cm = plt.subplots(figsize=(6.5, 5))
        sns.heatmap(
            metrics["cm"],
            annot=True,
            fmt="d",
            cmap="coolwarm",
            xticklabels=[lbl.replace("_", "\n") for lbl in labels],
            yticklabels=[lbl.replace("_", " ") for lbl in labels],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        ax_cm.tick_params(axis="y", rotation=0)
        plt.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with c_right:
        st.subheader("Top 12 Feature Importances")
        model_choice = st.radio(
            "Select model",
            ["XGBRegressor (US_AQI)", "XGBClassifier (AQI_Category)"],
            horizontal=True,
        )
        imp_dict = (
            meta["reg_importance"]
            if model_choice.startswith("XGBRegressor")
            else meta["clf_importance"]
        )
        top_imp = (
            pd.Series(imp_dict)
            .sort_values(ascending=False)
            .head(12)
            .sort_values(ascending=True)
        )
        fig_imp, ax_imp = plt.subplots(figsize=(6.5, 5))
        top_imp.plot(kind="barh", ax=ax_imp, color="#1f77b4")
        ax_imp.set_xlabel("Gain / Importance")
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)

# ==================== TAB 3: PIPELINE & PARAMS ====================
with tab_about:
    st.subheader("Locked Hyperparameters")
    param_keys = [
        "n_estimators", "learning_rate", "max_depth", "min_child_weight",
        "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda",
    ]
    reg_params = reg_model.get_params()
    clf_params = clf_model.get_params()
    params_df = pd.DataFrame(
        {
            "Parameter": param_keys,
            "XGBRegressor": [str(reg_params[k]) if reg_params.get(k) is not None else "default" for k in param_keys],
            "XGBClassifier": [str(clf_params[k]) if clf_params.get(k) is not None else "default" for k in param_keys],
        }
    )
    st.table(params_df.set_index("Parameter"))

    st.subheader("Data & Leakage Controls")
    st.markdown(
        dedent(
            """
            * **Localization**: Filtered to Mumbai (`29,035` usable rows after dropping 5 rows with null targets).
            * **Leakage Removal**: Dropped derived US/EU AQI sub-indices (`US_AQI_PM25`, `EU_AQI`, `PM25_Category_India`, etc.) and ground-station pollutants so predictions rely strictly on satellite `AOD`, weather, and temporal signals.
            * **Class Imbalance**: SMOTE scoped inside `ImbPipeline` during 5-fold CV hyperparameter search and applied strictly to the classifier's training split for final training; regression trained directly on raw `US_AQI`.
            """
        ).strip()
    )

# ==================== TAB 4: ITERATION CHARTS ====================
with tab_charts:
    st.subheader("Iteration Benchmarks (Decision Tree → Random Forest → XGBoost)")

    chart_sets = {
        "Classification (Accuracy / Recall / F1)": (
            "01-Model-Comparison(CLF)-Bar.png",
            "02-Model-Comparison(CLF)-Line.png",
        ),
        "Regression (R² Score)": (
            "03-Model-Comparison(Reg)-Bar.png",
            "04-Model-Comparison(Reg)-Line.png",
        ),
        "Regression (MAE)": (
            "05-Model-Comparison(MAE)-Bar.png",
            "06-Model-Comparison(MAE)-Line.png",
        ),
    }

    selected_set = st.radio(
        "Select comparison group",
        options=list(chart_sets.keys()),
        horizontal=True,
    )
    bar_file, line_file = chart_sets[selected_set]

    col_bar, col_line = st.columns(2)
    with col_bar:
        bar_path = IMAGES_DIR / bar_file
        if bar_path.exists():
            st.image(bar_path, caption="Bar Comparison", width="stretch")
        else:
            st.warning(f"Missing image: {bar_file}")

    with col_line:
        line_path = IMAGES_DIR / line_file
        if line_path.exists():
            st.image(line_path, caption="Progression Trend", width="stretch")
        else:
            st.warning(f"Missing image: {line_file}")