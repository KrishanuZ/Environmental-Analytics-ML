# Mumbai AQI Analytics

Air quality modeling for Mumbai built on 29,035 hourly atmospheric records (2022–2025).

## Dataset

* **File**: `INDIA_AQI_COMPLETE_20251126.csv`
* **Source**: [Kaggle: Air Quality Dataset - Indian Cities (2022-2025)](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025?resource=download)

## Project Scope

Problems formulated from the dataset:

* **Sensor-Free AQI Estimation:** Estimate current `US_AQI` (regression) and `AQI_Category` (classification) from weather, satellite `AOD`, and seasonal features. Ground-station pollutants are excluded to prevent EPA formula leakage.
* **Multi-Horizon AQI Forecasting:** Forecast future `US_AQI` (6–24h ahead) from chronological windows of historical weather and raw pollutants (`PM2.5`, `PM10`, gases).
* **Problem worked on:** `Sensor-Free AQI Estimation`

---

## Dashboard

* [Live App](https://environmental-analytics-ml-gmlec3ekndbss6psn82cqj.streamlit.app/) (`app.py`) — [screenshots](images/12-Dashboard-app.png)
* Interactive Streamlit app (`app.py`) serving the saved `XGBRegressor` and `XGBClassifier` models.

### Live Predictor — Good

![Local Dashboard Good Prediction](images/08-AQI-Good.png)

### Live Predictor — Hazardous

![Local Dashboard Hazardous Prediction](images/09-AQI-Hazardous.png)

---

## Preprocessing

* **Localization**: Filtered to `Mumbai` (`29,040` rows).
* **Null columns**: Dropped `Temp_80m_C`, `Temp_120m_C`, `Temp_180m_C`, `Wind_Speed_80m_kmh`, `Wind_Speed_120m_kmh`, `UV_Index`, `NH3_ugm3`, and `Inversion_Strength_C` (all empty).
* **Direct target leakage**: Dropped parallel targets which risked data leakage (`US_AQI_PM25`, `US_AQI_PM10`, `US_AQI_NO2`, `US_AQI_O3`, `US_AQI_CO`, `EU_AQI`, `EU_AQI_PM25`, `EU_AQI_PM10`, and `PM25_Category_India`).
* **EPA formula leakage**: Dropped ground pollutant concentrations (`PM2_5_ugm3`, `PM10_ugm3`, `PM_Ratio`, `CO_ugm3`, `NO2_ugm3`, `SO2_ugm3`, `O3_ugm3`, and `Dust_ugm3`) as the model will guess a pre-existing mathematical formula rather than capturing the underlying general pattern.
* **Zero variance**: Dropped `City`, `State`, `Temp_Inversion`, `Latitude`, and `Longitude`.
* **Missing targets**: Dropped `5` rows where `US_AQI` and `AQI_Category` were null (`29,035` rows left).
* **Feature engineering**:
  * Dropped `Datetime` since its parts were already separate columns.
  * One-hot encoded `Season`, `Time_of_Day`, `Humidity_Category`, and `Wind_Category`.
  * Dropped `Day_Name` instead of one-hot encoding to avoid extra columns.

---

## Model Progression

Models were benchmarked across 9 prior runs before the final 10th iteration, starting from a single Decision Tree, moving to Random Forest, and the last (10th iteration) finishing with XGBoost—with SMOTE added to the classifier branch to handle rare `Good` and `Hazardous` classes.

| Model (Tuned) | R² | MAE | Accuracy | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `86.36%` | `11.11` | `83.26%` | `76%` | `72%` |
| **Random Forest** *(+ SMOTE)* | `92.11%` | `8.54` | `89.96%` | `85%` | `83%` |
| **XGBoost (Final)** *(+ SMOTE)* | `93.54%` | `8.66` | `89.51%` | `87%` | `85%` |

* **Decision Tree:** Useful baseline, but single trees overfit synthetic samples and dropped to `72%` Macro F1 after tuning.
* **Random Forest:** Bagging dropped overfitting sharply (`+5.75%` R², `-2.57` MAE) and handled oversampling much better (`+11%` Macro F1), reaching `89.96%` accuracy once SMOTE was scoped inside CV folds.
* **XGBoost:** Cleared both models on R² (`93.54%`), Macro F1 (`85%`), and minority-class recall—catching all `Hazardous` cases while bumping Macro Recall to `87%`.

Visual charts are in [**docs/02-model-progression.md**](docs/02-model-progression.md), and full iteration logs are in [**docs/01-experiments.md**](docs/01-experiments.md), explaining the making and breaking of the models.

---

## Final Model (XGBoost)

Evaluated on an 80/20 train-test split. SMOTE was applied strictly inside the classifier's training folds via `ImbPipeline` to avoid data bleeding and hyperparameters were tuned with 5-fold `RandomizedSearchCV` (`r2` for regression, `f1_macro` for classification).

| Model | Target | Results |
| :--- | :--- | :--- |
| `XGBRegressor` | `US_AQI` | R²: `93.54%`, MAE: `8.66` AQI points, MSE: `204.24` |
| `XGBClassifier` | `AQI_Category` | Accuracy: `89.51%`, Macro Recall: `87%`, Macro F1: `85%` |

* Caught all of the `Hazardous` class in the test set (`1.00` recall, `0.75` precision).
* Reached `0.83` recall and `0.93` precision on the `Good` minority class.

> [!IMPORTANT]
> **Why this model over Run 9 (`90.12%` accuracy)?**
>
> XGBoost(run 9) scored slightly higher on raw accuracy (`90.12%` vs `89.51%`) and regression (`93.69%` R² / `8.39` MAE), but Iteration 10 was chosen for deployment for three reasons:
>
> * **Better minority recall:** Optimizing directly for `f1_macro` inside `ImbPipeline` bumped `Good` recall from `0.74` up to `0.83` (`0.88` F1) while keeping `1.00` recall on `Hazardous`.
> * **Explicit regularization:** Iteration 10 tunes L1/L2 penalties (`reg_alpha`, `reg_lambda`), split pruning (`gamma`), and feature subsampling (`colsample_bytree`, `subsample`), which generalizes better to unseen weather inputs.
> * **Small trade-off:** Giving up `0.61%` accuracy (`35` rows out of `5,807`) is worth prioritizing minority-class recall on an imbalanced AQI dataset.

![Confusion Matrix](images/07-Final-Confusion-Matrix.png)

---

### Feature Importances

| `XGBRegressor` | `XGBClassifier` |
| :---: | :---: |
| ![Regressor Feature Importance](images/10-Regressor-Features.png) | ![Classifier Feature Importance](images/11-Classifier-Features.png) |

---

### Hyperparameters

| Parameter | `XGBRegressor` | `XGBClassifier` |
| :--- | :---: | :---: |
| `n_estimators` | `200` | `150` |
| `learning_rate` | `0.1` | `0.2` |
| `max_depth` | `8` | `8` |
| `min_child_weight` | `5` | `5` |
| `subsample` | `0.9` | `1.0` |
| `colsample_bytree` | `1.0` | `1.0` |
| `gamma` | `0` | `0.05` |
| `reg_alpha` | `0.1` | `0.1` |
| `reg_lambda` | `0.1` | `0.1` |

---

## Setup

```bash
git clone https://github.com/KrishanuZ/Environmental-Analytics-ML.git
cd Environmental-Analytics-ML
python -m venv ml
.\ml\Scripts\activate
pip install -r requirements.txt
# python train.py  # uncomment if regenerating models/
streamlit run app.py
```
