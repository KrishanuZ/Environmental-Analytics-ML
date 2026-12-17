# Mumbai AQI Analytics

Air quality modeling for Mumbai built on 29,035 hourly atmospheric records (2022–2025).

## Dataset

* **File**: `INDIA_AQI_COMPLETE_20251126.csv`
* **Source**: [Kaggle: Air Quality Dataset - Indian Cities (2022-2025)](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025?resource=download)

## Project Scope

Problems formulated from the dataset:

* **Sensor-Free AQI Estimation:** Estimate current `US_AQI` (regression) and `AQI_Category` (classification) from weather, satellite `AOD`, and seasonal features. Ground-station pollutants are excluded to prevent EPA formula leakage.
* **Multi-Horizon AQI Forecasting:** Forecast future `US_AQI` (6–24h ahead) from chronological windows of historical weather and raw pollutants (`PM2.5`, `PM10`, gases).

---

* **Problem worked on**: `Sensor-Free AQI Estimation`
* **Dashboard**: Built with Streamlit (`app.py`). Running locally as of now.

---

## Preprocessing

* **Localization**: Filtered to `Mumbai` (`29,040` rows).
* **Null columns**: Dropped `Temp_80m_C`, `Temp_120m_C`, `Temp_180m_C`, `Wind_Speed_80m_kmh`, `Wind_Speed_120m_kmh`, `UV_Index`, `NH3_ugm3`, and `Inversion_Strength_C` (all empty).
* **Direct target leakage**: Dropped parallel targets which risked data leakage. (`US_AQI_PM25`, `US_AQI_PM10`, `US_AQI_NO2`, `US_AQI_O3`, `US_AQI_CO`, `EU_AQI`, `EU_AQI_PM25`, `EU_AQI_PM10`, and `PM25_Category_India`).
* **EPA formula leakage**: Dropped ground pollutant concentrations (`PM2_5_ugm3`, `PM10_ugm3`, `PM_Ratio`, `CO_ugm3`, `NO2_ugm3`, `SO2_ugm3`, `O3_ugm3`, and `Dust_ugm3`) as the model will guess a pre-existing mathematical formula rather than capturing the underlying general pattern.
* **Zero variance**: Dropped `City`, `State`, `Temp_Inversion`, `Latitude`, and `Longitude`.
* **Missing targets**: Dropped `5` rows where `US_AQI` and `AQI_Category` were null (`29,035` rows left).
* **Feature engineering**:
  * Dropped `Datetime` since its parts were already separate columns.
  * One-hot encoded `Season`, `Time_of_Day`, `Humidity_Category`, and `Wind_Category`.
  * Dropped `Day_Name` instead of one-hot encoding to avoid extra columns.

---

## Model Progression

Models were benchmarked across 9 runs, starting fromw a single Decision Tree, moving to Random Forest, and the last (10th iteration) finishing with XGBoost—with SMOTE added to the classifier branch to handle rare `Good` and `Hazardous` classes.

| Model (Tuned) | R² | MAE | Accuracy | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `86.36%` | `11.11` | `83.26%` | `76%` | `72%` |
| **Random Forest** *(+ SMOTE)* | `92.11%` | `8.54` | `89.96%` | `85%` | `83%` |
| **XGBoost (Final)** *(+ SMOTE)* | `93.54%` | `8.66` | `89.51%` | `87%` | `85%` |

* **Decision Tree:** Useful baseline, but single trees overfit synthetic samples and dropped to `72%` Macro F1 after tuning.
* **Random Forest:** Bagging drops overfitting sharply (`+5.75%` R², `-2.57` MAE) and handled oversampling much better (`+11%` Macro F1), reaching `89.96%` accuracy once SMOTE was scoped inside CV folds.
* **XGBoost:** Cleared both models on R² (`93.54%`), Macro F1 (`85%`), and minority-class recall—catching all `Hazardous` cases while bumping Macro Recall to `87%`.

Visual charts are in [**docs/02-model-progression.md**](docs/02-model-progression.md), and full iteration logs are in [**docs/01-experiments.md**](docs/01-experiments.md), explaining the making and breaking of the models.
