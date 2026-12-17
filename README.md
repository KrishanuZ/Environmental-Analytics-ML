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
