# Trees

## Decision Tree

### Iteration 1(DT)

* **Model**: Baseline Decision Tree.
* **Regression**: `US_AQI`
  * **R2 Score**: `83.8554%`
  * **Mean Absolute Error**: `10.2404` AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `85.4142%`
  * **Macro Avg Recall**: `83%`
  * **Macro Avg F1-Score**: `82%`
* **Insight**: The model slaps `Moderate` during prediction.

### Iteration 2(DT)

* **Model**: Baseline Decision Tree(using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `81.6773%`(-3.7369%)
  * **Macro Avg Recall**: `78%`(-5%)
  * **Macro Avg F1-Score**: `70%`(-12%)
* **Insight**: The model stops guessing `Moderate` and takes risks on the Minority classes. (`Hazardous` has a recall of 100%)

### Iteration 3(DT)

* **Model**: Tuned Decision Tree
* **Regression**: `US_AQI`
  * **R2 Score**: `86.3571%`(+2.5017%)
  * **Mean Absolute Error**: `11.1094`(+0.8690) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `83.2616%`(-2.1526%)
  * **Macro Average Recall**: `76%`(-7%)
  * **Macro Average F1-Score**: `72%`(-10%)

  **Conclusion:**
  * Decision Tree stays balanced for the Regression part, but it memorizes the data for the Classification part.
  * Even after selecting the best parameter settings using `GridSearchCV`, it results in overfitting. The best setting is still `None`(or maximum available depth).

---

## Random Forest

### Iteration 1(RF)

* **Model**: Baseline Random Forest.
* **Regression**: `US_AQI`
  * **R2 Score**: `92.2594%`(+8.4040%)
  * **Mean Absolute Error**: `8.4497`(-1.7907) AQI points.
* **Classification**: `AQI_Category`
  * **Accuracy**: `88.1695%`(+2.7553%)
  * **Macro Average Recall**: `73%`(-10%)
  * **Macro Average F1-Score**: `77%`(-5%)
* **Insight**:
  * The model slaps `Moderate` because the trees grow infinitely in depth.
  * **Anomaly**: `Hazardous` class has a better recall than `Good`, even with a drastically lower support count.

### Iteration 2(RF)

* **Model**: Baseline Random Forest(using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `87.8767%`(+2.4625%)
  * **Macro Average Recall**: `84%`(+1%)
  * **Macro Average F1-Score**: `83%`(+1%)
* **Insights**:
  * Cured Accuracy Paradox(even achieved a slight better accuracy from the baseline model)
  * Increased `Recall` for all the classes.
  * Model knows what `Hazardous` class is.

### Iteration 3(RF)

* **Model**: Tuned Random Forest(using SMOTE)
* **Regressor** `US_AQI`
  * **R2 Score:** `92.1121%`(+8.2567%)
  * **Mean Absolute Error**: `8.5358`(-1.7046) AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score:** `89.9604%`(+4.5462%)
  * **Macro Average Recall**: `85%`(+2%)
  * **Macro Average F1-Score**: `83%`(+1%)
* **Insights**:
  * GridSearchCV chooses the best depth of the tree as `30` rather than `None`.
  * For Classification, the model learns more about the minority classes and takes more risks in predicting them.(Increased Recall)

---

## XGBoost

### Iteration 1(XGB)

* **Model**: Baseline XGBoost.
* **Regression**: `US_AQI`
  * **R2 Score**: `91.1754%`(+7.3200%)
  * **Mean Absolute Error**: `10.7427`(+0.5023) AQI points.
* **Classification** `AQI_Category`
  * **Accuracy Score**: `89.7021%`
  * **Macro Average Recall**: `86%`(+3%)
  * **Macro Average F1-Score**: `87%`(+5%)
* **Insights**
  * The Baseline model has a great `Recall` for the minority classes when compared to the baseline Decision Tree.

### Iteration 2(XGB)

* **Model**: Baseline XGB(with SMOTE).
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `87.5667%`(+2.1525%)
  * **Macro Average Recall**: `86%`(+3%)
  * **Macro Average F1-Score**: `84%`(+2%)
* **Insights**:
  * After using SMOTE, `Accuracy` has dropped slightly which signifies the model takes more risks on the minority classes.
  * The model doesn't just guesses the extreme minority class, but also targets the other minority classes.

### Iteration 3(XGB)

* **Model**: Tuned XGB Model(with SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **R2 Score**:  `93.6913%`(+9.8359%)
  * **Mean Absolute Error**: `8.3859`(-1.8545) AQI points.
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `90.1154%`(+4.7012%)
  * **Macro Average Recall**: `86%`(+3%)
  * **Macro F1-Score**: `85%`(+3%)
* **Insights**: The tuned XGBoostClassifier maintains the Macro Recall, proving it actively targets and identifies the delicate minority classes rather than defaulting to the majority class.

### Iteration 4(XGB)

* **Model**: Final Tuned XGB Model (native XGBoost + `f1_macro` optimization & SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **R2 Score**: `93.5409%` (+9.6855%)
  * **Mean Absolute Error**: `8.6579` (-1.5825) AQI points.
  * **Mean Squared Error**: `204.2437`
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `89.5127%` (+4.0985%)
  * **Macro Average Recall**: `87%` (+4%)
  * **Macro F1-Score**: `85%` (+3%)
* **Insights**:
  * Switching to XGBoost along with regularization and focusing on `f1_macro` finally broke the `86%` Macro Recall with `87%` Macro Recall, `85%` Macro F1, and `89.5127%` Accuracy while catching all of the extreme minority `Hazardous` class.
  * The regressor achieved the second-highest $R^2$ (`93.5409%` vs `93.6913%` in Iteration 3) across all iterations with a slight MAE trade-off (`8.6579` vs `8.3859` in Iteration 3).
  