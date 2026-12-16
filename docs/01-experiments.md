# Trees

## Decision Tree

### Iteration 1(DT)

* **Model**: Baseline Decision Tree.
* **Regression**: `US_AQI`
  * **R2 Score**: `86.81%`
  * **Mean Absolute Error**: `10.08` AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `84.45%`
  * **Macro Avg Recall**: `76%`
  * **Macro Avg F1-Score**: `76%`
* **Insight**: The model slaps `Moderate` during prediction.

### Iteration 2(DT)

* **Model**: Baseline Decision Tree(using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `84.55%`(+0.1%)
  * **Macro Avg Recall**: `82%`(`+6%)
  * **Macro Avg F1-Score**: `80%`(+4%)
* **Insight**: The model stops guessing `Moderate` and takes risks on the Minority classes. (`Hazardous` has a recall of 100%)

### Iteration 3(DT)

* **Model**: Tuned Decision Tree
* **Regression**: `US_AQI`
  * **R2 Score**: `88.2460%`(+1.436%)
  * **Mean Absolute Error**: `10.7590`(+0.679) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `82.7450%`(-1.705%)
  * **Macro Average Recall**: `74%`(-2%)
  * **Macro Average F1-Score**: `74%`(-2%)

  **Conclusion:**
  * Decision Tree stays balanced for the Regression part, but it memorizes the data for the Classification part.
  * Even after selecting the best parameter settings using `GridSearchCV`, it results in overfitting. The best setting is still `None`(or maximum avaiable depth).

---

## Random Forest

### Iteration 1(RF)

* **Model**: Baseline Random Forest.
* **Regression**: `US_AQI`
  * **R2 Score**: `94.0379%`(+7.23%)
  * **Mean Absolute Error**: `7.7677`(-2.403) AQI points.
* **Classification**: `AQI_Category`
  * **Accuracy**: `91.1831%`(+6.7331%)
  * **Macro Average Recall**: `82%`(+6%)
  * **Macro Average F1-Score**: `85%`(+9%)
* **Insight**:
  * The model slaps `Moderate` because the trees grow infinitely in depth.
  * **Anomaly**: `Hazardous` class has a better recall than `Good`, even with a drastically lower support count.

### Iteration 2(RF)

* **Model**: Baseline Random Forest(using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `91.6652%`(+7.2152%)
  * **Macro Average Recall**: `90%`(+14%)
  * **Macro Average F1-Score**: `91%`(+15%)
* **Insights**:
  * Cured Accuracy Paradox(even achieved a slight better accuracy from the baseline model)
  * Increased `Recall` for all the classes.
  * Model knows what `Hazardous` class is.

### Iteration 3(RF)

* **Model**: Tuned Random Forest(using SMOTE)
* **Regressor** `US_AQI`
  * **R2 Score:** `93.8545%`(+7.0445%)
  * **Mean Asbolute Error**: `7.8608`(-2.2192) AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score:** `90.8903%`(+6.4403%)
  * **Macro Average Recall**: `90%`(+14%)
  * **Macro Average F1-Score**: `88%`(+12%)
* **Insights**:
  * GridSearchCV chooses the best depth of the tree as `30` rather than `None`.
  * Best Fold's Score:
    * For `Regression`(Using GridSearchCV): `93.1824%`
    * For `Classification`(Using RandomizedSearchCV): `96.9054%`
  * For Classification, the model learns more about the minority classes and takes more risks in predicing them.(Increased Recall)

---

## XGBoost

### Iteration 1(XGB)

* **Model**: Baseline XGBoost.
* **Regression**: `US_AQI`
  * **R2 Score**: `94.1263%`(+7.3163%)
  * **Mean Absolute Error**: `8.3891`(-1.6909) AQI points.
* **Classification** `AQI_Category`
  * **Accuracy Score**: `91.9408%`
  * **Macro Average Recall**: `88%`(+12%)
  * **Macro Average F1-Score**: `90%`(+14%)
* **Insights**
  * The Baseline model has a great `Recall` for the minority classes when compared to the baseline Decision Tree.

### Iteration 2(XGB)

* **Model**: Baseline XGB(with SMOTE).
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `90.8731%`(+6.4231%)
  * **Macro Average Recall**: `87%`(+11%)
  * **Macro Average F1-Score**: `86%`(+10%)
* **Insights**:
  * After using SMOTE, `Accuracy` has dropped slighty which signifies the model takes more risks on the minority classes.
  * The model doesn't just guesses the extreme minority class, but also targets the other minority classes.

### Iteration 3(XGB)

* **Model**: Tuned XGB Model(with SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **R2 Score**:  `95.3448%`(+8.5348)
  * **Mean Asbolute Error**: `6.96`(-3.12) AQI points.
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `92.0785%`(+7.6265%)
  * **Macro Average Recall**: `88%`(+12%)
  * **Macro F1-Score**: `88%`(+12%)
* **Insights**: The tuned XGBoostClassifier maintains the Macro Recall, proving it actively targets and identifies the delicate minority classes rather than defaulting to the majority class.

### Iteration 4(XGB)

* **Model**: Final Tuned XGB Model (native XGBoost search space + `f1_macro` optimization & SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **Best CV Fold Score**: `94.8158%`
  * **R2 Score**: `95.3976%` (+8.5876%)
  * **Mean Absolute Error**: `7.0952` (-2.9848) AQI points.
  * **Mean Squared Error**: `145.5330`
  * **Best Parameters**: `n_estimators=200`, `learning_rate=0.1`, `max_depth=8`, `min_child_weight=5`, `subsample=0.9`, `colsample_bytree=1.0`, `gamma=0`, `reg_alpha=0.1`, `reg_lambda=0.1`
* **Classifier**: `AQI_Category`
  * **Best CV Fold Score**: `97.7205%`
  * **Accuracy Score**: `92.4229%` (+7.9729%)
  * **Macro Average Recall**: `91%` (+15%)
  * **Macro F1-Score**: `90%` (+14%)
  * **Best Parameters**: `n_estimators=200`, `learning_rate=0.2`, `max_depth=8`, `min_child_weight=3`, `subsample=1.0`, `colsample_bytree=0.8`, `gamma=0.1`, `reg_alpha=0.1`, `reg_lambda=1`
* **Insights**:
  * Switching to native XGBoost regularization/sampling parameters and optimizing directly for `f1_macro` finally broke the `88%` Macro Recall plateau—reaching `91%` Macro Recall, `90%` Macro F1, and `92.4229%` Accuracy while catching all `6/6` `Hazardous` test cases (`1.00` Recall, `0.86` Precision).
  * Confusion matrix analysis shows `427` of the `440` misclassifications (`97.0%`) fall strictly into adjacent AQI tiers, with only `13` out of `5,807` test predictions off by two categories and zero severe multi-tier misses.
  * The regressor achieved the highest $R^2$ (`95.3976%`) across all iterations with a slight MAE trade-off (`7.0952` vs `6.96` in Iteration 3).
