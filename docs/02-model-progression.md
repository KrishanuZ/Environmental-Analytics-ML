# Model Progression

Visual comparison across Decision Tree, Random Forest, and XGBoost runs (baseline, SMOTE, and hyperparameter-tuned iterations; except for the model which was chosen finally)

> For full metrics, breakdowns and parameter logs, see [Experiments](01-experiments.md). For the final deployed model and confusion matrix, see the [README](../README.md).

---

## Classification (`AQI_Category`)

Compares overall accuracy alongside macro-averaged recall and F1 across all 9 runs. Single Decision Trees degrade under SMOTE, Random Forest recovers minority recall through bagging, and XGBoost(boosting) reaches the top on both accuracy and macro recall.

### Classification Bar Chart

![Classification Model Comparison - Bar](../images/01-Model-Comparison(CLF)-Bar.png)

### Classification Trend Line

![Classification Model Comparison - Line](../images/02-Model-Comparison(CLF)-Line.png)

---

## Regression — R² Score (`US_AQI`)

Shows variance explained across baseline and tuned tree families. Moving from a single Decision Tree to ensemble methods drives the largest jump, with tuned XGBoost finishing highest but with volatile metrics(dips).

### R² Score Bar Chart

![Regression R2 Model Comparison - Bar](../images/03-Model-Comparison(Reg)-Bar.png)

### R² Score Trend Line

![Regression R2 Model Comparison - Line](../images/04-Model-Comparison(Reg)-Line.png)

---

## Regression — Mean Absolute Error (`US_AQI`)

Lower is better. Tracks average AQI point error across the same regression runs, showing tuned XGBoost and Random Forest cutting error by 2 AQI points(approx.) compared to Decision Trees.

### MAE Bar Chart

![Regression MAE Model Comparison - Bar](../images/05-Model-Comparison(MAE)-Bar.png)

### MAE Trend Line

![Regression MAE Model Comparison - Line](../images/06-Model-Comparison(MAE)-Line.png)
