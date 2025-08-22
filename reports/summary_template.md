# Task-01 Summary — House Price Prediction

**Objective:** Predict house prices using square footage–related and other structural features.

**Dataset:** Kaggle — House Prices: Advanced Regression Techniques (train.csv)

## Method
- Preprocessing: median imputation (numeric), constant fill + one-hot (categorical), scaling (numeric)
- Target transform: log1p(SalePrice)
- Models: LinearRegression, Ridge, RandomForest
- Tuning: GridSearchCV for RF (n_estimators, max_depth, min_samples_split)

## Results
- LinearRegression: RMSE (orig): ___ ; R² (orig): ___
- Ridge: RMSE (orig): ___ ; R² (orig): ___
- Best RandomForest: RMSE (orig): ___ ; R² (orig): ___

## Interpretation
- Top features by importance: ___
- Observations: ___

## Conclusion
- Model achieves ___ accuracy and is suitable as a baseline.
- Future work: add engineered features (age at sale, interactions), try XGBoost/LightGBM, more rigorous CV.
