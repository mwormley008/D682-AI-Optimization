# Import necessary libraries
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.ensemble import StackingRegressor, BaggingRegressor, RandomForestRegressor


# Load and preprocess the data
data = pd.read_csv('modules/data.csv')
# Display basic info about the dataset
print(data.head())

# feature selections / column heads
features = ['tempmax', 'tempmin', 'humidity', 'precip']
# variable that is going to be predicted
target = 'Health_Risk_Score'  

# Prepare the data for training
X = data[features]
y = data[target]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# Hyperparameter Optimization


# Define hyperparameter grid
param_grid = {
    'n_estimators': [100, 200, 500],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 6, 9]
}

# Initialize XGBRegressor with eval_metric and early stopping rounds
base_model = XGBRegressor(
    eval_metric="rmse",  # ✅ Move eval_metric here
)

# Perform Grid Search to find the best parameters
grid_search = GridSearchCV(base_model, param_grid, scoring='neg_mean_squared_error', cv=5)
grid_search.fit(X_train, y_train)

# Retrieve the best model from Grid Search
best_model = XGBRegressor(
    **grid_search.best_params_,
    eval_metric="rmse",  # ✅ Must be set here for XGBoost 2.x
    early_stopping_rounds=10  # ✅ Must be set here, not in .fit()
)
# print(type(best_model))
# print(best_model.get_params())


# Apply Regularization

best_model.set_params(reg_alpha=0.1, reg_lambda=0.1)  # L1 (Alpha) and L2 (Lambda) Regularization

# Train the model (Now `eval_metric` and `early_stopping_rounds` are already set)
best_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],  # Ensure validation set is provided
    verbose=False  
)


# Ensemble Learning Techniques


# Stacking: Combining XGBoost with Random Forest
base_models = [
    ('xgb', XGBRegressor(n_estimators=100)),
    ('rf', RandomForestRegressor(n_estimators=100))
]
stacked_model = StackingRegressor(estimators=base_models, final_estimator=XGBRegressor())
stacked_model.fit(X_train, y_train)

# Bagging: Using multiple XGBoost models
bagging_model = BaggingRegressor(estimator=XGBRegressor(n_estimators=100), n_estimators=10)
bagging_model.fit(X_train, y_train)

# Evaluate Optimized Models

# Make predictions
y_pred_optimized = best_model.predict(X_test)
y_pred_stacked = stacked_model.predict(X_test)
y_pred_bagging = bagging_model.predict(X_test)

# Compute RMSE
rmse_optimized = np.sqrt(mean_squared_error(y_test, y_pred_optimized))
rmse_stacked = np.sqrt(mean_squared_error(y_test, y_pred_stacked))
rmse_bagging = np.sqrt(mean_squared_error(y_test, y_pred_bagging))

# Compute MAPE
mape_optimized = mean_absolute_percentage_error(y_test, y_pred_optimized)
mape_stacked = mean_absolute_percentage_error(y_test, y_pred_stacked)
mape_bagging = mean_absolute_percentage_error(y_test, y_pred_bagging)

# Print Results
print("\nPerformance Metrics:")
print(f"Optimized XGBoost - RMSE: {rmse_optimized}, MAPE: {mape_optimized}")
print(f"Stacked Model - RMSE: {rmse_stacked}, MAPE: {mape_stacked}")
print(f"Bagging Model - RMSE: {rmse_bagging}, MAPE: {mape_bagging}")

# Save Best Model for Future Use

joblib.dump(best_model, 'xgboost_optimized_model.pkl')

print("Model training and optimization complete. Best model saved as 'xgboost_optimized_model.pkl'.")