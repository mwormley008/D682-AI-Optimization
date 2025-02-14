import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load the trained model
best_model = joblib.load('xgboost_optimized_model.pkl')

# Load the dataset
data = pd.read_csv('modules/data.csv')

# Ensure the feature names match those used in training
expected_num_features = best_model.feature_importances_.shape[0]
all_columns = list(data.columns)

# Select only the features that were used in model training
features = all_columns[:expected_num_features]  # Adjusted to match model input
X = data[features]

# 1️⃣ **Feature Importance from XGBoost**
feature_importance = best_model.feature_importances_

# Convert to DataFrame for better readability
importance_df = pd.DataFrame({
    'Feature': features,  # Ensuring the correct number of features
    'Importance': feature_importance
})

# Sort by importance
importance_df = importance_df.sort_values(by='Importance', ascending=False)

# Display feature importance
print("\nXGBoost Feature Importance:\n", importance_df)

# 2️⃣ **SHAP Value Analysis**
# Explain the model’s predictions using SHAP values
explainer = shap.Explainer(best_model, X)
shap_values = explainer(X)

# Visualizing SHAP Summary Plot
shap.summary_plot(shap_values, X)

# Save SHAP values if needed for report
shap_df = pd.DataFrame(shap_values.values, columns=features)
shap_df.to_csv("shap_values.csv", index=False)

# Display first few rows of SHAP values
print("\nSample SHAP Values:\n", shap_df.head())
