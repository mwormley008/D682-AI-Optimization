import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load the trained model
best_model = joblib.load('xgboost_optimized_model.pkl')

# Load the dataset
data = pd.read_csv('modules/data.csv')

# Ensure the feature names match those used in training
model_features = best_model.get_booster().feature_names
all_columns = list(data.columns)


# Select only the features that were used in model training
if set(model_features).issubset(set(all_columns)):
    X = data[model_features]
else:
    raise ValueError("Dataset does not contain the expected features used in training.")

# 1️⃣ **Feature Importance from XGBoost**
feature_importance = best_model.feature_importances_

# Convert to DataFrame for better readability
importance_df = pd.DataFrame({
    'Feature': model_features,
    'Importance': feature_importance
}).sort_values(by='Importance', ascending=False)

# Display feature importance
print("\n🔍 XGBoost Feature Importance:\n", importance_df)

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'], color='blue')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('XGBoost Feature Importance')
plt.gca().invert_yaxis()  # Flip to show the most important features on top
plt.show()

# 2️⃣ **SHAP Value Analysis**
# Explain the model’s predictions using SHAP values
explainer = shap.Explainer(best_model, X)
shap_values = explainer(X)

# Visualizing SHAP Summary Plot
shap.summary_plot(shap_values, X)

# 3️⃣ **Dependence Plots for Key Features**
# Show how much Heat Index and Wind Gust influence Health Risk Score
shap.dependence_plot("Heat_Index", shap_values.values, X, interaction_index=None)
shap.dependence_plot("windgust", shap_values.values, X, interaction_index=None)

# Save SHAP values if needed for report
shap_df = pd.DataFrame(shap_values.values, columns=model_features)
shap_df.to_csv("shap_values.csv", index=False)

# Display first few rows of SHAP values
print("\n📊 Sample SHAP Values:\n", shap_df.head())
