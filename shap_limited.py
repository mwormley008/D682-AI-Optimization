import pandas as pd

# Load previously saved SHAP values
shap_df = pd.read_csv("shap_values.csv")

# Select the relevant features from SHAP values
important_features = ["Heat_Index", "windgust","dew", "Severity_Score"]

# Extract only the selected features' SHAP values
shap_selected = shap_df[important_features]

# Display first few rows of extracted SHAP values
print("\nExtracted SHAP Values for Key Features:\n", shap_selected.head())
