import numpy as np
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
data = pd.read_csv('modules/data.csv')

# Load trained XGBoost model
best_model = joblib.load('xgboost_optimized_model.pkl')

# Extract feature names from trained model
model_features = best_model.feature_names_in_  # Extract features from trained model

# Select matching features from dataset
X = data[model_features]
y_true = data['Health_Risk_Score']  # Actual Health Risk Scores (continuous values)

# Make predictions (continuous values)
y_pred_reg = best_model.predict(X)

# Convert predictions to binary classification (High Risk vs. Low Risk)
threshold = np.median(y_true)  # Use the median as the threshold
y_true_class = (y_true > threshold).astype(int)  # Convert actual scores to 0 or 1
y_pred_class = (y_pred_reg > threshold).astype(int)  # Convert predicted scores to 0 or 1

# Compute classification metrics
accuracy = accuracy_score(y_true_class, y_pred_class)
precision = precision_score(y_true_class, y_pred_class)
recall = recall_score(y_true_class, y_pred_class)
f1 = f1_score(y_true_class, y_pred_class)

# Display results
print("\n🔍 **Classification Metrics from Regression Model:**")
print(f"Accuracy: {accuracy:.5f}")
print(f"Precision: {precision:.5f}")
print(f"Recall: {recall:.5f}")
print(f"F1 Score: {f1:.5f}")
