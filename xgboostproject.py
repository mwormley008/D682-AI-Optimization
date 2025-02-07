# Import necessary libraries
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# Load and preprocess the data
# Replace 'data.csv' with the actual dataset file path
data = pd.read_csv('modules/data.csv')
# Display basic info about the dataset
print(data.head())

# Feature selection (replace with relevant column names)
features = ['tempmax', 'tempmin', 'humidity', 'precip']
target = 'Health_Risk_Score'  # Replace with actual target variable

# Prepare the data for training
X = data[features]
y = data[target]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the Gradient Boosting model
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = mean_absolute_percentage_error(y_test, y_pred)

# Output evaluation metrics
print(f"Root Mean Squared Error (RMSE): {rmse}")
print(f"Mean Absolute Percentage Error (MAPE): {mape}")

# Save the model for future use (optional)
import joblib
joblib.dump(model, 'xgboost_model.pkl')

# Add comments and explanation for every code section
