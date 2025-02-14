import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv('modules/data.csv')

# Check dataset size and missing values
print(f"Dataset shape: {data.shape}")
print("\nMissing values per column:\n", data.isnull().sum())

# Select new key features
key_variables = ["Heat_Index", "windgust", "Health_Risk_Score", "Severity_Score"]

# **Summary Statistics**
print("\nSummary Statistics:\n", data[key_variables].describe())

# **Histograms for Variable Distribution**
plt.figure(figsize=(12, 6))
for i, col in enumerate(key_variables, 1):
    plt.subplot(2, 2, i)
    sns.histplot(data[col], bins=30, kde=True)
    plt.title(f"Distribution of {col}")
plt.tight_layout()
plt.show()

# **Boxplots to Detect Outliers**
plt.figure(figsize=(10, 6))
sns.boxplot(data=data[key_variables])
plt.title("Boxplots of Key Variables (Detecting Outliers)")
plt.xticks(rotation=30)
plt.show()

# **Time Series Trends**
if 'datetimeEpoch' in data.columns:
    data['datetime'] = pd.to_datetime(data['datetimeEpoch'], unit='s')  # Convert timestamp to datetime
    data.set_index('datetime', inplace=True)
    
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=data, x=data.index, y="Health_Risk_Score", label="Health Risk Score")
    sns.lineplot(data=data, x=data.index, y="Heat_Index", label="Heat Index")
    sns.lineplot(data=data, x=data.index, y="windgust", label="Wind Gust")
    plt.title("Time Series Trends of Heat Index, Wind Gust, and Health Risk Score")
    plt.xlabel("Date")
    plt.ylabel("Levels")
    plt.legend()
    plt.xticks(rotation=30)
    plt.show()

# **Correlation Heatmap**
plt.figure(figsize=(10, 6))
corr = data[key_variables].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix of Key Variables")
plt.show()

print("\nData Analysis Complete ✅")
