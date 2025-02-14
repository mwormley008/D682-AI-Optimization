import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import pearsonr

# Load dataset
data = pd.read_csv("modules/data.csv")

# Convert datetimeEpoch from Unix timestamp to readable date format
data['date'] = pd.to_datetime(data['datetimeEpoch'], unit='s')

# Extract relevant numeric columns, drop NaNs
df = data[['Heat_Index', 'windgust', 'Health_Risk_Score']].dropna()

# Compute Pearson Correlation Matrix
correlation_matrix = df.corr()

# Compute Correlation with p-values
def compute_correlation(x, y, df):
    """Computes Pearson correlation coefficient and p-value."""
    corr, p_value = pearsonr(df[x], df[y])
    return round(corr, 4), p_value  # Ensuring high precision for p-value

# Compute correlations of Heat Index & Wind Gusts with Health Risk Score
correlations = {
    "Heat Index & Health Risk Score": compute_correlation("Heat_Index", "Health_Risk_Score", df),
    "Wind Gust & Health Risk Score": compute_correlation("windgust", "Health_Risk_Score", df),
}

# Print Correlations with p-values
print("\n🔍 Key Variable Correlations with Health Risk Scores:")
for key, (corr, p) in correlations.items():
    print(f"{key}: Correlation = {corr}, p-value = {p}")

# Plot Correlation Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap: Heat Index, Wind Gust & Health Risk Score")
plt.show()

# Regression Analysis Function
def run_regression(X_var, Y_var, df):
    """Runs an OLS regression and prints the summary."""
    X = df[X_var]
    y = df[Y_var]
    X = sm.add_constant(X)  # Add intercept term
    model = sm.OLS(y, X).fit()
    
    print(f"\n🔬 Regression Analysis: {X_var} → {Y_var}\n")
    print(model.summary())

# Run regressions for both Heat Index and Wind Gusts
run_regression("Heat_Index", "Health_Risk_Score", df)
run_regression("windgust", "Health_Risk_Score", df)

# Extract highest and lowest Heat Index with corresponding Health Risk Scores
high_heatindex_health_risk = data[['date', 'Heat_Index', 'Health_Risk_Score']].sort_values(by='Heat_Index', ascending=False).head(10)
low_heatindex_health_risk = data[['date', 'Heat_Index', 'Health_Risk_Score']].sort_values(by='Heat_Index', ascending=True).head(10)

# Extract highest and lowest Wind Gusts with corresponding Health Risk Scores
high_windgust_health_risk = data[['date', 'windgust', 'Health_Risk_Score']].sort_values(by='windgust', ascending=False).head(10)
low_windgust_health_risk = data[['date', 'windgust', 'Health_Risk_Score']].sort_values(by='windgust', ascending=True).head(10)

# Print results
print("\n📊 High Heat Index & Corresponding Health Risk Scores:")
print(high_heatindex_health_risk)

print("\n📊 Low Heat Index & Corresponding Health Risk Scores:")
print(low_heatindex_health_risk)

print("\n🌪️ High Wind Gust & Corresponding Health Risk Scores:")
print(high_windgust_health_risk)

print("\n🌬️ Low Wind Gust & Corresponding Health Risk Scores:")
print(low_windgust_health_risk)
