import pandas as pd
import numpy as np
import statsmodels.api as sm
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# Load Dataset
data = pd.read_csv('modules/data.csv')

# Selecting relevant variables
variables = ["tempmax", "tempmin", "precip", "humidity", "Health_Risk_Score", "Severity_Score"]
df = data[variables]

# Compute Pearson Correlation Matrix
correlation_matrix = df.corr()
print("\nPearson Correlation Matrix:\n", correlation_matrix)

# Compute Correlation with p-values
def compute_correlation(x, y):
    corr, p_value = pearsonr(df[x], df[y])
    return corr, p_value

# Correlation Results
correlations = {
    "Tempmax & Health Risk Score": compute_correlation("tempmax", "Health_Risk_Score"),
    "Tempmin & Health Risk Score": compute_correlation("tempmin", "Health_Risk_Score"),
    "Precip & Severity Score": compute_correlation("precip", "Severity_Score"),
    "Humidity & Health Risk Score": compute_correlation("humidity", "Health_Risk_Score"),
}

# Display correlations and significance
print("\nCorrelation Results with P-values:")
for key, (corr, p_val) in correlations.items():
    print(f"{key}: Correlation = {corr:.4f}, P-value = {p_val:.4f}")

# Regression Analysis - Tempmax → Health Risk Score
X = df["tempmax"]
y = df["Health_Risk_Score"]
X = sm.add_constant(X)  # Add intercept term
model_temp = sm.OLS(y, X).fit()

# Regression Analysis - Precip → Severity Score
X2 = df["precip"]
y2 = df["Severity_Score"]
X2 = sm.add_constant(X2)  # Add intercept term
model_precip = sm.OLS(y2, X2).fit()

# Print regression summaries
print("\nRegression Analysis: Temperature & Health Risk Score\n", model_temp.summary())
print("\nRegression Analysis: Precipitation & Severity Score\n", model_precip.summary())

# Visualization (Optional)
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()
