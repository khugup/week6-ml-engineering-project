import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load model
model = joblib.load("models/best_model.pkl")

# Load data
df = pd.read_csv("features/engineered_data.csv")

X = df.drop("Survived", axis=1)
X = X.select_dtypes(include=["number"])

# Logistic Regression coefficients
importance = np.abs(model.coef_[0])

plt.figure(figsize=(10,6))
plt.barh(X.columns, importance)
plt.title("Feature Importance (Logistic Regression)")
plt.xlabel("Coefficient Magnitude")
plt.tight_layout()

plt.savefig("evaluation/feature_importance.png")
plt.show()

print("Feature Importance Saved")