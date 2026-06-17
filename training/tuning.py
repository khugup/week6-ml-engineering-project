import pandas as pd
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("data/processed/final.csv")

df = pd.get_dummies(df, drop_first=True)

X = df.drop("Survived", axis=1)
y = df["Survived"]

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 10],
    "min_samples_split": [2, 5]
}

model = RandomForestClassifier(random_state=42)

grid = GridSearchCV(
    model,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X, y)

# Save best params
results = {
    "best_score": float(grid.best_score_),
    "best_params": grid.best_params_
}

with open("tuning/results.json", "w") as f:
    json.dump(results, f, indent=4)

# Feature Importance
best_model = grid.best_estimator_

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

importance_df.head(10).plot(
    x="feature",
    y="importance",
    kind="bar"
)

plt.tight_layout()
plt.savefig(
    "evaluation/feature_importance.png"
)

plt.show()

print("Tuning Completed")