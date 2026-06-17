import pandas as pd
import json
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load data
df = pd.read_csv("features/engineered_data.csv")

# Target
y = df["Survived"]

# Features
X = df.drop("Survived", axis=1)

# Keep only numeric columns
X = X.select_dtypes(include=["number"])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(random_state=42)
}

results = {}

best_model = None
best_accuracy = 0

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    accuracy = accuracy_score(y_test, preds)

    precision = precision_score(y_test, preds)

    recall = recall_score(y_test, preds)

    f1 = f1_score(y_test, preds)

    cv_score = cross_val_score(
        model,
        X,
        y,
        cv=5
    ).mean()

    results[name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cv_score": cv_score
    }

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

# Save metrics
with open(
    "evaluation/metrics.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

# Save best model
joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("Training Complete")
print(results)