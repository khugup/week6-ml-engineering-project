import pandas as pd
import joblib

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

model = joblib.load(
    "models/best_model.pkl"
)

df = pd.read_csv(
    "data/processed/final.csv"
)

df = pd.get_dummies(
    df,
    drop_first=True
)

X = df.drop("Survived", axis=1)
y = df["Survived"]

predictions = model.predict(X)

cm = confusion_matrix(
    y,
    predictions
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title("Confusion Matrix")

plt.savefig(
    "evaluation/confusion_matrix.png"
)

plt.show()