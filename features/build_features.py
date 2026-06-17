import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load cleaned data
df = pd.read_csv("data/processed/final.csv")

# ------------------
# Feature Engineering
# ------------------

# New Feature
df["FamilySize"] = df["SibSp"] + df["Parch"]

# Another useful feature
df["IsAlone"] = (df["FamilySize"] == 0).astype(int)

# ------------------
# Encoding
# ------------------

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True
)

# ------------------
# Scaling
# ------------------

scaler = StandardScaler()

numerical_cols = [
    "Age",
    "Fare",
    "FamilySize"
]

df[numerical_cols] = scaler.fit_transform(
    df[numerical_cols]
)

# Save engineered dataset
df.to_csv(
    "features/engineered_data.csv",
    index=False
)

print("Feature engineering completed")