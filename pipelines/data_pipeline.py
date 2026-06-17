import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/raw/titanic.csv")

print("Original Shape:", df.shape)

# Missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin mein bahut missing hain, Day 1 ke liye drop kar sakte ho
df = df.drop(columns=["Cabin"])

# Remove duplicates
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

print("Duplicates removed:", duplicates)

# Outlier removal (Fare column using IQR)
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

print("Final Shape:", df.shape)

# Save cleaned dataset
df.to_csv("data/processed/final.csv", index=False)

print("Saved: data/processed/final.csv")