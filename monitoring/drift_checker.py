import pandas as pd

train = pd.read_csv(
    "data/processed/final.csv"
)

new_data = pd.read_csv(
    "data/processed/final.csv"
)

for column in train.select_dtypes(include="number").columns:

    train_mean = train[column].mean()
    new_mean = new_data[column].mean()

    drift = abs(train_mean - new_mean)

    print(
        f"{column}: Drift Score = {drift}"
    )