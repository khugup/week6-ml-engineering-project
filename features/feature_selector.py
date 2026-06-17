import pandas as pd
import json
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif

df = pd.read_csv("features/engineered_data.csv")

y = df["Survived"]

X = df.drop("Survived", axis=1)

# Keep only numeric columns
X = X.select_dtypes(include=["number"])

selector = SelectKBest(
    score_func=mutual_info_classif,
    k=min(8, X.shape[1])
)

selector.fit(X, y)

selected_features = X.columns[
    selector.get_support()
].tolist()

with open(
    "features/feature_list.json",
    "w"
) as f:
    json.dump(
        {"selected_features": selected_features},
        f,
        indent=4
    )

print(selected_features)