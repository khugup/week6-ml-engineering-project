from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import uuid
from datetime import datetime

app = FastAPI()

model = joblib.load("models/best_model.pkl")
class Passenger(BaseModel):
    PassengerId: int
    Pclass: int
    Age: float
    SibSp: int
    Parch: int
    Fare: float

@app.post("/predict")
def predict(data: Passenger):

    family_size = data.SibSp + data.Parch + 1
    is_alone = 1 if family_size == 1 else 0

    input_df = pd.DataFrame([{
        "PassengerId": data.PassengerId,
        "Pclass": data.Pclass,
        "Age": data.Age,
        "SibSp": data.SibSp,
        "Parch": data.Parch,
        "Fare": data.Fare,
        "FamilySize": family_size,
        "IsAlone": is_alone
    }])

    prediction = model.predict(input_df)[0]

    return {
        "prediction": int(prediction)
    }