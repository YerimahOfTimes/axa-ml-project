import joblib
import os
from fastapi import FastAPI
from pydantic import BaseModel

# Load model
BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "model.pkl")
model = joblib.load(model_path)

app = FastAPI()

# Input schema


class InputData(BaseModel):
    age: int
    sex: int
    bmi: float
    children: int
    smoker: int
    region: int

# Prediction endpoint


@app.post("/predict")
def predict(data: InputData):
    input_data = [[
        data.age,
        data.sex,
        data.bmi,
        data.children,
        data.smoker,
        data.region
    ]]

    prediction = model.predict(input_data)[0]

    return {
        "predicted_charges": float(prediction)
    }
