
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(
    title="Student Performance Prediction API",
    description="AI-based academic performance prediction"
)

model = joblib.load("models/student_model.pkl")


class Student(BaseModel):
    G1: int = Field(ge=0, le=20)
    G2: int = Field(ge=0, le=20)

    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0)
    absences: int = Field(ge=0)
    health: int = Field(ge=1, le=5)

    internet: str
    schoolsup: str
    famsup: str


@app.get("/")
def home():
    return {
        "message": "Student Performance AI API is running"
    }


@app.post("/predict")
def predict(student: Student):

    data = pd.DataFrame([student.model_dump()])

    score = float(model.predict(data)[0])
    score = max(0, min(20, score))

    if score < 10:
        category = "Needs academic support"
    elif score < 15:
        category = "Average performance"
    else:
        category = "Good performance"

    return {
        "predicted_score": round(score, 2),
        "performance": category
    }
