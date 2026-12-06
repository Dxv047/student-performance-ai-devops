
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Student Performance AI API is running"
    )


def test_prediction():
    payload = {
        "G1": 15,
        "G2": 16,
        "studytime": 3,
        "failures": 0,
        "absences": 2,
        "health": 4,
        "internet": "yes",
        "schoolsup": "no",
        "famsup": "yes"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert "predicted_score" in result
    assert "performance" in result

    assert 0 <= result["predicted_score"] <= 20


def test_invalid_grade():
    payload = {
        "G1": 25,
        "G2": 16,
        "studytime": 3,
        "failures": 0,
        "absences": 2,
        "health": 4,
        "internet": "yes",
        "schoolsup": "no",
        "famsup": "yes"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
