import os

import pandas as pd

from app import app
from predict import predict_placement


MODEL_PATH = "model/placement_model.pkl"


def test_model_file_exists():
    """Check that the trained model exists."""

    assert os.path.exists(MODEL_PATH)


def test_model_prediction():
    """Check that model produces a valid prediction."""

    student = {
        "CGPA": 8.2,
        "Attendance": 88,
        "CodingScore": 82,
        "Projects": 3,
        "Internship": 1,
        "CommunicationSkills": 85,
    }

    result = predict_placement(student)

    assert result["placement"] in [0, 1]
    assert 0 <= result["probability"] <= 1


def test_health_api():
    """Check health API."""

    client = app.test_client()

    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "healthy"


def test_prediction_api():
    """Check prediction API."""

    client = app.test_client()

    student = {
        "CGPA": 8.2,
        "Attendance": 88,
        "CodingScore": 82,
        "Projects": 3,
        "Internship": 1,
        "CommunicationSkills": 85,
    }

    response = client.post(
        "/predict",
        json=student,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert "placement" in data
    assert "probability" in data

    assert data["placement"] in [0, 1]