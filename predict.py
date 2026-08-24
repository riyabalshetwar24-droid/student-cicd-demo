import joblib
import pandas as pd


MODEL_PATH = "model/placement_model.pkl"

FEATURES = [
    "CGPA",
    "Attendance",
    "CodingScore",
    "Projects",
    "Internship",
    "CommunicationSkills",
]


def predict_placement(student):
    """Predict placement for a student."""

    model = joblib.load(MODEL_PATH)

    data = pd.DataFrame([student])

    data = data[FEATURES]

    prediction = int(model.predict(data)[0])

    probability = float(model.predict_proba(data)[0][1])

    return {
        "placement": prediction,
        "probability": probability,
    }


if __name__ == "__main__":

    student = {
        "CGPA": 8.2,
        "Attendance": 88,
        "CodingScore": 82,
        "Projects": 3,
        "Internship": 1,
        "CommunicationSkills": 85,
    }

    result = predict_placement(student)

    if result["placement"] == 1:
        print("Prediction: Student is likely to be PLACED")
    else:
        print("Prediction: Student is likely to NOT be PLACED")

    print(
        f"Placement Probability: "
        f"{result['probability']:.2f}"
    )
    