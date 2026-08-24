import joblib
import pandas as pd


# Load trained model
model = joblib.load("model/placement_model.pkl")

# Example student
student = pd.DataFrame([{
    "CGPA": 8.2,
    "Attendance": 88,
    "CodingScore": 82,
    "Projects": 3,
    "Internship": 1
}])

# Make prediction
prediction = model.predict(student)[0]

if prediction == 1:
    print("Prediction: Student is likely to be PLACED")
else:
    print("Prediction: Student is likely to NOT be PLACED")