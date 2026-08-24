import os
import sys

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = "data/student_placement.csv"
MODEL_PATH = "model/placement_model.pkl"

FEATURES = [
    "CGPA",
    "Attendance",
    "CodingScore",
    "Projects",
    "Internship",
    "CommunicationSkills",
]

TARGET = "Placement"


def validate_data(data):
    """Validate dataset before training."""

    required_columns = FEATURES + [TARGET]

    # Check required columns
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check missing values
    if data[required_columns].isnull().any().any():
        raise ValueError("Missing values detected in dataset.")

    # Check numeric data
    for column in required_columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(
                f"Invalid non-numeric data in column: {column}"
            )

    # Check ranges
    if not data["CGPA"].between(0, 10).all():
        raise ValueError("CGPA must be between 0 and 10.")

    if not data["Attendance"].between(0, 100).all():
        raise ValueError("Attendance must be between 0 and 100.")

    if not data["CodingScore"].between(0, 100).all():
        raise ValueError("CodingScore must be between 0 and 100.")

    if not data["Projects"].ge(0).all():
        raise ValueError("Projects cannot be negative.")

    if not data["Internship"].isin([0, 1]).all():
        raise ValueError("Internship must contain only 0 or 1.")

    if not data["CommunicationSkills"].between(0, 100).all():
        raise ValueError(
            "CommunicationSkills must be between 0 and 100."
        )

    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("Placement must contain only 0 or 1.")

    # Check target has both classes
    if data[TARGET].nunique() < 2:
        raise ValueError(
            "Placement column must contain both 0 and 1 classes."
        )

    print("Data validation: PASSED")


def train_model():
    """Train models and save the best model."""

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    print(f"Dataset loaded: {data.shape[0]} rows")

    validate_data(data)

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
    }

    best_model = None
    best_model_name = None
    best_accuracy = 0.0

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print(f"{name} Accuracy: {accuracy:.2f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name}")
    print(f"Best Accuracy: {best_accuracy:.2f}")

    # Quality gate
    if best_accuracy < 0.80:
        raise RuntimeError(
            f"MODEL QUALITY FAILED: Accuracy "
            f"{best_accuracy:.2f} is below 80%."
        )

    print("Model quality check: PASSED")

    # Create model directory
    os.makedirs("model", exist_ok=True)

    # Save model
    joblib.dump(best_model, MODEL_PATH)

    # Verify model file
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            "MODEL FILE CHECK FAILED: "
            "placement_model.pkl was not generated."
        )

    print(f"Model saved successfully: {MODEL_PATH}")
    print("Model file check: PASSED")

    return best_accuracy


if __name__ == "__main__":
    try:
        train_model()
        print("\nTraining pipeline completed successfully.")

    except Exception as error:
        print(f"\nPIPELINE FAILED: {error}")
        sys.exit(1)
        