"""
Student Performance Prediction
A beginner-friendly regression project using scikit-learn.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

DATA_FILE = Path(__file__).with_name("student_performance.csv")
MODEL_FILE = Path(__file__).with_name("student_score_model.pkl")


def train_model():
    data = pd.read_csv(DATA_FILE)

    features = data[["study_hours", "attendance", "previous_score"]]
    target = data["final_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\nMODEL EVALUATION")
    print("----------------")
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R2 Score: {r2_score(y_test, predictions):.2f}")

    joblib.dump(model, MODEL_FILE)
    print(f"\nTrained model saved as: {MODEL_FILE.name}")
    return model


def predict_score(model):
    print("\nENTER STUDENT DETAILS")
    print("---------------------")
    try:
        hours = float(input("Study hours per day: "))
        attendance = float(input("Attendance percentage (0-100): "))
        previous = float(input("Previous exam score (0-100): "))

        if hours < 0 or not 0 <= attendance <= 100 or not 0 <= previous <= 100:
            print("Please enter valid values.")
            return

        sample = pd.DataFrame(
            [[hours, attendance, previous]],
            columns=["study_hours", "attendance", "previous_score"]
        )
        score = float(model.predict(sample)[0])
        score = max(0, min(100, score))
        print(f"\nPredicted final score: {score:.2f}/100")
        print("Note: This is an educational estimate, not a real student assessment.")
    except ValueError:
        print("Invalid input. Please enter numbers only.")


if __name__ == "__main__":
    print("STUDENT PERFORMANCE PREDICTION USING MACHINE LEARNING")
    model = train_model()
    predict_score(model)
