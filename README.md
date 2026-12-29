# Student Performance Prediction using Machine Learning

A beginner-friendly machine learning project that predicts an estimated final exam score using:
- Study hours per day
- Attendance percentage
- Previous exam score

## Algorithm
**Linear Regression** is used because the target value (final score) is numeric.

## Project files
- `main.py` — loads the dataset, trains the model, evaluates it, and predicts a score.
- `student_performance.csv` — small sample dataset included with this project.
- `requirements.txt` — required Python libraries.
- `student_score_model.pkl` — generated automatically after running the program; it is not included in the repository.

## Requirements
- Python 3.9 or later
- pip

## Run the project

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Install the libraries:

```bash
pip install -r requirements.txt
```

4. Run the program:

```bash
python main.py
```

5. Enter study hours, attendance percentage, and previous exam score when prompted.

## Example input

```text
Study hours per day: 5
Attendance percentage (0-100): 85
Previous exam score (0-100): 70
```

The program prints model evaluation metrics and an estimated final score. The exact output can vary slightly depending on library versions.

## Dataset note
The included CSV is a **synthetic demonstration dataset** created for learning and testing. It is not real student data and should not be used for academic, admission, or other high-stakes decisions.

## Machine learning workflow
1. Load the CSV dataset.
2. Select input features and target.
3. Split the data into training and testing sets.
4. Train a Linear Regression model.
5. Evaluate using MAE and R2 score.
6. Predict a score from user input.

## Author
Add your name here.
