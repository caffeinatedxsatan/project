# ================================
# AI-Based Personalized Learning System
# ================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# 2. Dataset Generation (Synthetic)
# -------------------------------
np.random.seed(42)

students = 200

data = {
    "quiz_score": np.random.randint(30, 100, students),
    "assignment_score": np.random.randint(35, 100, students),
    "time_spent_hours": np.random.randint(1, 10, students),
    "attendance_percent": np.random.randint(60, 100, students),
    "previous_gpa": np.round(np.random.uniform(5.0, 9.5, students), 2)
}

df = pd.DataFrame(data)

# Define learning level (target variable)
def assign_level(row):
    if row["quiz_score"] < 50 or row["previous_gpa"] < 6.0:
        return "Beginner"
    elif row["quiz_score"] < 75:
        return "Intermediate"
    else:
        return "Advanced"

df["learning_level"] = df.apply(assign_level, axis=1)

print("Sample Dataset:")
print(df.head())

# -------------------------------
# 3. Data Preprocessing
# -------------------------------
X = df.drop("learning_level", axis=1)
y = df["learning_level"]

# Encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.25, random_state=42
)

# -------------------------------
# 4. Model Training
# -------------------------------
# Decision Tree Model
dt_model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=5,
    random_state=42
)
dt_model.fit(X_train, y_train)

# Naive Bayes Model
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

# -------------------------------
# 5. Model Evaluation
# -------------------------------
dt_predictions = dt_model.predict(X_test)
nb_predictions = nb_model.predict(X_test)

print("\n--- Model Evaluation ---")
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_predictions))
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_predictions))

print("\nDecision Tree Classification Report:")
print(classification_report(y_test, dt_predictions))

print("Decision Tree Confusion Matrix:")
print(confusion_matrix(y_test, dt_predictions))

# -------------------------------
# 6. Personalized Recommendation Engine
# -------------------------------
def recommend_learning(student_data):
    """
    student_data format:
    [quiz_score, assignment_score, time_spent_hours, attendance_percent, previous_gpa]
    """
    student_scaled = scaler.transform([student_data])
    prediction = dt_model.predict(student_scaled)[0]
    level = label_encoder.inverse_transform([prediction])[0]

    if level == "Beginner":
        recommendation = {
            "Predicted Level": level,
            "Recommended Content": "Basic concepts, video lectures, simple quizzes",
            "Difficulty": "Low",
            "Study Plan": "2 hours per day"
        }
    elif level == "Intermediate":
        recommendation = {
            "Predicted Level": level,
            "Recommended Content": "Practice problems, case studies",
            "Difficulty": "Medium",
            "Study Plan": "3 hours per day"
        }
    else:
        recommendation = {
            "Predicted Level": level,
            "Recommended Content": "Advanced projects, research-based learning",
            "Difficulty": "High",
            "Study Plan": "4+ hours per day"
        }

    return recommendation

# -------------------------------
# 7. Test the System with New Student Data
# -------------------------------
new_student = [
    72,   # quiz_score
    70,   # assignment_score
    4,    # time_spent_hours
    85,   # attendance_percent
    7.4   # previous_gpa
]

result = recommend_learning(new_student)

print("\n--- Personalized Learning Recommendation ---")
for key, value in result.items():
    print(f"{key}: {value}")


