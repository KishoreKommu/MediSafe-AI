import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# Load Dataset
# -----------------------------

data_path = "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/data/disease/Training.csv"

df = pd.read_csv(data_path)

print("Dataset Loaded Successfully")
print(df.head())

print("\nDataset Shape:")
print(df.shape)


# -----------------------------
# Split Features and Target
# -----------------------------

X = df.drop("prognosis", axis=1)

y = df["prognosis"]


# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# Create Model
# -----------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)


# -----------------------------
# Train Model
# -----------------------------

print("\nTraining Started...")

model.fit(X_train, y_train)

print("Training Completed")


# -----------------------------
# Evaluation
# -----------------------------

prediction = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    prediction
)

print("\nModel Accuracy:")
print(accuracy)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction
    )
)


# -----------------------------
# Save Model
# -----------------------------

model_folder = "../models"

os.makedirs(
    model_folder,
    exist_ok=True
)


model_path = "../models/disease_model.pkl"


joblib.dump(
    model,
    model_path
)


print("\nModel Saved Successfully!")
print(model_path)