import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# ----------------------------
# Load Dataset
# ----------------------------

df = pd.read_csv("../data/drugs/drug200.csv")

print(df.head())


# ----------------------------
# Encode Categorical Columns
# ----------------------------

sex_encoder = LabelEncoder()
bp_encoder = LabelEncoder()
chol_encoder = LabelEncoder()
drug_encoder = LabelEncoder()

df["Sex"] = sex_encoder.fit_transform(df["Sex"])
df["BP"] = bp_encoder.fit_transform(df["BP"])
df["Cholesterol"] = chol_encoder.fit_transform(df["Cholesterol"])
df["Drug"] = drug_encoder.fit_transform(df["Drug"])


# ----------------------------
# Features and Target
# ----------------------------

X = df.drop("Drug", axis=1)
y = df["Drug"]


# ----------------------------
# Split Dataset
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ----------------------------
# Train Model
# ----------------------------

model = DecisionTreeClassifier(random_state=42)

print("Training Drug Classifier...")

model.fit(X_train, y_train)

print("Training Complete")


# ----------------------------
# Accuracy
# ----------------------------

prediction = model.predict(X_test)

print(
    "Accuracy:",
    accuracy_score(y_test, prediction)
)


# ----------------------------
# Save Everything
# ----------------------------

os.makedirs("../models", exist_ok=True)

joblib.dump(model, "../models/drug_classifier.pkl")
joblib.dump(sex_encoder, "../models/sex_encoder.pkl")
joblib.dump(bp_encoder, "../models/bp_encoder.pkl")
joblib.dump(chol_encoder, "../models/chol_encoder.pkl")
joblib.dump(drug_encoder, "../models/drug_encoder.pkl")

print("Drug Classification Model Saved")