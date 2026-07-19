import joblib
import pandas as pd

# Load model
model = joblib.load("../models/drug_classifier.pkl")

sex_encoder = joblib.load("../models/sex_encoder.pkl")
bp_encoder = joblib.load("../models/bp_encoder.pkl")
chol_encoder = joblib.load("../models/chol_encoder.pkl")
drug_encoder = joblib.load("../models/drug_encoder.pkl")


def predict_drug(age, sex, bp, cholesterol, na_to_k):

    data = pd.DataFrame({
        "Age": [age],
        "Sex": [sex_encoder.transform([sex])[0]],
        "BP": [bp_encoder.transform([bp])[0]],
        "Cholesterol": [chol_encoder.transform([cholesterol])[0]],
        "Na_to_K": [na_to_k]
    })

    prediction = model.predict(data)

    drug = drug_encoder.inverse_transform(prediction)

    return drug[0]


if __name__ == "__main__":

    result = predict_drug(
        age=47,
        sex="F",
        bp="HIGH",
        cholesterol="HIGH",
        na_to_k=18.5
    )

    print("----------------------")
    print("Predicted Drug:", result)
    print("----------------------")