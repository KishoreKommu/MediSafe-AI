import pandas as pd
import joblib


# -----------------------------
# Load Model
# -----------------------------

model = joblib.load("C:/Users/KISHORE/OneDrive/Desktop/Medisafe/models/disease_model.pkl")


# -----------------------------
# Load Dataset Columns
# -----------------------------

training_data = pd.read_csv(
    "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/data/disease/Training.csv"
)


symptoms = training_data.drop(
    "prognosis",
    axis=1
).columns


# -----------------------------
# Prediction Function
# -----------------------------

def predict_disease(user_symptoms):

    input_data = []

    for symptom in symptoms:

        if symptom in user_symptoms:
            input_data.append(1)

        else:
            input_data.append(0)


    input_df = pd.DataFrame(
        [input_data],
        columns=symptoms
    )


    prediction = model.predict(
        input_df
    )


    probability = model.predict_proba(
        input_df
    )


    confidence = max(probability[0]) * 100


    return prediction[0], confidence



# -----------------------------
# Testing
# -----------------------------

if __name__ == "__main__":


    symptoms_given = [
        "itching",
        "skin_rash",
        "nodal_skin_eruptions"
    ]


    disease, confidence = predict_disease(
        symptoms_given
    )


    print("-------------------------")
    print("Predicted Disease:", disease)
    print(
        "Confidence:",
        round(confidence,2),
        "%"
    )
    print("-------------------------")