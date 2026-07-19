import pandas as pd


# -----------------------------
# Load datasets
# -----------------------------

reviews = pd.read_csv(
    "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/data/interactions/drugsComTrain_raw.csv"
)


medicine = pd.read_csv(
    "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/data/side_effects/Medicine_Details.csv"
)



# -----------------------------
# Clean columns
# -----------------------------

reviews["drugName"] = reviews["drugName"].str.lower()

medicine["Medicine Name"] = (
    medicine["Medicine Name"]
    .str.lower()
)



# -----------------------------
# Medicine Recommendation
# -----------------------------

def recommend_medicine(condition):


    condition = condition.lower()


    # Find drugs for disease

    drugs = reviews[
        reviews["condition"]
        .str.lower()
        .str.contains(condition, na=False)
    ]


    if drugs.empty:
        return "No medicine found"


    # Get top rated medicines

    top_drugs = (
        drugs.groupby("drugName")
        ["rating"]
        .mean()
        .sort_values(
            ascending=False
        )
        .head(5)
        .index
    )


    results=[]


    for drug in top_drugs:


        info = medicine[
            medicine["Medicine Name"]
            .str.contains(
                drug,
                na=False
            )
        ]


        if not info.empty:


            row = info.iloc[0]


            results.append({

                "Medicine": row["Medicine Name"],

                "Composition":
                row["Composition"],

                "Uses":
                row["Uses"],

                "Side Effects":
                row["Side_effects"],

                "Manufacturer":
                row["Manufacturer"]

            })


    return results



# -----------------------------
# Testing
# -----------------------------

if __name__=="__main__":


    disease = "depression"


    medicines = recommend_medicine(
        disease
    )


    for med in medicines:

        print("\n----------------")
        print(med)