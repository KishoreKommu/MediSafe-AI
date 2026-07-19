import pandas as pd


# Load interaction database

data = pd.read_csv(
    "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/data/interactions/drug_interactions.csv"
)


# Convert names to lowercase

data["drug1"] = data["drug1"].str.lower()
data["drug2"] = data["drug2"].str.lower()



def check_interaction(drug_a, drug_b):

    drug_a = drug_a.lower()
    drug_b = drug_b.lower()


    result = data[
        (
            (data["drug1"] == drug_a) &
            (data["drug2"] == drug_b)
        )
        |
        (
            (data["drug1"] == drug_b) &
            (data["drug2"] == drug_a)
        )
    ]


    if not result.empty:

        row = result.iloc[0]

        return {

            "Severity":
            row["severity"],

            "Warning":
            row["description"]

        }


    else:

        return {

            "Severity":
            "Unknown",

            "Warning":
            "No interaction data available"

        }



# Testing

if __name__ == "__main__":


    result = check_interaction(
        "Aspirin",
        "Warfarin"
    )


    print("----------------")
    print(
        "Interaction Result"
    )

    print(
        "Severity:",
        result["Severity"]
    )

    print(
        "Warning:",
        result["Warning"]
    )

    print("----------------")