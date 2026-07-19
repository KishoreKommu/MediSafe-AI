import joblib


# -----------------------------
# Load Sentiment Model
# -----------------------------

model = joblib.load(
    "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/models/sentiment_model.pkl"
)



# -----------------------------
# Prediction Function
# -----------------------------

def predict_sentiment(review):

    result = model.predict(
        [review]
    )

    probability = model.predict_proba(
        [review]
    )


    confidence = max(probability[0]) * 100


    return result[0], confidence



# -----------------------------
# Testing
# -----------------------------

if __name__ == "__main__":


    review = """
    This medicine worked very well.
    My symptoms improved quickly.
    """


    sentiment, confidence = predict_sentiment(
        review
    )


    print("----------------------")
    print(
        "Sentiment:",
        sentiment
    )

    print(
        "Confidence:",
        round(confidence,2),
        "%"
    )

    print("----------------------")