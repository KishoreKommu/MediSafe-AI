import pandas as pd
import nltk
import re
import joblib
import os


from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score



nltk.download("stopwords")



# -----------------------------
# Load Dataset
# -----------------------------

data = pd.read_csv(
    "C:/Users/KISHORE/OneDrive/Desktop/Medisafe/data/interactions/drugsComTrain_raw.csv"
)


data = data.sample(
    50000,
    random_state=42
)


print(data.head())


# -----------------------------
# Create Sentiment Labels
# -----------------------------

def sentiment(rating):

    if rating >= 7:
        return "positive"

    else:
        return "negative"



data["sentiment"] = data["rating"].apply(sentiment)



# -----------------------------
# Text Cleaning
# -----------------------------

stop_words = set(stopwords.words("english"))


def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        "[^a-zA-Z]",
        " ",
        text
    )

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)



data["review"] = data["review"].apply(clean_text)



# -----------------------------
# Features
# -----------------------------

X = data["review"]

y = data["sentiment"]



X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# -----------------------------
# ML Pipeline
# -----------------------------


model = Pipeline([

    (
    "tfidf",
    TfidfVectorizer(
        max_features=5000
    )
    ),


    (
    "classifier",
    LogisticRegression()
    )

])



# Training

print("Training started...")

model.fit(
    X_train,
    y_train
)


print("Training completed")



# Accuracy

prediction = model.predict(
    X_test
)


print(
    "Accuracy:",
    accuracy_score(
        y_test,
        prediction
    )
)



# Save Model


os.makedirs(
    "../models",
    exist_ok=True
)


joblib.dump(
    model,
    "../models/sentiment_model.pkl"
)


print(
"Sentiment model saved"
)